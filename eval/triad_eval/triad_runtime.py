"""TriAD whole-cycle decode: paired draft, stock Qwen verifier, accept/commit."""

import time
from types import SimpleNamespace

import torch

from .cache import PackedKVCache, cache_view, make_cache
from .sampling import sample_target, seed_sampling, validate_temperature
from .timing import GraphStageEvents, stage_profile


class TriADRuntime:
    """Prepare baseline and instrumented CUDA graphs once per KV-length bucket."""

    methods = ("triad",)
    method = "triad"
    query_width = 16  # anchor + up to 15 proposals

    def __init__(
        self, target, drafter, capacity, *, buckets, compile_forward, use_cuda_graph, temperature
    ):
        self.temperature = validate_temperature(temperature)
        self.target, self.drafter, self.capacity = target, drafter, capacity
        self.compile_forward, self.use_cuda_graph = compile_forward, use_cuda_graph
        self._record_stage_events = use_cuda_graph
        self.buckets = sorted(set(buckets))
        if (
            capacity % 128
            or not self.buckets
            or any(b % 128 or not 128 <= b <= capacity for b in self.buckets)
        ):
            raise ValueError("Buckets must be multiples of 128 within KV capacity")
        device, dtype = target.device, next(target.parameters()).dtype
        self.target_cache = PackedKVCache(
            target.config, capacity, device=device, dtype=dtype, padding=self.query_width
        )
        self.offsets = torch.arange(self.query_width, device=device)

        def scalar():
            return torch.zeros((), device=device, dtype=torch.long)

        self.start, self.end, self.anchor = scalar(), scalar(), scalar()
        self.steps, self.status = scalar(), scalar()
        self.stop_ids = torch.zeros(1, device=device, dtype=torch.long)
        self.output = torch.zeros(capacity + self.query_width, device=device, dtype=torch.long)
        self.accepted = torch.zeros(capacity, device=device, dtype=torch.long)
        self.raw_accepted = torch.zeros_like(self.accepted)
        self.functions, self.graphs, self.uninstrumented_graphs = {}, {}, {}
        self.replays, self.stage_events, self.compiled = {}, {}, []
        self.prepare_seconds = 0.0
        for bucket in self.buckets:
            self._build_bucket(bucket)

    def _compile(self, function):
        if self.compile_forward:
            function = torch.compile(
                function,
                backend="inductor",
                dynamic=False,
                fullgraph=False,
                options={"triton.cudagraphs": False, "emulate_precision_casts": True},
            )
        self.compiled.append(function)
        return function

    def _build_bucket(self, bucket):
        q, off = self.query_width, self.offsets
        keys = torch.arange(bucket, device=off.device)
        writes = torch.zeros(q, device=off.device, dtype=torch.long)
        cache = cache_view(self.target_cache, writes)
        cache.capacity = bucket

        def propose(width):
            ids = torch.where(off == 0, self.anchor, self.drafter.mask_token_id)[None]
            logits = self.drafter(
                ids, (self.start + off)[None], self.target_cache.storage, self.start, bucket, width
            )
            return torch.cat((self.anchor.reshape(1, 1), logits.argmax(-1)), 1)

        propose = self._compile(propose)

        def verify(ids, width):
            writes.copy_(self.start + off)
            positions = self.start + off
            mask = (keys[None] <= positions[:, None]) & (keys[None] < self.start + width)
            output = self.target(
                ids,
                position_ids=positions[None],
                attention_mask={"full_attention": mask[None, None]},
                past_key_values=cache,
                use_cache=True,
            )
            return sample_target(output.logits, self.temperature)[0]

        verify = self._compile(verify)

        def finish(ids, posterior, width):
            matches = (ids[0, 1:] == posterior[:-1]) & (off[:-1] < width - 1)
            raw = matches.long().cumprod(0).sum() + 1
            advance = torch.minimum(raw, self.end - self.start - 1)
            eos = (posterior[:, None] == self.stop_ids[None]).any(-1)
            first_eos = torch.where((off < advance) & eos, off, q).min()
            produced = torch.minimum(advance, first_eos + 1)
            destination = torch.where(off < produced, self.start + 1 + off, self.capacity + off)
            self.output.index_copy_(0, destination, posterior)
            self.accepted.index_copy_(0, self.steps.reshape(1), produced.reshape(1))
            self.raw_accepted.index_copy_(0, self.steps.reshape(1), raw.reshape(1))
            self.anchor.copy_(posterior.gather(0, (produced - 1).reshape(1))[0])
            self.start.add_(produced)
            self.steps.add_(1)
            stopped = (first_eos < advance) | (self.start + 1 >= self.end)
            self.status.copy_(self.start * 2 + stopped.long())

        finish = self._compile(finish)
        event = GraphStageEvents(torch.cuda.Event) if self.use_cuda_graph else None
        if event is not None:
            self.stage_events[self.method, bucket] = event

        def cycle():
            if event and self._record_stage_events:
                event.cycle_start.record()
            width = torch.minimum(self.end - self.start, torch.full_like(self.start, q))
            ids = propose(width)
            if event and self._record_stage_events:
                event.after_draft.record()
            posterior = verify(ids, width)
            if event and self._record_stage_events:
                event.after_verification.record()
            finish(ids, posterior, width)
            if event and self._record_stage_events:
                event.after_postprocess.record()

        self.functions[self.method, bucket] = cycle
        self.replays[self.method, bucket] = 0

    def _reset_capture_state(self):
        self.start.fill_(1)
        self.end.fill_(64)
        self.anchor.zero_()
        self.steps.zero_()
        self.status.zero_()

    @torch.inference_mode()
    def prepare(self):
        if self.graphs:
            raise RuntimeError("No recapture permitted")
        if not self.use_cuda_graph:
            return
        started = time.perf_counter()
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        pool = torch.cuda.graph_pool_handle()
        for bucket in reversed(self.buckets):
            with torch.cuda.stream(stream):
                for _ in range(2):
                    self._reset_capture_state()
                    self.functions[self.method, bucket]()
            stream.synchronize()
            variants = [(self.graphs, True), (self.uninstrumented_graphs, False)]
            for graphs, record in variants:
                self._record_stage_events = record
                with torch.cuda.stream(stream):
                    self._reset_capture_state()
                stream.synchronize()
                graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph, pool=pool, stream=stream):
                    self.functions[self.method, bucket]()
                stream.synchronize()
                graphs[self.method, bucket] = graph
        self._record_stage_events = True
        torch.cuda.current_stream().wait_stream(stream)
        self.prepare_seconds = time.perf_counter() - started

    def snapshot(self):
        return {
            "captures": len(self.graphs) + len(self.uninstrumented_graphs),
            "replays": {f"{m}:{b}": n for (m, b), n in self.replays.items()},
            "buckets": self.buckets,
            "kv_capacity": self.capacity,
            "query_width": self.query_width,
        }

    @torch.inference_mode()
    def generate(
        self,
        method,
        input_ids,
        *,
        max_new_tokens=2048,
        eos_token_id=151645,
        profile_stages=False,
        sampling_seed=None,
    ):
        if (
            method != self.method
            or input_ids.ndim != 2
            or input_ids.shape[0] != 1
            or input_ids.shape[1] < 1
            or max_new_tokens < 2
        ):
            raise ValueError("Expected a nonempty batch-one prompt and at least two new tokens")
        if profile_stages and not self.use_cuda_graph:
            raise ValueError("Stage profiling requires prepared CUDA graphs")
        graphs = self.graphs if profile_stages else self.uninstrumented_graphs
        length = input_ids.shape[1]
        if length + max_new_tokens + self.query_width > self.capacity:
            raise ValueError("Prompt/output budget exceeds backing capacity")

        def now():
            if input_ids.is_cuda:
                torch.cuda.synchronize()
            return time.perf_counter()

        seed_sampling(input_ids.device, sampling_seed)
        cache = make_cache(self.target.config)
        begin = now()
        prefill = self.target(input_ids, past_key_values=cache, use_cache=True, logits_to_keep=1)
        anchor = sample_target(prefill.logits[0, -1], self.temperature)
        anchor_int = int(anchor)
        ttft = now() - begin
        begin = now()
        self.start.fill_(length)
        self.end.fill_(length + max_new_tokens)
        self.anchor.copy_(anchor)
        self.steps.zero_()
        self.stop_ids.fill_(eos_token_id)
        self.output[:length].copy_(input_ids[0])
        self.output[length].copy_(anchor)
        position = length
        stage_cycles = [] if profile_stages else None
        if anchor_int != eos_token_id:
            self.target_cache.adopt(cache)
            while position + 1 < length + max_new_tokens:
                bucket = ((position + self.query_width + 127) // 128) * 128
                if bucket not in self.buckets:
                    raise RuntimeError(f"Unprepared bucket {bucket}; timed preparation prohibited")
                if self.use_cuda_graph:
                    if (self.method, bucket) not in graphs:
                        raise RuntimeError("CUDA graphs must be prepared before generation")
                    graphs[self.method, bucket].replay()
                else:
                    self.functions[self.method, bucket]()
                self.replays[self.method, bucket] += 1
                status = int(self.status)
                if stage_cycles is not None:
                    stage_cycles.append(self.stage_events[self.method, bucket].collect(bucket))
                position, stopped = status // 2, bool(status % 2)
                if stopped:
                    break
        seconds = now() - begin
        self.target_cache.length = position
        count = int(self.steps)
        generated = position + 1 - length
        return SimpleNamespace(
            output_ids=self.output[: position + 1].clone()[None],
            num_input_tokens=length,
            num_output_tokens=generated,
            decode_seconds=seconds,
            time_to_first_token=ttft,
            time_per_output_token=seconds / generated,
            acceptance_lengths=self.accepted[:count].tolist(),
            raw_acceptance_lengths=self.raw_accepted[:count].tolist(),
            finish_reason="eos" if int(self.output[position]) == eos_token_id else "length",
            stage_profile=stage_profile(stage_cycles) if stage_cycles is not None else None,
        )

"""Full-step graphs for base autoregressive (Q1), DFlash and EAGLE-3 (Q16) decoding."""

import json
import time
from pathlib import Path
from types import SimpleNamespace

import torch
from torch.nn import functional as F

from .cache import PackedKVCache, cache_view, make_cache
from .sampling import sample_target, seed_sampling, validate_temperature
from .timing import GraphStageEvents, stage_profile


def build_baseline(
    method, target, draft_dir=None, *, capacity, buckets, compile_forward=True, temperature=0.0
):
    """Load only the selected drafter; the caller owns the stock BF16 SDPA target."""
    if target.config.model_type != "qwen3" or target.config._attn_implementation != "sdpa":
        raise ValueError("The target must be stock Qwen3 with SDPA attention")
    dtype = next(target.parameters()).dtype
    if dtype != torch.bfloat16:
        raise ValueError("The reported baseline uses bfloat16")
    if method == "ar":
        if draft_dir is not None:
            raise ValueError("Base AR uses no draft model")
        return BaselineRuntime(
            method,
            target,
            None,
            (),
            capacity,
            buckets,
            compile_forward=compile_forward,
            temperature=temperature,
        )
    if draft_dir is None:
        raise ValueError(f"{method} requires a draft directory")
    config = json.loads((Path(draft_dir) / "config.json").read_text())
    if method == "dflash":
        from .dflash import DFlashDraftModel

        if (
            "DFlashDraftModel" not in config.get("architectures", [])
            or config.get("block_size", 16) != 16
        ):
            raise ValueError("Expected an original Qwen3 DFlash-b16 checkpoint (not DFlash2)")
        if (
            config.get("num_target_layers") != target.config.num_hidden_layers
            or config.get("hidden_size") != target.config.hidden_size
        ):
            raise ValueError("DFlash checkpoint and target dimensions differ")
        model, info = DFlashDraftModel.from_pretrained(
            draft_dir,
            dtype=dtype,
            attn_implementation="sdpa",
            local_files_only=True,
            output_loading_info=True,
            use_safetensors=True,
        )
        if any(
            info.get(k)
            for k in ("missing_keys", "unexpected_keys", "mismatched_keys", "error_msgs")
        ):
            raise ValueError(f"Incomplete DFlash checkpoint: {info}")
        if model.block_size != 16 or any(
            layer.self_attn.is_causal or layer.self_attn.sliding_window is not None
            for layer in model.layers
        ):
            raise ValueError("Expected a noncausal full-attention DFlash-b16 draft")
        if (
            not isinstance(model.mask_token_id, int)
            or not 0 <= model.mask_token_id < target.config.vocab_size
        ):
            raise ValueError("DFlash mask token is missing or outside the target vocabulary")
        layers = model.target_layer_ids
        if not layers or any(i < 0 or i >= target.config.num_hidden_layers for i in layers):
            raise ValueError("Invalid DFlash target feature layers")
        model.to(target.device)
    elif method == "eagle3":
        from .eagle3 import Eagle3Drafter

        # The measured Qwen3-8B head was trained on these three target layers.
        layers = (1, 17, 32)
        if target.config.num_hidden_layers != 36 or config.get("num_hidden_layers") != 1:
            raise ValueError("EAGLE-3 mode supports one-layer heads for the 36-layer Qwen3 target")
        model = Eagle3Drafter.from_checkpoint(
            draft_dir,
            target.get_input_embeddings().weight,
            max_position_embeddings=capacity + 100,
            device=target.device,
        )
    else:
        raise ValueError(f"Unknown baseline: {method}")
    return BaselineRuntime(
        method,
        target,
        model.eval().requires_grad_(False),
        layers,
        capacity,
        buckets,
        compile_forward=compile_forward,
        temperature=temperature,
    )


class BaselineRuntime:
    """Persistent buffers and two CUDA graphs per length bucket (plain and profiled)."""

    def __init__(
        self, method, target, draft, layers, capacity, buckets, *, compile_forward, temperature
    ):
        self.method, self.target, self.draft = method, target, draft
        self.layers, self.capacity = tuple(layers), capacity
        self.temperature = validate_temperature(temperature)
        self.buckets = sorted(set(buckets))
        if (
            capacity % 128
            or not self.buckets
            or any(b % 128 or not 128 <= b <= capacity for b in self.buckets)
        ):
            raise ValueError("Expected positive 128-token buckets no larger than capacity")
        self.compile_forward = compile_forward
        device, dtype = target.device, next(target.parameters()).dtype
        self.cache = PackedKVCache(target.config, capacity, device=device, dtype=dtype)
        if method == "dflash":
            self.draft_cache = PackedKVCache(draft.config, capacity, device=device, dtype=dtype)
        elif method == "eagle3":
            self.draft_cache = draft.new_cache(capacity + 100)
        self.start, self.end, self.anchor, self.pending, self.steps, self.status = (
            torch.zeros((), device=device, dtype=torch.long) for _ in range(6)
        )
        self.stop = torch.zeros(1, dtype=torch.long, device=device)
        self.output = torch.zeros(capacity + 32, dtype=torch.long, device=device)
        if method != "ar":
            self.off = torch.arange(16, device=device)
            self.accepted = torch.zeros(capacity, dtype=torch.long, device=device)
            self.raw = torch.zeros_like(self.accepted)
            self.context = torch.zeros(1, 16, draft.fc.in_features, dtype=dtype, device=device)
            self.teacher_ids = torch.zeros(1, 16, dtype=torch.long, device=device)
        self.events, self.graphs = {}, {}
        build = self._build_ar if method == "ar" else self._build
        self.functions = {b: build(b) for b in self.buckets}
        self._device = device

    def _compile(self, fn):
        if not self.compile_forward:
            return fn
        return torch.compile(
            fn,
            backend="inductor",
            dynamic=False,
            fullgraph=False,
            options={"triton.cudagraphs": False, "emulate_precision_casts": True},
        )

    def _build_ar(self, bucket):
        # Input is the last emitted token. Its position is also the next KV write slot.
        pos = self.start.view(1)
        kv = cache_view(self.cache, pos)
        kv.capacity = bucket
        keys = torch.arange(bucket, device=pos.device)
        event = GraphStageEvents(torch.cuda.Event, ar=True) if pos.is_cuda else None
        self.events[bucket] = event

        def target_step():
            out = self.target(
                self.anchor.view(1, 1),
                position_ids=pos.view(1, 1),
                attention_mask={"full_attention": (keys <= self.start)[None, None, None]},
                past_key_values=kv,
                use_cache=True,
            )
            return sample_target(out.logits, self.temperature).reshape(())

        def commit(token):
            next_pos = self.start + 1
            self.output.index_copy_(0, next_pos.view(1), token.view(1))
            self.anchor.copy_(token)
            self.start.copy_(next_pos)
            self.steps.add_(1)
            stopped = (token == self.stop[0]) | (next_pos + 1 >= self.end)
            self.status.copy_(next_pos * 2 + stopped.long())

        target_step, commit = self._compile(target_step), self._compile(commit)

        def step(profile):
            if profile:
                event.cycle_start.record()
            token = target_step()
            if profile:
                event.after_verification.record()
            commit(token)
            if profile:
                event.after_postprocess.record()

        return step

    def _build(self, bucket):
        off = self.off
        keys = torch.arange(bucket, device=off.device)
        writes = torch.zeros_like(off)
        kv = cache_view(self.cache, writes)
        kv.capacity = bucket

        def verify(ids, depths, ancestors, width):
            writes.copy_(self.start + off)
            relative = (keys - self.start).clamp(0, 15)
            slots = (keys >= self.start) & (keys < self.start + width)
            mask = (keys[None] < self.start) | (slots[None] & ancestors[:, relative])
            out = self.target(
                ids,
                position_ids=(self.start + depths)[None],
                attention_mask={"full_attention": mask[None, None]},
                past_key_values=kv,
                use_cache=True,
                output_hidden_states=True,
            )
            return sample_target(out.logits, self.temperature)[0], torch.cat(
                [out.hidden_states[i + 1] for i in self.layers], -1
            )

        verify = self._compile(verify)

        def finish(emitted, raw, path, features):
            advance = torch.minimum(raw, self.end - self.start - 1)
            eos_at = torch.where((off < advance) & (emitted == self.stop), off, 16).min()
            produced = torch.minimum(advance, eos_at + 1)
            where = torch.where(off < produced, self.start + 1 + off, self.capacity + off)
            self.output.index_copy_(0, where, emitted)
            self.accepted.index_copy_(0, self.steps.reshape(1), produced.reshape(1))
            self.raw.index_copy_(0, self.steps.reshape(1), raw.reshape(1))
            if self.method == "dflash":
                self.context.copy_(features)
            else:
                self.context.copy_(features.index_select(1, path))
                self.teacher_ids.copy_(emitted[None])
                # Fold accepted tree slots into a dense target KV prefix.
                dst = torch.where(off < produced, self.start + off, self.capacity + off)
                self.cache.storage.index_copy_(
                    4, dst, self.cache.storage.index_select(4, self.start + path)
                )
            self.anchor.copy_(emitted.gather(0, (produced - 1).reshape(1))[0])
            self.pending.copy_(produced)
            self.start.add_(produced)
            self.steps.add_(1)
            self.status.copy_(
                self.start * 2 + ((eos_at < advance) | (self.start + 1 >= self.end)).long()
            )

        finish = self._compile(finish)
        event = GraphStageEvents(torch.cuda.Event) if off.is_cuda else None
        self.events[bucket] = event
        if self.method == "dflash":
            propose = self._dflash_proposal(bucket, keys)
            linear = torch.ones(16, 16, device=off.device, dtype=torch.bool).tril()

            def step(profile):
                if profile:
                    event.cycle_start.record()
                width = torch.minimum(self.end - self.start, torch.full_like(self.start, 16))
                ids = propose(width)
                if profile:
                    event.after_draft.record()
                posterior, features = verify(ids, off, linear, width)
                if profile:
                    event.after_verification.record()
                matches = (ids[0, 1:] == posterior[:-1]) & (off[:-1] < width - 1)
                finish(posterior, matches.long().cumprod(0).sum() + 1, off, features)
                if profile:
                    event.after_postprocess.record()
        else:
            from .eagle_tree import accept_tensor

            propose = self._eagle_proposal(bucket)
            accept = self._compile(accept_tensor)

            def step(profile):
                if profile:
                    event.cycle_start.record()
                tree = propose()
                if profile:
                    event.after_draft.record()
                posterior, features = verify(
                    tree.token_ids, tree.depths, tree.ancestors, torch.full_like(self.start, 16)
                )
                if profile:
                    event.after_verification.record()
                selection = accept(tree, posterior)
                finish(selection.emitted, selection.raw_advance, selection.path, features)
                if profile:
                    event.after_postprocess.record()

        return step

    def _dflash_proposal(self, bucket, keys):
        from .dflash import _draft_value, _raw_input_embeddings

        off = self.off
        writes = torch.zeros(32, device=off.device, dtype=torch.long)
        kv = cache_view(self.draft_cache, writes)
        kv.capacity = bucket
        scale = float(_draft_value(self.draft.config, "input_embedding_scale", 1.0))

        def propose(width):
            pos = self.start - self.pending + off
            valid = off < self.pending
            writes.copy_(
                torch.cat((torch.where(valid, pos, self.capacity + off), self.start + off))
            )
            rope = torch.cat((torch.where(valid, pos, 0), self.start + off))[None]
            ids = torch.where(off == 0, self.anchor, self.draft.mask_token_id)[None]
            hidden = self.draft(
                target_hidden=self.context,
                noise_embedding=_raw_input_embeddings(self.target, ids, scale),
                position_ids=rope,
                attention_mask=(keys < self.start + width)[None, None, None],
                past_key_values=kv,
                use_cache=True,
            )
            tokens = self.draft.compute_logits(hidden[:, 1:], self.target.lm_head).argmax(-1)
            return torch.cat((self.anchor.reshape(1, 1), tokens), 1)

        return self._compile(propose)

    def _eagle_proposal(self, bucket):
        from .eagle_tree import propose_tensor

        off = self.off
        scratch = bucket + 100
        keys = torch.arange(scratch, device=off.device)
        kv = self.draft_cache

        def view(writes):
            return SimpleNamespace(
                key=kv.key, value=kv.value, length=0, read_capacity=scratch, write_positions=writes
            )

        teacher_kv = view(torch.zeros_like(off))

        def teacher():
            begin = self.start - self.pending
            valid = off < self.pending
            pos = begin + off
            teacher_kv.write_positions.copy_(torch.where(valid, pos, self.capacity + 80 + off))
            mask = (keys[None] < begin) | ((keys[None] <= pos[:, None]) & (keys[None] < self.start))
            mask = mask | ((~valid[:, None]) & (keys[None] == 0))
            raw, logits = self.draft(
                teacher_features=self.context,
                next_token_ids=self.teacher_ids,
                position_ids=torch.where(valid, pos, 0)[None],
                ancestry_mask=mask[None],
                cache=teacher_kv,
            )
            last = (self.pending - 1).clamp_min(0).reshape(1)
            return raw.index_select(1, last), logits.index_select(1, last)

        teacher = self._compile(teacher)

        def beam(features, ids, positions, writes, mask):
            return self.draft(
                recurrent_features=features,
                next_token_ids=ids,
                position_ids=positions,
                ancestry_mask=mask,
                cache=view(writes),
            )

        beam = self._compile(beam)

        def propose():
            raw, logits = teacher()
            return propose_tensor(
                self.draft, kv, self.start, raw, logits, self.anchor, scratch, beam_forward=beam
            )

        return propose

    def _reset_for_capture(self):
        self.start.fill_(1)
        self.end.fill_(64)
        self.anchor.zero_()
        self.pending.fill_(1)
        self.steps.zero_()
        self.status.zero_()
        if self.method != "ar":
            self.context.zero_()
            self.teacher_ids.zero_()

    @torch.inference_mode()
    def prepare(self):
        if self.graphs:
            raise RuntimeError("Graphs already prepared")
        stream = torch.cuda.Stream(device=self._device)
        stream.wait_stream(torch.cuda.current_stream())
        pool = torch.cuda.graph_pool_handle()
        for bucket in reversed(self.buckets):
            with torch.cuda.stream(stream):
                for _ in range(2):
                    self._reset_for_capture()
                    self.functions[bucket](False)
            stream.synchronize()
            for profile in (True, False):
                with torch.cuda.stream(stream):
                    self._reset_for_capture()
                stream.synchronize()
                graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph, pool=pool, stream=stream):
                    self.functions[bucket](profile)
                stream.synchronize()
                self.graphs[bucket, profile] = graph
        torch.cuda.current_stream().wait_stream(stream)

    def _seed(self, cache, features, input_ids, anchor):
        """Import the target prefix and seed draft KV. Included in decode time."""
        self.cache.adopt(cache)
        if self.method == "ar":
            return
        length = features.shape[1]
        if self.method == "dflash":
            from .dflash import rotate_half

            hidden = self.draft.hidden_norm(self.draft.fc(features))
            pos = torch.arange(length, device=hidden.device)[None]
            cos, sin = self.draft.rotary_emb(hidden, pos)
            for layer, dst in zip(self.draft.layers, self.draft_cache.layers):
                attn = layer.self_attn
                keys = attn.k_norm(
                    attn.k_proj(hidden).view(1, length, -1, attn.head_dim)
                ).transpose(1, 2)
                dst.keys[:, :, :length].copy_(
                    keys * cos[:, None] + rotate_half(keys) * sin[:, None]
                )
                dst.values[:, :, :length].copy_(
                    attn.v_proj(hidden).view(1, length, -1, attn.head_dim).transpose(1, 2)
                )
        else:
            from .eagle3 import _rotate_half

            if length > 1:
                projected = self.draft.fc(features[:, :-1])
                layer = self.draft.midlayer
                emb = F.embedding(input_ids[:, 1:], self.draft._target_embedding)
                joined = torch.cat((layer.input_layernorm(emb), layer.hidden_norm(projected)), -1)
                attn = layer.self_attn
                shape = (1, length - 1, attn.num_kv_heads, attn.head_dim)
                keys = attn.k_proj(joined).view(shape).transpose(1, 2)
                vals = attn.v_proj(joined).view(shape).transpose(1, 2)
                self.draft_cache.key[:, :, : length - 1].copy_(
                    keys * attn.cos_cached[: length - 1][None, None]
                    + _rotate_half(keys) * attn.sin_cached[: length - 1][None, None]
                )
                self.draft_cache.value[:, :, : length - 1].copy_(vals)
            self.context.zero_()
            self.teacher_ids.zero_()
            self.context[:, :1].copy_(features[:, -1:])
            self.teacher_ids[:, :1].copy_(anchor.reshape(1, 1))
            self.pending.fill_(1)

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
            raise ValueError("Expected selected method, one nonempty prompt, and budget >=2")
        length = input_ids.shape[1]
        if length + max_new_tokens + 16 > self.capacity:
            raise ValueError("Prompt/output budget exceeds KV capacity")
        if not self.graphs:
            raise RuntimeError("Call prepare() before generation")

        def now():
            if input_ids.is_cuda:
                torch.cuda.synchronize(input_ids.device)
            return time.perf_counter()

        seed_sampling(input_ids.device, sampling_seed)
        cache = make_cache(self.target.config)
        begin = now()
        prefill = self.target(
            input_ids,
            past_key_values=cache,
            use_cache=True,
            output_hidden_states=method != "ar",
            logits_to_keep=1,
        )
        anchor = sample_target(prefill.logits[0, -1], self.temperature)
        features = (
            torch.cat([prefill.hidden_states[i + 1] for i in self.layers], -1)
            if self.layers
            else None
        )
        anchor_int = int(anchor)
        ttft = now() - begin
        begin = now()
        self.start.fill_(length)
        self.end.fill_(length + max_new_tokens)
        self.anchor.copy_(anchor)
        self.pending.zero_()
        self.steps.zero_()
        self.stop.fill_(eos_token_id)
        self.output[:length].copy_(input_ids[0])
        self.output[length].copy_(anchor)
        position = length
        cycles = [] if profile_stages else None
        if anchor_int != eos_token_id:
            self._seed(cache, features, input_ids, anchor)
            while position + 1 < length + max_new_tokens:
                bucket = ((position + 16 + 127) // 128) * 128
                self.graphs[bucket, profile_stages].replay()
                status = int(self.status)
                if profile_stages:
                    cycles.append(self.events[bucket].collect(bucket))
                position = status // 2
                if status % 2:
                    break
        seconds = now() - begin
        count = int(self.steps)
        generated = position + 1 - length
        return SimpleNamespace(
            output_ids=self.output[: position + 1].clone()[None],
            num_input_tokens=length,
            num_output_tokens=generated,
            decode_seconds=seconds,
            time_to_first_token=ttft,
            time_per_output_token=seconds / generated,
            acceptance_lengths=[1] * count if method == "ar" else self.accepted[:count].tolist(),
            raw_acceptance_lengths=[1] * count if method == "ar" else self.raw[:count].tolist(),
            finish_reason="eos" if int(self.output[position]) == eos_token_id else "length",
            stage_profile=stage_profile(cycles) if profile_stages else None,
        )

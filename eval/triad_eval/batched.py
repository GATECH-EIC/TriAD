"""Multi-concurrency decoding: AR, DFlash-b16 and TriAD with B request slots on one GPU.

Continuous batching with a fixed number of slots B. Every slot owns its own row of a dense
KV cache, its own committed length, anchor and acceptance history. One captured CUDA graph per
(KV bucket) advances all B slots by one decode cycle; the bucket is chosen from the longest
active slot. When a slot finishes, the host harvests it and refills the slot with the next
request (prefill + KV import happen between cycles and are excluded from decode time, exactly
as prefill is excluded in the batch-one benchmark). Slots with no work left are frozen
(no commits) but still occupy their row in the fixed-shape graph.

The batch-one modules (baselines.py, triad_runtime.py, triad_attention.py) are not modified;
this file only reuses their weights/loaders.
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from types import SimpleNamespace

import torch
from torch.nn import functional as F

from .cache import make_cache
from .sampling import sample_target, validate_temperature
from .timing import GraphStageEvents, stage_profile

try:
    import triton
    import triton.language as tl
except ImportError:  # pragma: no cover
    triton = tl = None


# --------------------------------------------------------------------------- KV cache
class BatchedKV:
    """Dense KV for B slots: storage (layers, 2, B, kv_heads, capacity + padding, head_dim)."""

    def __init__(self, config, batch, capacity, *, device, dtype, padding=16):
        self.capacity, self.padding, self.batch = capacity, padding, batch
        dim = getattr(config, "head_dim", None) or config.hidden_size // config.num_attention_heads
        self.storage = torch.zeros(
            config.num_hidden_layers, 2, batch, config.num_key_value_heads,
            capacity + padding, dim, device=device, dtype=dtype,
        )
        self.layers = [SimpleNamespace(keys=k, values=v) for k, v in self.storage]
        self.positions = None  # (B, q) long: write slots of the current query block

    def get_seq_length(self, layer_idx=0):
        return 0

    def update(self, keys, values, layer_idx, *args, **kwargs):
        layer = self.layers[layer_idx]
        index = self.positions[:, None, :, None].expand(-1, keys.shape[1], -1, keys.shape[3])
        layer.keys.scatter_(2, index, keys)
        layer.values.scatter_(2, index, values)
        return layer.keys[:, :, : self.capacity], layer.values[:, :, : self.capacity]

    def view(self, positions, capacity):
        view = object.__new__(BatchedKV)
        view.__dict__.update(self.__dict__)
        view.positions, view.capacity = positions, capacity
        return view

    def adopt(self, slot, other, length):
        for dst, src in zip(self.layers, other.layers):
            dst.keys[slot, :, :length].copy_(src.keys[0, :, :length])
            dst.values[slot, :, :length].copy_(src.values[0, :, :length])


# --------------------------------------------------------------------------- TriAD overlay kernel
if triton is not None:

    @triton.jit
    def _battention(
        QP, KP, VP, CP, START, WIDTH, PART, MAX, DEN,
        sqb: tl.constexpr, sqh: tl.constexpr, sqq: tl.constexpr,
        skb: tl.constexpr, skh: tl.constexpr, skq: tl.constexpr,
        svb: tl.constexpr, svh: tl.constexpr, svq: tl.constexpr,
        scl: tl.constexpr, sckv: tl.constexpr, scb: tl.constexpr, sch: tl.constexpr, scq: tl.constexpr,
        Q: tl.constexpr, D: tl.constexpr, HK: tl.constexpr, GROUP: tl.constexpr, NB: tl.constexpr,
        BUCKET: tl.constexpr, SPLITS: tl.constexpr, LAYER: tl.constexpr, SCALE: tl.constexpr,
        BM: tl.constexpr, BN: tl.constexpr, CHUNK: tl.constexpr,
    ):
        # Same split-K overlay as triad_attention._attention, plus a request index r: the flat
        # batch index b = layer_offset * NB + r; per-request start/width; cache row r.
        bh = tl.program_id(0)
        split = tl.program_id(1)
        b, h = bh // HK, bh % HK
        c, r = b // NB, b % NB
        rows = tl.arange(0, BM)
        qi, gh = rows % Q, rows // Q
        ds = tl.arange(0, D)
        q = tl.load(
            QP + b * sqb + (h * GROUP + gh[:, None]) * sqh + qi[:, None] * sqq + ds[None, :],
            gh[:, None] < GROUP, 0,
        )
        m = tl.full((BM,), -1.0e6, tl.float32)
        normalizer = tl.full((BM,), 0, tl.float32)
        acc = tl.full((BM, D), 0, tl.float32)
        start, width = tl.load(START + r), tl.load(WIDTH + r)
        end = start + width
        if split * CHUNK < end:
            for off in range(CHUNK // BN):
                js = split * CHUNK + off * BN + tl.arange(0, BN)
                prefix = (js < start) & (js < BUCKET)
                cur = (js >= start) & (js < end) & (js < BUCKET)
                # int64: layer offsets exceed 2**31 elements once the KV storage is large (e.g. B=16)
                base = CP + ((LAYER + c).to(tl.int64) * scl + r.to(tl.int64) * scb + h * sch)
                k = tl.load(base + js[:, None] * scq + ds[None, :], prefix[:, None], 0)
                v = tl.load(base + sckv + js[:, None] * scq + ds[None, :], prefix[:, None], 0)
                k += tl.load(KP + b * skb + h * skh + (js[:, None] - start) * skq + ds[None, :],
                             cur[:, None], 0)
                v += tl.load(VP + b * svb + h * svh + (js[:, None] - start) * svq + ds[None, :],
                             cur[:, None], 0)
                allowed = (js[None, :] < end) & (js[None, :] < BUCKET)
                allowed = allowed & (gh[:, None] < GROUP)
                score = tl.dot(q, tl.trans(k)).to(tl.float32) * SCALE
                score = tl.where(allowed, score, -1.0e6)
                nm = tl.maximum(m, tl.max(score, 1))
                alpha = tl.exp(m - nm)
                p = tl.where(allowed, tl.exp(score - nm[:, None]), 0.0)
                acc = acc * alpha[:, None] + tl.dot(p.to(v.dtype), v)
                normalizer = normalizer * alpha + tl.sum(p, 1)
                m = nm
        out = (bh * SPLITS + split) * BM + rows
        tl.store(MAX + out, m)
        tl.store(DEN + out, normalizer)
        tl.store(PART + out[:, None] * D + ds[None, :], acc)

    @triton.jit
    def _bmerge(
        PART, MAX, DEN, OUT,
        Q: tl.constexpr, D: tl.constexpr, HK: tl.constexpr, GROUP: tl.constexpr,
        SPLITS: tl.constexpr, BM: tl.constexpr, BS: tl.constexpr,
    ):
        bh = tl.program_id(0)
        row = tl.program_id(1)
        splits = tl.arange(0, BS)
        ds = tl.arange(0, D)
        idx = (bh * SPLITS + splits) * BM + row
        m = tl.load(MAX + idx, splits < SPLITS, -1.0e6)
        normalizer = tl.load(DEN + idx, splits < SPLITS, 0.0)
        global_m = tl.max(m, 0)
        weights = tl.exp(m - global_m)
        den = tl.sum(normalizer * weights, 0)
        partial = tl.load(PART + idx[:, None] * D + ds[None, :], (splits < SPLITS)[:, None], 0.0)
        result = tl.sum(partial * weights[:, None], 0) / tl.maximum(den, 1.0e-20)
        b, h = bh // HK, bh % HK
        gh, qi = row // Q, row % Q
        tl.store(OUT + (((b * HK + h) * GROUP + gh) * Q + qi) * D + ds, result)


def batched_overlay_attention(q, k, v, storage, layer_start, start, width, bucket):
    """q: (n, B, H, Q, D); k/v: (n, B, Hk, Q, D) current block; storage: BatchedKV.storage.

    Layer offset i of the n stacked layers reads cache layer layer_start + i, request r reads
    cache row r with its own start[r] / width[r]. Returns (n, B, H, Q, D)."""
    n, nb, heads, length, d = q.shape
    hk = k.shape[2]
    group = heads // hk
    if (
        q.dtype != torch.bfloat16 or storage.dtype != q.dtype or storage.shape[2] != nb
        or storage.shape[3] != hk or storage.shape[-1] != d or not 1 <= length <= 32
        or heads % hk or group > 8 or d not in (32, 64, 128)
        or layer_start + n > storage.shape[0] or bucket > storage.shape[-2]
        or start.shape != (nb,) or width.shape != (nb,)
    ):
        raise ValueError("Unsupported batched TriAD overlay geometry")
    q = q.reshape(n * nb, heads, length, d).contiguous()
    k = k.reshape(n * nb, hk, length, d).contiguous()
    v = v.reshape(n * nb, hk, length, d).contiguous()
    bm = max(16, triton.next_power_of_2(group * length))
    splits = triton.cdiv(bucket, 256)
    partial = torch.empty((n * nb * hk, splits, bm, d), device=q.device, dtype=torch.float32)
    maxima = torch.empty((n * nb * hk, splits, bm), device=q.device, dtype=torch.float32)
    denom = torch.empty_like(maxima)
    output = torch.empty(q.shape, device=q.device, dtype=q.dtype)
    cs = storage.stride()
    _battention[(n * nb * hk, splits)](
        q, k, v, storage, start, width, partial, maxima, denom,
        *q.stride()[:3], *k.stride()[:3], *v.stride()[:3],
        cs[0], cs[1], cs[2], cs[3], cs[4],
        length, d, hk, group, nb, bucket, splits, layer_start, d**-0.5, bm, 64, 256,
        num_warps=4,
    )
    _bmerge[(n * nb * hk, group * length)](
        partial, maxima, denom, output, length, d, hk, group, splits, bm,
        triton.next_power_of_2(splits), num_warps=4,
    )
    return output.view(n, nb, heads, length, d)


# --------------------------------------------------------------------------- TriAD batched draft
def _rms(x, weight, eps):
    y = x.float()
    return (y * torch.rsqrt(y.square().mean(-1, keepdim=True) + eps)).to(x.dtype) * weight


def _rotate_half(x):
    left, right = x.chunk(2, dim=-1)
    return torch.cat((-right, left), dim=-1)


def _attend(stage, x, lo, hi, cos, sin, storage, start, bucket, width):
    """x: (n, B, Q, hidden) inputs of layers first+lo .. first+hi-1 -> (n, B, Q, hidden)."""
    n, nb, length, hidden = x.shape
    qkv = torch.bmm(x.reshape(n, nb * length, hidden), stage.qkv[lo:hi])
    q, k, v = qkv.split((stage.q_size, stage.kv_size, stage.kv_size), dim=-1)
    q = q.view(n, nb, length, stage.heads, stage.dim).transpose(2, 3)
    k = k.view(n, nb, length, stage.kv_heads, stage.dim).transpose(2, 3)
    v = v.view(n, nb, length, stage.kv_heads, stage.dim).transpose(2, 3)
    q = _rms(q, stage.qn[lo:hi, None, None, None], stage.eps)
    k = _rms(k, stage.kn[lo:hi, None, None, None], stage.eps)
    q, k = q * cos + _rotate_half(q) * sin, k * cos + _rotate_half(k) * sin
    attn = batched_overlay_attention(q, k, v, storage, stage.first + lo, start, width, bucket)
    attn = attn.transpose(2, 3).reshape(n, nb * length, stage.q_size)
    return torch.bmm(attn, stage.o[lo:hi]).view(n, nb, length, hidden)


def _stage_forward(stage, hidden, cos, sin, storage, start, bucket, width):
    """One TriAD draft pair (triad.SecondFfnStage): two sequential attentions, then one FFN."""
    mid = hidden
    for i in range(stage.count):
        x = _rms(mid, stage.ln[i : i + 1, None, None], stage.eps)
        mid = mid + _attend(stage, x, i, i + 1, cos, sin, storage, start, bucket, width)[0]
    gate, up = (_rms(mid, stage.ln2, stage.eps) @ stage.gu).chunk(2, dim=-1)
    return mid + F.linear(F.silu(gate) * up, stage.down)


def triad_draft_batched(drafter, ids, positions, storage, start, bucket, width):
    """ids/positions: (B, Q); returns draft logits (B, Q-1, vocab)."""
    hidden = F.embedding(ids, drafter.embedding)
    freq = positions.float()[..., None] * drafter.inv_freq
    angles = torch.cat((freq, freq), dim=-1)
    cos, sin = angles.cos().to(hidden.dtype)[:, None], angles.sin().to(hidden.dtype)[:, None]
    for stage in drafter.stages:
        hidden = _stage_forward(stage, hidden, cos, sin, storage, start, bucket, width)
    return F.linear(_rms(hidden[:, :-1], drafter.norm, drafter.eps), drafter.head)


# --------------------------------------------------------------------------- runtime
class BatchedRuntime:
    """B slots, two CUDA graphs (plain / stage-profiled) per KV bucket."""

    Q = 16

    def __init__(self, method, target, batch, capacity, buckets, *, drafter=None, dflash=None,
                 temperature=0.0, compile_forward=True):
        if method not in ("ar", "dflash", "triad"):
            raise ValueError(method)
        self.method, self.target, self.batch, self.capacity = method, target, batch, capacity
        self.drafter, self.dflash = drafter, dflash
        self.temperature = validate_temperature(temperature)
        self.compile_forward = compile_forward
        self.buckets = sorted(set(buckets))
        if capacity % 128 or any(b % 128 or not 128 <= b <= capacity for b in self.buckets):
            raise ValueError("Buckets must be multiples of 128 within capacity")
        dev, dtype = target.device, next(target.parameters()).dtype
        self.device = dev
        self.cache = BatchedKV(target.config, batch, capacity, device=dev, dtype=dtype, padding=self.Q)
        if method == "dflash":
            self.layers = tuple(dflash.target_layer_ids)
            self.draft_cache = BatchedKV(dflash.config, batch, capacity, device=dev, dtype=dtype,
                                         padding=self.Q)
            self.context = torch.zeros(batch, self.Q, dflash.fc.in_features, device=dev, dtype=dtype)
        else:
            self.layers = ()

        def vec():
            return torch.zeros(batch, device=dev, dtype=torch.long)

        self.start, self.end, self.anchor, self.steps = vec(), vec(), vec(), vec()
        self.pending, self.status = vec(), vec()
        self.active = torch.zeros(batch, device=dev, dtype=torch.bool)
        self.stop = torch.zeros(1, device=dev, dtype=torch.long)
        self.off = torch.arange(self.Q, device=dev)
        self.output = torch.zeros(batch, capacity + 2 * self.Q, device=dev, dtype=torch.long)
        self.accepted = torch.zeros(batch, capacity + 1, device=dev, dtype=torch.long)
        self.raw = torch.zeros_like(self.accepted)
        self.events, self.graphs, self.functions = {}, {}, {}
        for b in self.buckets:
            self.functions[b] = self._build_ar(b) if method == "ar" else self._build(b)

    def _compile(self, fn):
        if not self.compile_forward:
            return fn
        return torch.compile(fn, backend="inductor", dynamic=False, fullgraph=False,
                             options={"triton.cudagraphs": False, "emulate_precision_casts": True})

    # ---- AR: one token per slot per step
    def _build_ar(self, bucket):
        keys = torch.arange(bucket, device=self.device)
        writes = torch.zeros(self.batch, 1, device=self.device, dtype=torch.long)
        kv = self.cache.view(writes, bucket)
        event = GraphStageEvents(torch.cuda.Event, ar=True)
        self.events[bucket] = event

        def target_step():
            writes.copy_(self.start[:, None])
            mask = keys[None, :] <= self.start[:, None]
            out = self.target(self.anchor[:, None], position_ids=self.start[:, None],
                              attention_mask={"full_attention": mask[:, None, None]},
                              past_key_values=kv, use_cache=True)
            return sample_target(out.logits[:, -1], self.temperature)

        def commit(token):
            act = self.active
            nxt = self.start + 1
            dest = torch.where(act, nxt, self.capacity + 1)
            self.output.scatter_(1, dest[:, None], token[:, None])
            self.anchor.copy_(torch.where(act, token, self.anchor))
            stopped = (token == self.stop[0]) | (nxt + 1 >= self.end)
            self.start.copy_(torch.where(act, nxt, self.start))
            self.steps.add_(act.long())
            self.status.copy_(self.start * 2 + (stopped & act).long())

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

    # ---- speculative (TriAD / DFlash): Q=16 query block per slot
    def _build(self, bucket):
        Q, off, dev = self.Q, self.off, self.device
        keys = torch.arange(bucket, device=dev)
        writes = torch.zeros(self.batch, Q, device=dev, dtype=torch.long)
        kv = self.cache.view(writes, bucket)
        want_features = self.method == "dflash"

        def verify(ids, width):
            positions = self.start[:, None] + off
            writes.copy_(positions)
            mask = (keys[None, None] <= positions[:, :, None]) & (
                keys[None, None] < (self.start + width)[:, None, None])
            out = self.target(ids, position_ids=positions,
                              attention_mask={"full_attention": mask[:, None]},
                              past_key_values=kv, use_cache=True,
                              output_hidden_states=want_features)
            post = sample_target(out.logits, self.temperature)
            if want_features:
                return post, torch.cat([out.hidden_states[i + 1] for i in self.layers], -1)
            return post, None

        verify = self._compile(verify)

        def finish(ids, post, width, features):
            act = self.active
            matches = (ids[:, 1:] == post[:, :-1]) & (off[None, :-1] < (width - 1)[:, None])
            raw = matches.long().cumprod(1).sum(1) + 1
            advance = torch.minimum(raw, self.end - self.start - 1)
            eos = post == self.stop[0]
            first_eos = torch.where((off[None] < advance[:, None]) & eos, off[None], Q).min(1).values
            produced = torch.minimum(advance, first_eos + 1) * act.long()
            dest = torch.where(off[None] < produced[:, None], self.start[:, None] + 1 + off,
                               self.capacity + Q + off)
            self.output.scatter_(1, dest, post)
            slot = torch.where(act, self.steps, self.capacity)[:, None]
            self.accepted.scatter_(1, slot, produced[:, None])
            self.raw.scatter_(1, slot, raw[:, None])
            last = post.gather(1, (produced - 1).clamp_min(0)[:, None])[:, 0]
            self.anchor.copy_(torch.where(act, last, self.anchor))
            if features is not None:
                self.context.copy_(features)
            self.pending.copy_(torch.where(act, produced, self.pending))
            self.start.add_(produced)
            self.steps.add_(act.long())
            stopped = (first_eos < advance) | (self.start + 1 >= self.end)
            self.status.copy_(self.start * 2 + (stopped & act).long())

        finish = self._compile(finish)
        propose = self._triad_proposal(bucket) if self.method == "triad" else self._dflash_proposal(bucket, keys)
        event = GraphStageEvents(torch.cuda.Event)
        self.events[bucket] = event

        def step(profile):
            if profile:
                event.cycle_start.record()
            width = torch.clamp(self.end - self.start, 1, Q)
            ids = propose(width)
            if profile:
                event.after_draft.record()
            post, features = verify(ids, width)
            if profile:
                event.after_verification.record()
            finish(ids, post, width, features)
            if profile:
                event.after_postprocess.record()

        return step

    def _triad_proposal(self, bucket):
        off, drafter, storage = self.off, self.drafter, self.cache.storage

        def propose(width):
            ids = torch.where(off[None] == 0, self.anchor[:, None], drafter.mask_token_id)
            logits = triad_draft_batched(drafter, ids, self.start[:, None] + off, storage,
                                         self.start, bucket, width)
            return torch.cat((self.anchor[:, None], logits.argmax(-1)), 1)

        return self._compile(propose)

    def _dflash_proposal(self, bucket, keys):
        from .dflash import _draft_value, _raw_input_embeddings

        off, Q, draft = self.off, self.Q, self.dflash
        writes = torch.zeros(self.batch, 2 * Q, device=self.device, dtype=torch.long)
        kv = self.draft_cache.view(writes, bucket)
        scale = float(_draft_value(draft.config, "input_embedding_scale", 1.0))

        def propose(width):
            pos = (self.start - self.pending)[:, None] + off
            valid = off[None] < self.pending[:, None]
            cur = self.start[:, None] + off
            writes.copy_(torch.cat((torch.where(valid, pos, self.capacity + off), cur), 1))
            rope = torch.cat((torch.where(valid, pos, 0), cur), 1)
            ids = torch.where(off[None] == 0, self.anchor[:, None], draft.mask_token_id)
            mask = keys[None] < (self.start + width)[:, None]
            hidden = draft(target_hidden=self.context,
                           noise_embedding=_raw_input_embeddings(self.target, ids, scale),
                           position_ids=rope, attention_mask=mask[:, None, None],
                           past_key_values=kv, use_cache=True)
            tokens = draft.compute_logits(hidden[:, 1:], self.target.lm_head).argmax(-1)
            return torch.cat((self.anchor[:, None], tokens), 1)

        return self._compile(propose)

    # ---- graphs
    def _reset_for_capture(self):
        self.start.fill_(1)
        self.end.fill_(64)
        self.anchor.zero_()
        self.steps.zero_()
        self.pending.fill_(1)
        self.status.zero_()
        self.active.fill_(True)
        if self.method == "dflash":
            self.context.zero_()

    @torch.inference_mode()
    def prepare(self):
        started = time.perf_counter()
        stream = torch.cuda.Stream(device=self.device)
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
        return time.perf_counter() - started

    # ---- slot management (host side, outside decode timing)
    def _seed_dflash(self, slot, features):
        from .dflash import rotate_half

        draft = self.dflash
        length = features.shape[1]
        hidden = draft.hidden_norm(draft.fc(features))
        pos = torch.arange(length, device=hidden.device)[None]
        cos, sin = draft.rotary_emb(hidden, pos)
        for layer, dst in zip(draft.layers, self.draft_cache.layers):
            attn = layer.self_attn
            k = attn.k_norm(attn.k_proj(hidden).view(1, length, -1, attn.head_dim)).transpose(1, 2)
            dst.keys[slot, :, :length].copy_((k * cos[:, None] + rotate_half(k) * sin[:, None])[0])
            dst.values[slot, :, :length].copy_(
                attn.v_proj(hidden).view(1, length, -1, attn.head_dim).transpose(1, 2)[0])

    @torch.inference_mode()
    def load_slot(self, slot, input_ids, max_new_tokens, eos):
        """Prefill one request into a slot. Returns the prefill anchor token (int)."""
        length = input_ids.shape[1]
        if length + max_new_tokens + self.Q > self.capacity:
            raise ValueError("Prompt/output budget exceeds KV capacity")
        cache = make_cache(self.target.config)
        pre = self.target(input_ids, past_key_values=cache, use_cache=True,
                          output_hidden_states=self.method == "dflash", logits_to_keep=1)
        anchor = sample_target(pre.logits[0, -1], self.temperature)
        self.cache.adopt(slot, cache, length)
        if self.method == "dflash":
            feats = torch.cat([pre.hidden_states[i + 1] for i in self.layers], -1)
            self._seed_dflash(slot, feats)
            self.context[slot].zero_()
        self.start[slot] = length
        self.end[slot] = length + max_new_tokens
        self.anchor[slot] = anchor
        self.steps[slot] = 0
        self.pending[slot] = 0
        self.status[slot] = length * 2
        self.output[slot, :length].copy_(input_ids[0])
        self.output[slot, length] = anchor
        self.stop.fill_(eos)
        return int(anchor)

    def harvest(self, slot, length, position, eos):
        count = int(self.steps[slot])
        out = self.output[slot, length : position + 1].tolist()
        acc = [1] * count if self.method == "ar" else self.accepted[slot, :count].tolist()
        raw = [1] * count if self.method == "ar" else self.raw[slot, :count].tolist()
        return out, acc, raw

    def bucket_for(self, positions):
        bucket = ((max(positions) + self.Q + 127) // 128) * 128
        if bucket not in self.buckets:
            raise RuntimeError(f"Unprepared bucket {bucket}")
        return bucket


@torch.inference_mode()
def run_pass(runtime, requests, *, max_new_tokens, eos, profile=False, log=None):
    """Serve all requests with continuous batching. Prefill/refill is outside decode timing."""
    B = runtime.batch
    queue = list(range(len(requests)))[::-1]
    slots = [None] * B  # per slot: dict(index, length, decode_seconds, steps)
    records = [None] * len(requests)
    decode_seconds = prefill_seconds = 0.0
    step_active, cycles = [], []
    sync = torch.cuda.synchronize
    wall0 = time.perf_counter()

    def finish_slot(b, position):
        s = slots[b]
        out, acc, raw = runtime.harvest(b, s["length"], position, eos)
        r = requests[s["index"]]
        records[s["index"]] = dict(
            dataset=r["dataset"], request_key=r["request_key"], input_tokens=s["length"],
            output_tokens=len(out), decode_seconds=s["seconds"], committed=acc, raw=raw,
            finish_reason="eos" if out and out[-1] == eos else "length", output_ids=out,
        )
        slots[b] = None

    def fill(b):
        nonlocal prefill_seconds
        while queue:
            i = queue.pop()
            ids = torch.tensor([requests[i]["input_token_ids"]], dtype=torch.long, device=runtime.device)
            sync()
            t = time.perf_counter()
            anchor = runtime.load_slot(b, ids, max_new_tokens, eos)
            sync()
            prefill_seconds += time.perf_counter() - t
            slots[b] = dict(index=i, length=ids.shape[1], seconds=0.0)
            if anchor != eos:
                runtime.active[b] = True
                return
            finish_slot(b, ids.shape[1])  # prefill-only EOS: no decode steps
        runtime.active[b] = False

    for b in range(B):
        fill(b)
    positions = runtime.start.tolist()
    while any(s is not None for s in slots):
        live = [b for b in range(B) if slots[b] is not None]
        bucket = runtime.bucket_for([positions[b] for b in live])
        sync()
        t = time.perf_counter()
        runtime.graphs[bucket, profile].replay()
        status = runtime.status.tolist()  # blocking readback = end of the cycle
        dt = time.perf_counter() - t
        decode_seconds += dt
        step_active.append(len(live))
        if profile:
            cycles.append(runtime.events[bucket].collect(bucket))
        for b in live:
            slots[b]["seconds"] += dt
        positions = [s // 2 for s in status]
        for b in live:
            if status[b] % 2:
                finish_slot(b, positions[b])
                fill(b)
        if any(status[b] % 2 for b in live):
            positions = runtime.start.tolist()
    wall = time.perf_counter() - wall0
    return records, dict(decode_seconds=decode_seconds, prefill_seconds=prefill_seconds,
                         wall_seconds=wall, steps=len(step_active),
                         mean_active=sum(step_active) / max(1, len(step_active)),
                         profile=stage_profile(cycles) if profile else None)


def summarize_pass(records, info, batch):
    from statistics import fmean

    tokens = sum(r["output_tokens"] for r in records)
    counts = [r["committed"] for r in records if r["committed"]]
    per_req = [r for r in records if r["decode_seconds"] > 0]
    out = dict(
        batch=batch, requests=len(records), output_tokens=tokens,
        throughput_tok_s=tokens / info["decode_seconds"] if info["decode_seconds"] else None,
        throughput_incl_prefill_tok_s=tokens / (info["decode_seconds"] + info["prefill_seconds"]),
        per_request_tok_s=1 / fmean(r["decode_seconds"] / r["output_tokens"] for r in per_req),
        committed_per_step=fmean(map(fmean, counts)) if counts else None,
        pooled_committed_per_step=sum(map(sum, counts)) / sum(map(len, counts)) if counts else None,
        decode_seconds=info["decode_seconds"], prefill_seconds=info["prefill_seconds"],
        wall_seconds=info["wall_seconds"], cycles=info["steps"], mean_active_slots=info["mean_active"],
    )
    prof = info.get("profile")
    if prof and prof["num_cycles"]:
        n = prof["num_cycles"]
        out.update({k: v / n for k, v in prof["totals"].items()})
    return out


def write_json(path, obj):
    Path(path).write_text(json.dumps(obj, indent=2, allow_nan=False) + "\n")

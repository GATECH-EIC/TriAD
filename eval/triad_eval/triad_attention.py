"""TriAD inference attention: split-K, native GQA, and read-only KV overlay.

The optimized drafter uses this CUDA backend. No CPU reads of sequence lengths
occur. Prefix and current KV are independent sources; no concatenation or prefix
copy is performed. The caller must keep 0 <= start and 1 <= width <= Q, with
start + width <= bucket <= cache capacity.
"""

from __future__ import annotations

import torch

try:
    import triton
    import triton.language as tl
except ImportError:
    triton = None
    tl = None


if triton is not None:

    @triton.jit
    def _attention(
        QP,
        KP,
        VP,
        CP,
        START,
        WIDTH,
        PART,
        MAX,
        DEN,
        sqb: tl.constexpr,
        sqh: tl.constexpr,
        sqq: tl.constexpr,
        skb: tl.constexpr,
        skh: tl.constexpr,
        skq: tl.constexpr,
        svb: tl.constexpr,
        svh: tl.constexpr,
        svq: tl.constexpr,
        scl: tl.constexpr,
        sckv: tl.constexpr,
        sch: tl.constexpr,
        scq: tl.constexpr,
        Q: tl.constexpr,
        D: tl.constexpr,
        HK: tl.constexpr,
        GROUP: tl.constexpr,
        BUCKET: tl.constexpr,
        SPLITS: tl.constexpr,
        LAYER: tl.constexpr,
        SCALE: tl.constexpr,
        BM: tl.constexpr,
        BN: tl.constexpr,
        CHUNK: tl.constexpr,
    ):
        bh = tl.program_id(0)
        split = tl.program_id(1)
        b, h = bh // HK, bh % HK
        rows = tl.arange(0, BM)
        qi, gh = rows % Q, rows // Q
        ds = tl.arange(0, D)
        q = tl.load(
            QP + b * sqb + (h * GROUP + gh[:, None]) * sqh + qi[:, None] * sqq + ds[None, :],
            gh[:, None] < GROUP,
            0,
        )
        m = tl.full((BM,), -1.0e6, tl.float32)
        normalizer = tl.full((BM,), 0, tl.float32)
        acc = tl.full((BM, D), 0, tl.float32)
        start, width = tl.load(START), tl.load(WIDTH)
        end = start + width
        if split * CHUNK < end:
            for off in range(CHUNK // BN):
                js = split * CHUNK + off * BN + tl.arange(0, BN)
                prefix = (js < start) & (js < BUCKET)
                cur = (js >= start) & (js < end) & (js < BUCKET)
                base = CP + ((LAYER + b).to(tl.int64) * scl + h * sch)  # int64: avoid 2**31 overflow
                k = tl.load(base + js[:, None] * scq + ds[None, :], prefix[:, None], 0)
                v = tl.load(base + sckv + js[:, None] * scq + ds[None, :], prefix[:, None], 0)
                k += tl.load(
                    KP + b * skb + h * skh + (js[:, None] - start) * skq + ds[None, :],
                    cur[:, None],
                    0,
                )
                v += tl.load(
                    VP + b * svb + h * svh + (js[:, None] - start) * svq + ds[None, :],
                    cur[:, None],
                    0,
                )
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
    def _merge(
        PART,
        MAX,
        DEN,
        OUT,
        Q: tl.constexpr,
        D: tl.constexpr,
        HK: tl.constexpr,
        GROUP: tl.constexpr,
        SPLITS: tl.constexpr,
        BM: tl.constexpr,
        BS: tl.constexpr,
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


def _supported(q, k, v):
    return (
        triton is not None
        and q.ndim == k.ndim == v.ndim == 4
        and q.is_cuda
        and q.dtype == k.dtype == v.dtype == torch.bfloat16
        and q.device == k.device == v.device
        and q.shape[0] in (1, 2)
        and k.shape[0] == q.shape[0]
        and tuple(k.shape) == tuple(v.shape)
        and 1 <= q.shape[2] <= 32
        and k.shape[2] >= 1
        and q.shape[3] in (32, 64, 128)
        and k.shape[3] == q.shape[3]
        and k.shape[1] >= 1
        and q.shape[1] >= 1
        and q.shape[1] % k.shape[1] == 0
        and q.shape[1] // k.shape[1] <= 8
        and q.stride(-1) == k.stride(-1) == v.stride(-1) == 1
    )


def _run(q, k, v, cache, start, width, bucket, layer):
    b, h, length, d = q.shape
    hk = k.shape[1]
    group = h // hk
    bm = max(16, triton.next_power_of_2(group * length))
    splits = triton.cdiv(bucket, 256)
    partial = torch.empty((b * hk, splits, bm, d), device=q.device, dtype=torch.float32)
    maxima = torch.empty((b * hk, splits, bm), device=q.device, dtype=torch.float32)
    denom = torch.empty_like(maxima)
    output = torch.empty(q.shape, device=q.device, dtype=q.dtype)
    cs = cache.stride()
    _attention[(b * hk, splits)](
        q,
        k,
        v,
        cache,
        start,
        width,
        partial,
        maxima,
        denom,
        *q.stride()[:3],
        *k.stride()[:3],
        *v.stride()[:3],
        cs[0],
        cs[1],
        cs[3],
        cs[4],
        length,
        d,
        hk,
        group,
        bucket,
        splits,
        layer,
        d**-0.5,
        bm,
        64,
        256,
        num_warps=4,
    )
    _merge[(b * hk, group * length)](
        partial,
        maxima,
        denom,
        output,
        length,
        d,
        hk,
        group,
        splits,
        bm,
        triton.next_power_of_2(splits),
        num_warps=4,
    )
    return output


def overlay_attention(
    q, k_current, v_current, cache_storage, layer_start, start, valid_width, bucket
):
    """Read-only prefix + current block attention, without prefix concatenation.

    Unsupported configurations fail explicitly: this API intentionally has no
    silent fallback because fallback concatenation would defeat the experiment.
    ``start`` and ``valid_width`` must be scalar CUDA int tensors.
    """
    if not _supported(q, k_current, v_current):
        raise ValueError(
            "TriAD overlay requires CUDA BF16, B<=2, Q<=32, D=32/64/128, native GQA<=8"
        )
    if (
        k_current.shape[2] != q.shape[2]
        or cache_storage.ndim != 6
        or cache_storage.shape[1:3] != (2, 1)
        or cache_storage.shape[3] != k_current.shape[1]
        or cache_storage.shape[-1] != q.shape[-1]
        or cache_storage.dtype != q.dtype
        or cache_storage.device != q.device
        or cache_storage.stride(-1) != 1
        or layer_start < 0
        or layer_start + q.shape[0] > cache_storage.shape[0]
        or bucket < 1
        or bucket > cache_storage.shape[-2]
    ):
        raise ValueError(
            "TriAD overlay requires matching packed CUDA BF16 cache and valid layer/bucket geometry"
        )
    for length in (start, valid_width):
        if (
            length.device != q.device
            or length.dtype not in (torch.int32, torch.int64)
            or length.numel() != 1
        ):
            raise ValueError(
                "TriAD overlay lengths must be scalar CUDA int32/int64 tensors on the query device"
            )
    return _run(q, k_current, v_current, cache_storage, start, valid_width, bucket, layer_start)

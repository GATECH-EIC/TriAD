"""Untimed TriAD draft preflight: raw FFN/norm samples and unpacked SDPA draft logits."""

import json
import math
from pathlib import Path

import torch
from safetensors import safe_open
from torch.nn import functional as F

from .cache import PackedKVCache, make_cache


def _verify_weights(target, draft, path):
    peft = json.loads((path / "adapter_config.json").read_text())
    scale = peft["lora_alpha"] / peft["r"]
    if [(s.first, s.count) for s in draft.stages] != [(i, 2) for i in range(20, 36, 2)]:
        raise ValueError("The TriAD draft requires eight pairs spanning target layers 20–35")
    samples = projections = rounding_sensitive = 0
    with safe_open(path / "adapter_model.safetensors", framework="pt", device="cpu") as raw:
        for s in draft.stages:
            # the trained merged_norm is used verbatim (no folding into the FFN weights)
            key = f"base_model.model.model.layers.{s.first}.merged_norm.weight"
            if not torch.equal(s.ln2.cpu(), raw.get_tensor(key).to(s.ln2.dtype)):
                raise ValueError(f"merged_norm check failed: pair {s.first}")
            mlp = target.model.layers[s.first + 1].mlp
            prefix = f"base_model.model.model.layers.{s.first}.merged_mlp."
            gate, up = s.gu.T.chunk(2)
            for proj, packed in (("gate_proj", gate), ("up_proj", up), ("down_proj", s.down)):
                rows, cols = [torch.linspace(0, n - 1, min(8, n)).long() for n in packed.shape]
                ix = (rows[:, None], cols)
                # merged_mlp base = layer L+1's FFN only (no norm folding); layer L's FFN is skipped
                weight = getattr(mlp, proj).weight
                base = weight[ix].cpu().float()
                # Reproduce the saved frozen BF16 base *before* the adapter merge.
                # Double precision here provides an independent dot-product oracle.
                b = raw.get_tensor(prefix + proj + ".lora_B.weight")[rows].double()
                a = raw.get_tensor(prefix + proj + ".lora_A.weight")[:, cols].double()
                delta = scale * (b @ a)
                expected = base.to(weight.dtype).double() + delta
                # Bound FP32 dot-product reduction-order error, then round once.
                # A whole BF16 ULP is not generally allowed: a missing intermediate
                # rounding is detectable unless the final result lies at a midpoint.
                eps = torch.finfo(torch.float32).eps
                slack = eps * (b.shape[1] * abs(scale) * (b.abs() @ a.abs()) + expected.abs())
                low = (expected - slack).to(weight.dtype).double()
                high = (expected + slack).to(weight.dtype).double()
                actual = packed[ix].cpu().double()
                if not torch.all(torch.isfinite(actual) & (actual >= low) & (actual <= high)):
                    raise ValueError(f"Raw FFN weight check failed: pair {s.first}, {proj}")
                once = (base.double() + delta).to(weight.dtype).double()
                rounding_sensitive += int(((once < low) | (once > high)).sum())
                samples += actual.numel()
                projections += 1
    return dict(projections=projections, elements=samples, rounding_sensitive=rounding_sensitive)


def _unpacked(draft, ids, positions, cache, prefix, valid):
    """Separate branch projections, materialized valid KV, ordinary SDPA and FFN."""
    h = F.embedding(ids, draft.embedding)
    freq = positions[..., None].float() * draft.inv_freq
    phase = torch.cat((freq, freq), -1)[:, None]
    cos, sin = phase.cos().to(h.dtype), phase.sin().to(h.dtype)

    def rms(x, w=None):
        unit = F.rms_norm(x.float(), (x.shape[-1],), eps=draft.eps).to(x.dtype)
        return unit if w is None else unit * w

    def rotate(x):
        left, right = x.chunk(2, dim=-1)
        return x * cos + torch.cat((-right, left), dim=-1) * sin

    for stage in draft.stages:
        outputs = []
        for branch in range(2):
            # layer L+1's attention reads h + A_L (layer L's FFN skipped)
            x = rms(h + outputs[0] if branch else h, stage.ln[branch])
            widths = (stage.q_size, stage.kv_size, stage.kv_size)
            q, k, v = [
                (x @ w).reshape(1, x.shape[1], -1, stage.dim).transpose(1, 2)
                for w in stage.qkv[branch].split(widths, dim=-1)
            ]
            q = rotate(rms(q, stage.qn[branch]))
            k = rotate(rms(k, stage.kn[branch]))
            pk, pv = cache[stage.first + branch]
            k = torch.cat((pk[:, :, :prefix], k[:, :, :valid]), dim=2)
            v = torch.cat((pv[:, :, :prefix], v[:, :, :valid]), dim=2)
            out = F.scaled_dot_product_attention(q, k, v, enable_gqa=q.shape[1] != k.shape[1])
            outputs.append(out.transpose(1, 2).reshape(1, ids.shape[1], -1) @ stage.o[branch])
        mid = (h + outputs[0]) + outputs[1]
        unit = rms(mid, stage.ln2)
        gate, up = stage.gu.chunk(2, dim=-1)
        h = mid + F.linear(F.silu(unit @ gate) * (unit @ up), stage.down)
    return F.linear(rms(h[:, :-1], draft.norm), draft.head)


@torch.inference_mode()
def verify_draft(target, drafter, draft_path, input_token_ids):
    """Check eager real-weight logits (Q16, valid 16/7) before benchmark timing.

    Uses a private cache and up to 32 prompt tokens. The reference reuses packed
    weights, but not the packed forward, Triton kernel or benchmark runtime.
    FFN samples are independently reconstructed from the base and raw adapter.
    """
    if target.training or drafter.training:
        raise ValueError("TriAD draft verification requires eval mode")
    raw = _verify_weights(target, drafter, Path(draft_path))
    ids = torch.as_tensor(input_token_ids, device=drafter.embedding.device, dtype=torch.long)
    if ids.ndim == 1:
        ids = ids.unsqueeze(0)
    if ids.ndim != 2 or ids.shape[0] != 1 or not ids.shape[1]:
        raise ValueError("Expected one nonempty prompt")
    ids = ids[:, :32]
    prefix = ids.shape[1]
    cache = make_cache(target.config)
    prefill = target(ids, past_key_values=cache, use_cache=True, logits_to_keep=1)
    block = torch.full((1, 16), drafter.mask_token_id, dtype=torch.long, device=ids.device)
    block[:, 0] = prefill.logits[:, -1].argmax(-1)
    positions = (prefix + torch.arange(16, device=ids.device))[None]
    packed = PackedKVCache(target.config, 128, device=ids.device, dtype=drafter.embedding.dtype)
    packed.adopt(cache)
    packed.storage[..., prefix:, :].fill_(9000)
    saved = packed.storage.clone()
    comparisons = {}
    for width in (16, 7):
        args = (
            block,
            positions,
            packed.storage,
            ids.new_tensor(prefix),
            128,
            ids.new_tensor(width),
        )
        expected = _unpacked(drafter, block, positions, packed.storage, prefix, width).float()
        actual = drafter(*args).float()
        if actual.shape != expected.shape or not torch.equal(saved, packed.storage):
            raise ValueError("The TriAD draft changed the KV cache or returned the wrong logit shape")
        diff = actual - expected
        l2 = float(diff.norm() / expected.norm().clamp_min(1e-12))
        peak = float(diff.abs().max() / expected.abs().max().clamp_min(1e-12))
        if not (math.isfinite(l2) and l2 <= 0.05 and math.isfinite(peak) and peak <= 0.10):
            raise ValueError(
                f"TriAD draft unpacked logit check failed: width={width}, L2={l2}, peak={peak}"
            )
        comparisons[str(width)] = dict(relative_l2=l2, scaled_max=peak)
    return dict(prefix_tokens=prefix, raw_ffn=raw, logits=comparisons, cache_unchanged=True)

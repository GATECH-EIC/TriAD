"""Fast-dLLM-v2-aligned Qwen dense model definition."""

from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass
from functools import partial
import math
import os
from typing import Optional, Sequence, Union

import torch
import torch.nn.functional as F
from torch import nn

from transformers.activations import ACT2FN
from transformers.cache_utils import Cache, DynamicCache
from transformers.generation import GenerationMixin
from transformers.generation.utils import GenerateDecoderOnlyOutput
from transformers.modeling_flash_attention_utils import FlashAttentionKwargs
from transformers.modeling_layers import GradientCheckpointingLayer
from transformers.modeling_outputs import BaseModelOutputWithPast, CausalLMOutputWithPast
from transformers.modeling_rope_utils import ROPE_INIT_FUNCTIONS, dynamic_rope_update
from transformers.modeling_utils import PreTrainedModel
from transformers.processing_utils import Unpack
from transformers.utils import can_return_tuple

from .configuration import Fast_dLLM_QwenConfig


_DISABLE_FLEX_ATTENTION = os.environ.get("FAST_DLLM_MOE_DISABLE_FLEX_ATTENTION", "0") == "1"
_DISABLE_TORCH_COMPILE = os.environ.get("FAST_DLLM_MOE_DISABLE_TORCH_COMPILE", "0") == "1"

try:
    if _DISABLE_FLEX_ATTENTION:
        raise ImportError("FAST_DLLM_MOE_DISABLE_FLEX_ATTENTION=1")

    from torch.nn.attention.flex_attention import create_block_mask, flex_attention

    _HAS_FLEX_ATTENTION = True

    def _flex_attn_impl(q, k, v, mask=None):
        return flex_attention(q, k, v, block_mask=mask, enable_gqa=True)

    if _DISABLE_TORCH_COMPILE:
        fused_flex_attention = _flex_attn_impl
    else:
        try:
            fused_flex_attention = torch.compile(
                _flex_attn_impl,
                fullgraph=True,
                mode="max-autotune-no-cudagraphs",
            )
        except Exception:
            fused_flex_attention = _flex_attn_impl
except Exception:
    create_block_mask = None
    fused_flex_attention = None
    _HAS_FLEX_ATTENTION = False


@dataclass
class CausalLMOutputWithPastAndBlockCache(CausalLMOutputWithPast):
    block_past_key_values: Optional[Cache] = None


@dataclass
class BaseModelOutputWithPastAndBlockCache(BaseModelOutputWithPast):
    block_past_key_values: Optional[Cache] = None


def block_diff_mask(b, h, q_idx, kv_idx, block_size=None, n=None):
    x0_flag_q = q_idx >= n
    x0_flag_kv = kv_idx >= n

    block_q = torch.where(x0_flag_q, (q_idx - n) // block_size, q_idx // block_size)
    block_kv = torch.where(x0_flag_kv, (kv_idx - n) // block_size, kv_idx // block_size)

    # "Same half" as boolean algebra (XNOR) rather than ``flag_q == flag_kv``:
    # comparing two BOOLEAN expressions with == makes Inductor's value-range
    # analysis attempt an ordering on sympy Booleans, which raises
    # "A Boolean argument can only be used in Eq and Ne".  The integer
    # comparisons below are fine; only the bool-vs-bool one had to go.
    same_half = (x0_flag_q & x0_flag_kv) | ((~x0_flag_q) & (~x0_flag_kv))
    block_diagonal = (block_q == block_kv) & same_half
    offset_block_causal = (block_q > block_kv) & x0_flag_kv & (~x0_flag_q)
    block_causal = (block_q >= block_kv) & x0_flag_kv & x0_flag_q
    return block_diagonal | offset_block_causal | block_causal


def eval_block_diff_mask(q_idx, kv_idx, block_size=None):
    block_q = q_idx // block_size
    block_kv = kv_idx // block_size
    return block_q >= block_kv


def eval_ar_mask(q_idx, kv_idx):
    """Strict left-to-right mask using absolute query/key positions."""
    return q_idx >= kv_idx


def causal_train_mask(b, h, q_idx, kv_idx):
    """flex-attention predicate for the plain causal training mask (draft-KV-reuse context pass)."""
    return q_idx >= kv_idx


def draft_layer_indices(num_hidden_layers, depth, policy="uniform"):
    """Which decoder layers the shallow draft runs, for a target ``depth``.

    "uniform" spreads ``depth`` layers evenly over the whole stack, endpoints
    included; "prefix" takes layers[0:depth].  The two trade opposite costs and
    which wins is empirical, so both are supported rather than assumed:

      prefix  -- draft layer l IS the full model's layer l, fed the same input,
        so its query matches the AR cache entry at l exactly.  But the entire
        back half of the network is never executed, and the readout (norm +
        lm_head) is handed a mid-stack hidden state instead of the final one it
        was pretrained on, so the adapter must re-learn to read it.
      uniform -- every depth region contributes, and keeping layer N-1 means the
        readout still sees a last-layer representation.  The cost is that a kept
        layer's input comes from a thinned trajectory while the cache keys it
        attends came from the full one, so query and key no longer share a
        history.

    Both already carry an adapter-on/adapter-off mismatch against the cache, so
    the question is whether uniform's extra trajectory mismatch outweighs
    prefix's lost depth -- something the draft-rank probe answers before any
    training is spent.
    """

    if policy == "first_tail":
        if not 1 <= depth <= num_hidden_layers:
            raise ValueError("first_tail requires depth in [1, num_hidden_layers]")
        # Keep the first layer and the last depth-1 original layers.
        return [0] + list(range(num_hidden_layers - depth + 1, num_hidden_layers))
    if policy == "first_midfront":
        start = num_hidden_layers // 2
        if not 2 <= depth <= num_hidden_layers - start + 1:
            raise ValueError("first_midfront requires depth in [2, num_hidden_layers - num_hidden_layers // 2 + 1]")
        # Layer 0 plus depth-1 consecutive layers from the middle; the last of
        # them feeds the final norm and lm_head directly (the back is skipped).
        return [0] + list(range(start, start + depth - 1))
    if policy == "first_midfront_last":
        start = num_hidden_layers // 2
        if not 3 <= depth <= num_hidden_layers - start + 1:
            raise ValueError("first_midfront_last requires depth in [3, num_hidden_layers - num_hidden_layers // 2 + 1]")
        # Layer 0, depth-2 consecutive layers from the middle, and the final
        # layer, which alone feeds the final norm and lm_head.
        return [0] + list(range(start, start + depth - 2)) + [num_hidden_layers - 1]
    if policy == "first_pairs21_last":
        start = 21
        if depth < 3 or start + 2 * (depth - 2) > num_hidden_layers - 1:
            raise ValueError("first_pairs21_last requires depth in [3, (num_hidden_layers - 22) // 2 + 2]")
        # Layer 0 alone, depth-2 pairs (21||22), (23||24), ... from layer 21 (where the 9-stage first_tail_stride2
        # layout starts), then the final layer alone; the pairs' partners come from draft_parallel_partner_layers.
        return [0] + list(range(start, start + 2 * (depth - 2), 2)) + [num_hidden_layers - 1]
    if policy == "first_tail_pairs":
        start = num_hidden_layers - 2 * (depth - 1)
        if depth < 2 or start < 1:
            raise ValueError("first_tail_pairs requires depth in [2, num_hidden_layers // 2 + 1]")
        # Layer 0 alone, then the first layer of each pair (L, L+1) over the last 2*(depth-1) layers;
        # the pairs' partners come from draft_parallel_partner_layers.
        return [0] + list(range(start, num_hidden_layers, 2))
    if policy == "tail_pairs":
        start = num_hidden_layers - 2 * depth
        if depth < 1 or start < 0:
            raise ValueError("tail_pairs requires depth in [1, num_hidden_layers // 2]")
        # The first layer of each pair (L, L+1) over the last 2*depth layers; with
        # draft_gap_parallel_attention each L runs together with its partner L+1
        # (draft_parallel_partner_layers), and the last pair ends at the final layer.
        return list(range(start, num_hidden_layers, 2))
    if policy == "first_tail_stride2":
        start = num_hidden_layers - 2 * (depth - 1) + 1
        if depth < 2 or start < 2:
            raise ValueError("first_tail_stride2 requires depth in [2, (num_hidden_layers + 1) // 2]")
        # Layer 0 plus every other layer of the back, ending at the final layer.
        return [0] + list(range(start, num_hidden_layers, 2))
    if policy == "uniform18_plus34":
        if num_hidden_layers != 36 or depth != 19:
            raise ValueError("uniform18_plus34 requires 36 model layers and draft depth 19")
        # Preserve every baseline uniform18 layer and add only original layer34.
        return [0, 2, 4, 6, 8, 10, 12, 14, 16, 19, 21, 23, 25, 27, 29, 31, 33, 34, 35]
    if depth >= num_hidden_layers:
        return list(range(num_hidden_layers))
    if depth < 1:
        raise ValueError(f"depth must be >= 1; got {depth}")
    if policy == "prefix":
        return list(range(depth))
    if policy != "uniform":
        raise ValueError(f"policy must be 'uniform' or 'prefix'; got {policy!r}")
    if depth == 1:
        return [num_hidden_layers - 1]
    span = num_hidden_layers - 1
    # Spacing is >= 1 whenever depth <= num_hidden_layers, so the rounding is
    # injective and this yields exactly ``depth`` distinct indices.
    return sorted({round(i * span / (depth - 1)) for i in range(depth)})


def kv_reuse_draft_mask(b, h, q_idx, kv_idx, block_size=None, n=None, window_blocks=1):
    """Visibility predicate for the draft-KV-reuse pass.  True = may attend.

    Keys are laid out [clean context cache (n) | the noisy stream itself (n)],
    mirroring ``cache_strategy='ar_history'`` at inference:

      cache  -> blocks strictly OLDER than the recomputation window.  That is
        what _PrefixCacheView hands the draft: the verifier's causal,
        adapter-OFF K/V, i.e. the representation this objective exists to
        train against.
      self   -> the last ``window_blocks`` blocks ending at the query's own
        block, adapter-ON.  At inference the draft input is
        sequences[:, window_start:] + masks, so those tokens ride IN the draft
        forward and their keys are adapter-on and mask-aware, not cache
        entries.  Inside the window eval_block_diff_mask is
        block_q >= block_kv, which the (kb <= qb) term reproduces.

    ``window_blocks`` trades adapter-off staleness against draft width: at
    batch 1 the forward is weight-bandwidth-bound until roughly 200 input
    tokens, so widening the window from 1 to ~5 blocks is close to free while
    it removes the adapter-off representation mismatch from the most recent --
    and most load-bearing -- context.

    EXACTNESS, and where window_blocks > 1 stops being exact.  At inference one
    round has ONE window, so its cache/stream split sits at a single block
    boundary shared by every row.  Training noises every block at once, so each
    block is simultaneously its own round's loss block and an earlier round's
    context, and those two roles want different splits -- no single mask can
    serve both.  The rule above gives each row its own W-block window, which
    means:

      * window_blocks == 1: exact.  Split and per-row window coincide.
      * window_blocks > 1: the LOSS rows' visibility is still exact (a mask row
        in block b sees stream blocks [b-W+1, b] and cache blocks < b-W+1, the
        same as inference).  What differs is one level down: the context keys
        in blocks [b-W+1, b-1] were themselves computed here with one extra
        block adapter-ON, where inference computes them reading that block from
        the adapter-OFF cache.  A bounded second-order residual, not a
        structural error, and the price of training every block per forward --
        an exact W>1 scheme would have to noise a single window per sample and
        give up most of the signal.

    Leak-freedom is structural rather than argued case by case, which is why
    this rule replaced an earlier per-position one.  The CACHE is built from
    the CLEAN sequence, so a visible cache column c would carry every masked
    m <= c inside its layer>=1 receptive field and could hand a predictor row
    its own label -- a transitive leak no direct-visibility check catches, and
    one that trains the drafter to read keys inference never has.  Restricting
    the cache to blocks strictly older than the window removes every such path
    for any window size: those entries are causal and end before the window
    begins, and inside the window the SELF stream carries the MASK embedding at
    masked positions, so a masked token's identity is absent from every visible
    key at every depth.

    Purely positional -- independent of WHICH positions were masked -- so one
    mask serves the whole batch.  Written with &/|/~ and integer comparisons
    only: comparing two boolean expressions with == makes Inductor attempt an
    ordering on sympy Booleans (see block_diff_mask).
    """

    del b, h
    cache_kv = kv_idx < n
    key_position = torch.where(cache_kv, kv_idx, kv_idx - n)
    q_block = q_idx // block_size
    kv_block = key_position // block_size
    window_start = q_block - (window_blocks - 1)
    older_than_window = cache_kv & (kv_block < window_start)
    inside_window = (~cache_kv) & (kv_block <= q_block) & (kv_block >= window_start)
    return older_than_window | inside_window


def kv_reuse_draft_attention_mask(seqlen, block_size, device, window_blocks=1):
    """Build the pass-2 mask, preferring a flex BlockMask over a dense tensor.

    A dense [1, 1, n, 2n] bool mask forces SDPA and forfeits the block-sparse
    flex kernel the rest of this file's training paths use, which at n=2048 is
    the difference between a block-sparse attention and a masked dense one.
    The dense form is kept as the no-flex fallback (and is what the tests
    inspect, since a BlockMask cannot be indexed position by position).
    """

    if seqlen <= 0 or block_size <= 0:
        raise ValueError(f"seqlen and block_size must be positive; got {seqlen}, {block_size}")
    if window_blocks < 1:
        raise ValueError(f"window_blocks must be >= 1; got {window_blocks}")
    predicate = partial(
        kv_reuse_draft_mask,
        block_size=block_size,
        n=seqlen,
        window_blocks=window_blocks,
    )
    if _HAS_FLEX_ATTENTION and create_block_mask is not None:
        # B=None/H=None + _compile=True for the same reason as gen_mask: one
        # broadcast mask, no dense B*H materialization.
        return create_block_mask(
            predicate,
            B=None,
            H=None,
            Q_LEN=seqlen,
            KV_LEN=seqlen * 2,
            device=device,
            _compile=True,
        )

    q_indices = torch.arange(seqlen, device=device)
    kv_indices = torch.arange(seqlen * 2, device=device)
    dense = predicate(None, None, q_indices[:, None], kv_indices[None, :])
    return dense[None, None]                                  # [1, 1, n, 2n]



def sample_dflash_anchor_blocks(input_ids, labels, mask_id, width, num_anchors,
                                anchor_positions=None):
    """Pack independent [anchor, MASK x width] queries with next-token labels.

    Anchors are uniformly sampled without replacement from response tokens
    with at least one supervised successor. Fixed-size empty slots have no
    loss. Absolute positions and ignored label at each anchor preserve the
    existing shifted readout (row k predicts token k+1).
    """
    if input_ids.shape != labels.shape or input_ids.ndim != 2:
        raise ValueError("input_ids and labels must have the same [batch, sequence] shape")
    if width < 1 or num_anchors < 1 or input_ids.shape[1] < 1:
        raise ValueError("width, num_anchors and sequence length must be positive")
    batch, seqlen = input_ids.shape
    eligible = (labels[:, :-1] != -100) & (labels[:, 1:] != -100)
    if anchor_positions is None:
        count = min(num_anchors, max(seqlen - 1, 0))
        scores = torch.rand(eligible.shape, device=input_ids.device)
        scores = scores.masked_fill(~eligible, 2.0)
        anchors = scores.topk(count, dim=-1, largest=False).indices.sort(dim=-1).values
        valid = eligible.gather(1, anchors)
        if count < num_anchors:
            anchors = F.pad(anchors, (0, num_anchors - count))
            valid = F.pad(valid, (0, num_anchors - count), value=False)
    else:
        anchors = torch.as_tensor(anchor_positions, device=input_ids.device, dtype=torch.long)
        if anchors.shape != (batch, num_anchors):
            raise ValueError("anchor_positions must have shape [batch, num_anchors]")
        if bool(((anchors < 0) | (anchors >= max(seqlen - 1, 1))).any()):
            raise ValueError("anchor position outside the sequence")
        valid = (eligible.gather(1, anchors) if seqlen > 1
                 else torch.zeros_like(anchors, dtype=torch.bool))
    anchors = torch.where(valid, anchors, 0)
    offsets = torch.arange(width + 1, device=input_ids.device)
    positions = anchors[..., None] + offsets
    packed = torch.full_like(positions, mask_id)
    anchor_ids = input_ids.gather(1, anchors)
    packed[:, :, 0] = torch.where(valid, anchor_ids, mask_id)
    target = labels.gather(1, positions.clamp_max(seqlen - 1).flatten(1)).reshape_as(positions)
    within = (positions < seqlen) & (target != -100) & valid[..., None]
    # Do not supervise across an ignored prompt/padding span.
    within = within.to(torch.long).cumprod(dim=-1).bool()
    target = target.masked_fill(~within, -100)
    target[:, :, 0] = -100  # no shifted loss from the preceding packed group
    return {
        "input_ids": packed.flatten(1), "position_ids": positions.flatten(1),
        "labels": target.flatten(1), "anchors": anchors, "valid_anchors": valid,
    }


def _nld_distill_loss(student, teacher, valid, temperature=3.0, top_k=200, eta=0.5, stats=None, draft=None):
    """NLD (tri-mode) section 3.3 distillation loss on one micro-batch of draft blocks.

    student, teacher: [blocks, width, vocab] logits for draft positions 1..width;
    valid: [blocks, width] supervised positions (a prefix of each block).
    The leading m positions whose student argmax equals the teacher argmax are
    "accepted"; only the first min(m + 1, width) positions are supervised.  On
    the deduplicated union S of both top-k sets (teacher argmax always in S):
      p = softmax(t[S]/T), q = softmax(s[S]/T),
      beta = exp(-eta * sg(sum min(p, q))),
      LK = beta * KL(p||q) + (1 - beta) * TV(p, q),  CE = -log softmax(s[S])[argmax t]
    and a block's loss is the mean of LK + CE over its active positions.
    Returns (sum of block losses, number of blocks with an active position).
    Teacher targets only use the teacher's argmax -- the dataset token is never a label.
    ``draft`` ([blocks, width]), when given, holds the rollout's draft tokens: acceptance
    then compares them (not the student's argmax) with the teacher's argmax.
    """
    width = student.shape[1]
    t_arg = teacher.argmax(-1)
    proposed = student.detach().argmax(-1) if draft is None else draft
    match = (proposed == t_arg) & valid
    accepted = match.long().cumprod(-1).sum(-1)                                   # m per block
    active = valid & (torch.arange(width, device=valid.device)[None] <= accepted[:, None])
    if stats is not None:
        has = valid[:, 0]
        acc = getattr(stats, "_nld_stats", None)
        if acc is None or acc.device != valid.device:
            acc = torch.zeros(3, dtype=torch.float64, device=valid.device)
            stats._nld_stats = acc
        acc += torch.stack([has.sum(), accepted[has].sum(), active.sum()]).to(torch.float64)
    if not bool(active.any()):
        return student.sum() * 0.0, 0
    block = active.nonzero(as_tuple=True)[0]
    s, t, target = student[active], teacher[active], t_arg[active]               # [A, V]
    support = torch.cat([t.topk(top_k, -1).indices, s.detach().topk(top_k, -1).indices,
                         target[:, None]], -1).sort(-1).values
    dup = torch.zeros_like(support, dtype=torch.bool)
    dup[:, 1:] = support[:, 1:] == support[:, :-1]
    tl = t.gather(-1, support).float().masked_fill(dup, float("-inf"))
    sl = s.gather(-1, support).float().masked_fill(dup, float("-inf"))
    log_p = torch.log_softmax(tl / temperature, -1)
    log_q = torch.log_softmax(sl / temperature, -1)
    p, q = log_p.exp(), log_q.exp()
    kl = (p * (log_p.masked_fill(dup, 0.0) - log_q.masked_fill(dup, 0.0))).sum(-1)  # p = 0 on duplicates
    tv = 0.5 * (p - q).abs().sum(-1)
    beta = torch.exp(-eta * torch.minimum(p, q).sum(-1)).detach()
    lk = beta * kl + (1 - beta) * tv
    hit = (support == target[:, None]) & ~dup
    ce = -torch.where(hit, torch.log_softmax(sl, -1), 0.0).sum(-1)
    per_row = lk + ce
    blocks = int(active.any(-1).sum())
    row_count = torch.zeros(student.shape[0], device=per_row.device).index_add_(0, block, torch.ones_like(per_row))
    row_sum = torch.zeros(student.shape[0], device=per_row.device, dtype=per_row.dtype).index_add_(0, block, per_row)
    used = row_count > 0
    return (row_sum[used] / row_count[used]).sum(), blocks


def rejected_chain_attention_mask(starts, seqlen, rows):
    """Visibility for the NLD rollout re-score of each group's draft chain.

    Group g holds ``rows`` chain tokens at positions starts[g] + k.  Each sees
    cache positions strictly before starts[g] (the committed prefix) and the
    chain tokens of its own group up to itself (causal), which is the context
    the AR verify gives those drafts.  Dense, group-major, row-minor.
    """
    batch, groups = starts.shape
    n = groups * rows
    q = torch.arange(n, device=starts.device)[None, :, None]
    k = torch.arange(seqlen + n, device=starts.device)[None, None, :]
    q_group, q_row = q // rows, q % rows
    q_start = starts.gather(1, q_group.squeeze(-1).expand(batch, -1))[:, :, None]
    historical = (k < seqlen) & (k < q_start)
    dk = (k - seqlen).clamp(min=0)
    chain = (k >= seqlen) & (dk // rows == q_group) & (dk % rows <= q_row)
    return (historical | chain)[:, None]


def dflash_anchor_attention_mask(anchors, width, seqlen, block_size, use_flex=None):
    """shared_ar visibility for packed independent anchor queries.

    Cache positions strictly before this anchor are visible, including the
    current absolute block's committed history. Query tokens see only their
    own group under the existing absolute block-diffusion boundary rule.
    The latter intentionally preserves our cross-block inference behavior.
    """
    batch, groups = anchors.shape
    if groups < 1 or width < 1 or seqlen < 1 or block_size < 1:
        raise ValueError("invalid anchor attention dimensions")
    group_size = width + 1
    query_len = groups * group_size
    key_len = seqlen + query_len

    def predicate(b, h, q, k):
        q_group = (q // group_size).clamp(max=groups - 1)
        q_anchor = anchors[b, q_group]
        q_position = q_anchor + q % group_size
        dk = (k - seqlen).clamp(min=0)
        k_group = (dk // group_size).clamp(max=groups - 1)
        k_position = anchors[b, k_group] + dk % group_size
        historical = (k < seqlen) & (k < q_anchor)
        draft = ((k >= seqlen) & (q_group == k_group)
                 & (k_position // block_size <= q_position // block_size))
        return (q < query_len) & (k < key_len) & (historical | draft)

    if use_flex is None:
        use_flex = _HAS_FLEX_ATTENTION and anchors.device.type == "cuda"
    if use_flex:
        if not _HAS_FLEX_ATTENTION:
            raise ValueError("FlexAttention requested but unavailable")
        return create_block_mask(
            predicate, B=batch, H=None, Q_LEN=query_len, KV_LEN=key_len,
            device=anchors.device, _compile=True,
        )
    b = torch.arange(batch, device=anchors.device)[:, None, None]
    q = torch.arange(query_len, device=anchors.device)[None, :, None]
    k = torch.arange(key_len, device=anchors.device)[None, None, :]
    return predicate(b, 0, q, k)[:, None]


def draft_parallel_partner_layers(num_hidden_layers, kept, policy):
    """Skipped layers that run in parallel with the kept layer before them."""
    if policy == "tail_pairs":
        return [layer + 1 for layer in kept]
    if policy == "first_pairs21_last":
        return [layer + 1 for layer in kept[1:-1]]
    if policy == "first_tail_pairs":
        return [layer + 1 for layer in kept[1:]]
    return draft_gap_layers(num_hidden_layers, kept)


def draft_gap_layers(num_hidden_layers, kept):
    """Skipped layers whose two neighbours are both kept: one gap linear each."""
    kept = set(kept)
    return [s for s in range(1, num_hidden_layers - 1) if s not in kept and s - 1 in kept and s + 1 in kept]


class Fast_dLLM_QwenRMSNorm(nn.Module):
    def __init__(self, hidden_size, eps=1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(hidden_size))
        self.variance_epsilon = eps

    def forward(self, hidden_states):
        input_dtype = hidden_states.dtype
        hidden_states = hidden_states.to(torch.float32)
        variance = hidden_states.pow(2).mean(-1, keepdim=True)
        hidden_states = hidden_states * torch.rsqrt(variance + self.variance_epsilon)
        return self.weight.to(input_dtype) * hidden_states.to(input_dtype)

    def extra_repr(self):
        return f"{tuple(self.weight.shape)}, eps={self.variance_epsilon}"


class Fast_dLLM_QwenMLP(nn.Module):
    def __init__(self, config: Fast_dLLM_QwenConfig):
        super().__init__()
        self.hidden_size = config.hidden_size
        self.intermediate_size = config.intermediate_size
        self.gate_proj = nn.Linear(self.hidden_size, self.intermediate_size, bias=False)
        self.up_proj = nn.Linear(self.hidden_size, self.intermediate_size, bias=False)
        self.down_proj = nn.Linear(self.intermediate_size, self.hidden_size, bias=False)
        self.act_fn = ACT2FN[config.hidden_act]

    def forward(self, x):
        return self.down_proj(self.act_fn(self.gate_proj(x)) * self.up_proj(x))


def rotate_half(x):
    x1 = x[..., : x.shape[-1] // 2]
    x2 = x[..., x.shape[-1] // 2 :]
    return torch.cat((-x2, x1), dim=-1)


def apply_rotary_pos_emb(q, k, cos, sin, position_ids=None, unsqueeze_dim=1):
    del position_ids
    cos = cos.unsqueeze(unsqueeze_dim)
    sin = sin.unsqueeze(unsqueeze_dim)
    q_embed = (q * cos) + (rotate_half(q) * sin)
    k_embed = (k * cos) + (rotate_half(k) * sin)
    return q_embed, k_embed


def repeat_kv(hidden_states: torch.Tensor, n_rep: int) -> torch.Tensor:
    batch, num_key_value_heads, slen, head_dim = hidden_states.shape
    if n_rep == 1:
        return hidden_states
    hidden_states = hidden_states[:, :, None, :, :].expand(
        batch,
        num_key_value_heads,
        n_rep,
        slen,
        head_dim,
    )
    return hidden_states.reshape(batch, num_key_value_heads * n_rep, slen, head_dim)


class Fast_dLLM_QwenAttention(nn.Module):
    def __init__(self, config: Fast_dLLM_QwenConfig, layer_idx: int):
        super().__init__()
        self.config = config
        self.layer_idx = layer_idx
        self.head_dim = config.head_dim
        self.num_key_value_groups = config.num_attention_heads // config.num_key_value_heads
        self.scaling = self.head_dim**-0.5
        self.attention_dropout = config.attention_dropout
        self.is_causal = True
        self.q_proj = nn.Linear(
            config.hidden_size,
            config.num_attention_heads * self.head_dim,
            bias=config.attention_bias,
        )
        self.k_proj = nn.Linear(
            config.hidden_size,
            config.num_key_value_heads * self.head_dim,
            bias=config.attention_bias,
        )
        self.v_proj = nn.Linear(
            config.hidden_size,
            config.num_key_value_heads * self.head_dim,
            bias=config.attention_bias,
        )
        self.o_proj = nn.Linear(
            config.num_attention_heads * self.head_dim,
            config.hidden_size,
            bias=False,
        )
        self.q_norm = (
            Fast_dLLM_QwenRMSNorm(self.head_dim, eps=config.qk_norm_eps)
            if config.qk_norm
            else None
        )
        self.k_norm = (
            Fast_dLLM_QwenRMSNorm(self.head_dim, eps=config.qk_norm_eps)
            if config.qk_norm
            else None
        )
        self.sliding_window = (
            config.sliding_window
            if config.layer_types[layer_idx] == "sliding_attention"
            else None
        )

    def _apply_training_attention(self, query_states, key_states, value_states, attention_mask):
        # fused_flex_attention takes a flex BlockMask, never a dense tensor.
        # A plain torch.Tensor mask (the draft-KV-reuse pass builds one per
        # batch, since its visibility pattern depends on which positions were
        # masked) must fall through to the SDPA paths below.
        if (
            _HAS_FLEX_ATTENTION
            and fused_flex_attention is not None
            and not isinstance(attention_mask, torch.Tensor)
        ):
            attn_output = fused_flex_attention(query_states, key_states, value_states, mask=attention_mask)
            return attn_output.transpose(1, 2).contiguous()

        expanded_key_states = repeat_kv(key_states, self.num_key_value_groups)
        expanded_value_states = repeat_kv(value_states, self.num_key_value_groups)
        if (
            attention_mask is not None
            and attention_mask.dim() == 4
            and attention_mask.shape[1] == query_states.shape[1]
        ):
            # Per-head mask: flatten batch*heads.  A broadcast mask
            # ([B, 1, Q, K]) skips this and lets SDPA broadcast it instead --
            # reshaping here would silently mispair heads with mask rows.
            batch, heads, query_len, key_len = attention_mask.shape
            attention_mask = attention_mask.view(batch * heads, query_len, key_len)
            query_states = query_states.reshape(batch * heads, query_len, self.head_dim)
            expanded_key_states = expanded_key_states.reshape(batch * heads, key_len, self.head_dim)
            expanded_value_states = expanded_value_states.reshape(batch * heads, key_len, self.head_dim)
            attn_output = F.scaled_dot_product_attention(
                query_states,
                expanded_key_states,
                expanded_value_states,
                attn_mask=attention_mask,
                dropout_p=0.0 if not self.training else self.attention_dropout,
                is_causal=False,
            )
            return attn_output.view(batch, heads, query_len, self.head_dim).transpose(1, 2).contiguous()

        attn_output = F.scaled_dot_product_attention(
            query_states,
            expanded_key_states,
            expanded_value_states,
            attn_mask=attention_mask,
            dropout_p=0.0 if not self.training else self.attention_dropout,
            is_causal=False,
        )
        return attn_output.transpose(1, 2).contiguous()

    def forward(
        self,
        hidden_states: torch.Tensor,
        position_embeddings: tuple[torch.Tensor, torch.Tensor],
        attention_mask: Optional[torch.Tensor],
        past_key_value: Optional[Cache] = None,
        cache_position: Optional[torch.LongTensor] = None,
        update_past_key_values: Optional[bool] = False,
        block_past_key_values: Optional[Cache] = None,
        replace_position: Optional[int] = None,
        kv_reuse_pass: Optional[str] = None,
        kv_reuse_cache: Optional[Cache] = None,
        **kwargs: Unpack[FlashAttentionKwargs],
    ):
        # kv_reuse_pass routes the draft-KV-reuse TRAINING passes ("context" /
        # "draft") through the inference-style single-stream code below even
        # though self.training is True.  It arrives as an explicit argument
        # (not module state) so gradient-checkpointing replays recompute the
        # forward under the same mode instead of whatever a global happened to
        # hold at backward time.
        del kwargs
        input_shape = hidden_states.shape[:-1]
        query_shape = (*input_shape, self.config.num_attention_heads, self.head_dim)
        key_value_shape = (*input_shape, self.config.num_key_value_heads, self.head_dim)

        query_states = self.q_proj(hidden_states).view(query_shape).transpose(1, 2)
        key_states = self.k_proj(hidden_states).view(key_value_shape).transpose(1, 2)
        value_states = self.v_proj(hidden_states).view(key_value_shape).transpose(1, 2)

        if self.q_norm is not None:
            query_states = self.q_norm(query_states)
        if self.k_norm is not None:
            key_states = self.k_norm(key_states)

        cos, sin = position_embeddings
        # MDM training doubles the stream ([noisy || clean]) and repeats the
        # rotary phases per half.  Both draft-KV-reuse passes are
        # single-stream, so they take the plain full-length rotary path below.
        if self.training and kv_reuse_pass is None:
            q_1 = query_states[:, :, : query_states.shape[2] // 2]
            q_2 = query_states[:, :, query_states.shape[2] // 2 :]
            k_1 = key_states[:, :, : key_states.shape[2] // 2]
            k_2 = key_states[:, :, key_states.shape[2] // 2 :]
            q_1, k_1 = apply_rotary_pos_emb(q_1, k_1, cos, sin)
            q_2, k_2 = apply_rotary_pos_emb(q_2, k_2, cos, sin)
            query_states = torch.cat((q_1, q_2), dim=-2)
            key_states = torch.cat((k_1, k_2), dim=-2)
        else:
            query_states, key_states = apply_rotary_pos_emb(query_states, key_states, cos, sin)

        if block_past_key_values is not None:
            if len(block_past_key_values) <= self.layer_idx:
                cache_kwargs = {"sin": sin, "cos": cos, "cache_position": cache_position}
                key_states, value_states = block_past_key_values.update(
                    key_states,
                    value_states,
                    self.layer_idx,
                    cache_kwargs,
                )
            else:
                block_cache_key_states = block_past_key_values[self.layer_idx][0]
                block_cache_value_states = block_past_key_values[self.layer_idx][1]
                block_cache_key_states[:, :, replace_position : replace_position + key_states.shape[2]] = key_states
                block_cache_value_states[:, :, replace_position : replace_position + value_states.shape[2]] = value_states
                key_states = block_cache_key_states
                value_states = block_cache_value_states

        # Draft-KV-reuse pass 2 receives the context cache as ``kv_reuse_cache``
        # rather than ``past_key_value``.  transformers'
        # GradientCheckpointingLayer.__call__ nulls out past_key_value/
        # past_key_values/layer_past and forces use_cache=False on EVERY
        # checkpointed layer call while self.training is True -- with
        # --gradient_checkpointing on (the training default) that silently
        # removes the very cache this objective is built around.  The guard
        # exists because a cache WRITE would be duplicated by recompute; a
        # read-only reuse is idempotent, so routing it around the guard is
        # correct, not a workaround.  (Pass 1 writes, so it instead disables
        # checkpointing outright -- free, since it runs under no_grad.)
        if kv_reuse_pass == "draft" and kv_reuse_cache is not None:
            if len(kv_reuse_cache) > self.layer_idx:
                key_states = torch.cat(
                    (kv_reuse_cache[self.layer_idx][0], key_states), dim=-2
                )
                value_states = torch.cat(
                    (kv_reuse_cache[self.layer_idx][1], value_states), dim=-2
                )
        # The KV cache is otherwise an inference mechanism, except in
        # draft-KV-reuse pass 1 ("context"), which WRITES the clean adapter-off
        # cache -- exactly the verify half of the inference round.
        elif (not self.training or kv_reuse_pass is not None) and past_key_value is not None:
            if update_past_key_values:
                cache_kwargs = {"sin": sin, "cos": cos, "cache_position": cache_position}
                key_states, value_states = past_key_value.update(
                    key_states,
                    value_states,
                    self.layer_idx,
                    cache_kwargs,
                )
            elif len(past_key_value) > self.layer_idx:
                # Draft/verification passes must be able to consume a prefix cache
                # without mutating it.  The original inference copy accidentally
                # omitted this branch even though the training-script copy had it.
                key_states = torch.cat((past_key_value[self.layer_idx][0], key_states), dim=-2)
                value_states = torch.cat((past_key_value[self.layer_idx][1], value_states), dim=-2)

        if self.training:
            attn_output = self._apply_training_attention(
                query_states,
                key_states,
                value_states,
                attention_mask,
            )
        else:
            expanded_key_states = repeat_kv(key_states, self.num_key_value_groups)
            expanded_value_states = repeat_kv(value_states, self.num_key_value_groups)
            attn_output = F.scaled_dot_product_attention(
                query_states,
                expanded_key_states,
                expanded_value_states,
                attn_mask=attention_mask,
                dropout_p=0.0,
                is_causal=attention_mask is None,
            )
            attn_output = attn_output.transpose(1, 2).contiguous()

        attn_output = attn_output.reshape(*input_shape, -1).contiguous()
        attn_output = self.o_proj(attn_output)
        return attn_output


class Fast_dLLM_QwenDecoderLayer(GradientCheckpointingLayer):
    def __init__(self, config: Fast_dLLM_QwenConfig, layer_idx: int):
        super().__init__()
        self.hidden_size = config.hidden_size
        self.self_attn = Fast_dLLM_QwenAttention(config=config, layer_idx=layer_idx)
        self.mlp = Fast_dLLM_QwenMLP(config)
        self.input_layernorm = Fast_dLLM_QwenRMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.post_attention_layernorm = Fast_dLLM_QwenRMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.attention_type = config.layer_types[layer_idx]

    def forward(
        self,
        hidden_states: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        position_ids: Optional[torch.LongTensor] = None,
        past_key_value: Optional[Cache] = None,
        use_cache: Optional[bool] = False,
        cache_position: Optional[torch.LongTensor] = None,
        position_embeddings: Optional[tuple[torch.Tensor, torch.Tensor]] = None,
        update_past_key_values: Optional[bool] = False,
        use_block_cache: Optional[bool] = False,
        block_past_key_values: Optional[Cache] = None,
        replace_position: Optional[int] = None,
        **kwargs,
    ):
        del position_ids, use_block_cache
        # draft_gap_parallel_attention: the skipped layer after this one also
        # attends from this layer's input (its own norm, attention and K/V
        # slot); both outputs join the residual before this layer's MLP.
        parallel_attention = kwargs.pop("parallel_attention", None)
        # draft_gap_parallel_ffn_sum (arm TPLM8G): both attentions on the same input as above, then ONE FFN
        # (self.merged_mlp: the two layers' FFN weights summed, their post-attention norm weights folded in).
        parallel_ffn_sum = kwargs.pop("parallel_ffn_sum", False)
        residual = hidden_states
        hidden_states = self.input_layernorm(hidden_states)
        hidden_states = self.self_attn(
            hidden_states=hidden_states,
            attention_mask=attention_mask,
            past_key_value=past_key_value,
            use_cache=use_cache,
            cache_position=cache_position,
            position_embeddings=position_embeddings,
            update_past_key_values=update_past_key_values,
            block_past_key_values=block_past_key_values,
            replace_position=replace_position,
            **kwargs,
        )
        if parallel_attention is not None and parallel_ffn_sum:
            partner = parallel_attention
            # arm TPLM8Gseq: SEQUENTIAL pair -- layer L+1's attention reads x + a_L (layer L's FFN skipped)
            partner_attn = partner.self_attn(
                hidden_states=partner.input_layernorm(residual + hidden_states),
                attention_mask=attention_mask,
                past_key_value=past_key_value,
                use_cache=use_cache,
                cache_position=cache_position,
                position_embeddings=position_embeddings,
                update_past_key_values=update_past_key_values,
                block_past_key_values=block_past_key_values,
                replace_position=replace_position,
                **kwargs,
            )
            mid = residual + (hidden_states + partner_attn)
            return mid + self.merged_mlp(self.merged_norm(mid))
        if parallel_attention is not None:
            hidden_states = hidden_states + parallel_attention.self_attn(
                hidden_states=parallel_attention.input_layernorm(residual),
                attention_mask=attention_mask,
                past_key_value=past_key_value,
                use_cache=use_cache,
                cache_position=cache_position,
                position_embeddings=position_embeddings,
                update_past_key_values=update_past_key_values,
                block_past_key_values=block_past_key_values,
                replace_position=replace_position,
                **kwargs,
            )
        hidden_states = residual + hidden_states

        residual = hidden_states
        hidden_states = self.post_attention_layernorm(hidden_states)
        hidden_states = self.mlp(hidden_states)
        hidden_states = residual + hidden_states
        return hidden_states


class Fast_dLLM_QwenPreTrainedModel(PreTrainedModel):
    config_class = Fast_dLLM_QwenConfig
    base_model_prefix = "model"
    supports_gradient_checkpointing = True
    _no_split_modules = ["Fast_dLLM_QwenDecoderLayer"]
    _skip_keys_device_placement = ["past_key_values"]
    _supports_flash_attn_2 = True
    _supports_sdpa = True
    _supports_flex_attn = _HAS_FLEX_ATTENTION
    _supports_cache_class = True
    _supports_quantized_cache = True
    _supports_static_cache = True
    _supports_attention_backend = True
    _can_record_outputs = {
        "hidden_states": Fast_dLLM_QwenDecoderLayer,
        "attentions": Fast_dLLM_QwenAttention,
    }

    @classmethod
    def from_pretrained(cls, *args, **kwargs):
        loaded = super().from_pretrained(*args, **kwargs)
        model = loaded[0] if isinstance(loaded, tuple) else loaded
        inner = model if isinstance(model, Fast_dLLM_QwenModel) else getattr(model, "model", None)
        if inner is not None and getattr(inner, "_draft_gap_parallel_ffn_sum", False):
            inner.build_merged_mlps()
        return loaded

    def _init_weights(self, module):
        std = self.config.initializer_range
        if isinstance(module, nn.Linear):
            module.weight.data.normal_(mean=0.0, std=std)
            if module.bias is not None:
                module.bias.data.zero_()
        elif isinstance(module, nn.Embedding):
            module.weight.data.normal_(mean=0.0, std=std)
            if module.padding_idx is not None:
                module.weight.data[module.padding_idx].zero_()
        elif isinstance(module, Fast_dLLM_QwenRMSNorm):
            module.weight.data.fill_(1.0)


class Fast_dLLM_QwenRotaryEmbedding(nn.Module):
    def __init__(self, config: Fast_dLLM_QwenConfig, device=None):
        super().__init__()
        if hasattr(config, "rope_scaling") and isinstance(config.rope_scaling, dict):
            self.rope_type = config.rope_scaling.get("rope_type", config.rope_scaling.get("type"))
        else:
            self.rope_type = "default"
        self.max_seq_len_cached = config.max_position_embeddings
        self.original_max_seq_len = config.max_position_embeddings
        self.config = config
        self.rope_init_fn = ROPE_INIT_FUNCTIONS[self.rope_type]
        inv_freq, self.attention_scaling = self.rope_init_fn(self.config, device)
        self.register_buffer("inv_freq", inv_freq, persistent=False)
        self.original_inv_freq = self.inv_freq

    @torch.no_grad()
    @dynamic_rope_update
    def forward(self, x, position_ids):
        inv_freq_expanded = self.inv_freq[None, :, None].float().expand(
            position_ids.shape[0],
            -1,
            1,
        ).to(x.device)
        position_ids_expanded = position_ids[:, None, :].float()
        device_type = x.device.type if isinstance(x.device.type, str) and x.device.type != "mps" else "cpu"
        with torch.autocast(device_type=device_type, enabled=False):
            freqs = (inv_freq_expanded.float() @ position_ids_expanded.float()).transpose(1, 2)
            emb = torch.cat((freqs, freqs), dim=-1)
            cos = emb.cos() * self.attention_scaling
            sin = emb.sin() * self.attention_scaling
        return cos.to(dtype=x.dtype), sin.to(dtype=x.dtype)


class Fast_dLLM_QwenModel(Fast_dLLM_QwenPreTrainedModel):
    def __init__(self, config: Fast_dLLM_QwenConfig):
        super().__init__(config)
        self.padding_idx = config.pad_token_id
        self.vocab_size = config.vocab_size
        self.bd_size = config.bd_size
        self.embed_tokens = nn.Embedding(config.vocab_size, config.hidden_size, self.padding_idx)
        self.layers = nn.ModuleList(
            [Fast_dLLM_QwenDecoderLayer(config, layer_idx) for layer_idx in range(config.num_hidden_layers)]
        )
        self.norm = Fast_dLLM_QwenRMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.rotary_emb = Fast_dLLM_QwenRotaryEmbedding(config=config)
        self._draft_gap_parallel_layers = set()
        if getattr(config, "draft_gap_parallel_attention", False):
            depths = list(getattr(config, "draft_depth_set", None) or [])
            if len(depths) != 1:
                raise ValueError("draft_gap_parallel_attention needs exactly one draft depth")
            policy = getattr(config, "draft_layer_policy", "uniform")
            kept = draft_layer_indices(config.num_hidden_layers, depths[0], policy)
            gaps = draft_parallel_partner_layers(config.num_hidden_layers, kept, policy)
            if not gaps:
                raise ValueError(f"draft_gap_parallel_attention: draft layers {kept} leave no single skipped layer")
            self._draft_gap_parallel_layers = set(gaps)
        self._draft_gap_parallel_ffn_sum = False
        if getattr(config, "draft_gap_parallel_ffn_sum", False):
            if not self._draft_gap_parallel_layers:
                raise ValueError("draft_gap_parallel_ffn_sum requires draft_gap_parallel_attention")
            self._draft_gap_parallel_ffn_sum = True
            for partner in sorted(self._draft_gap_parallel_layers):
                self.layers[partner - 1].merged_mlp = Fast_dLLM_QwenMLP(config)
                # trainable norm of the merged FFN (arm TPLM8Gsec)
                self.layers[partner - 1].merged_norm = Fast_dLLM_QwenRMSNorm(config.hidden_size, eps=config.rms_norm_eps)
            self._merged_mlp_ready = False
        # Every decoder layer by index (a plain list, not registered): inference
        # swaps a draft subset into self.layers, and a pair runs a skipped layer.
        self._draft_full_layers = list(self.layers)
        self.gradient_checkpointing = True
        self.post_init()

    def get_input_embeddings(self):
        return self.embed_tokens

    def set_input_embeddings(self, value):
        self.embed_tokens = value

    def eval_mask(self, seqlen, block_size, cache_seq_len, device=None):
        q_indices = torch.arange(seqlen, device=device) + cache_seq_len
        k_indices = torch.arange(seqlen + cache_seq_len, device=device)
        return eval_block_diff_mask(
            q_idx=q_indices[:, None],
            kv_idx=k_indices[None, :],
            block_size=block_size,
        )

    def ar_mask(self, seqlen, cache_seq_len, device=None):
        q_indices = torch.arange(seqlen, device=device) + cache_seq_len
        k_indices = torch.arange(seqlen + cache_seq_len, device=device)
        return eval_ar_mask(
            q_idx=q_indices[:, None],
            kv_idx=k_indices[None, :],
        )

    def apply_padding_mask(self, structural_mask, padding_mask, batch_size):
        """Combine a standard 2D tokenizer mask with an AR/diffusion mask."""
        if padding_mask is None:
            return structural_mask
        if padding_mask.dim() != 2:
            raise ValueError(
                "Fast-dLLM expects a 2D [batch, key_length] attention_mask; "
                f"got shape {tuple(padding_mask.shape)}."
            )
        key_length = structural_mask.shape[-1]
        if padding_mask.shape != (batch_size, key_length):
            raise ValueError(
                "attention_mask must cover the complete cached prefix plus current input: "
                f"expected {(batch_size, key_length)}, got {tuple(padding_mask.shape)}."
            )
        return structural_mask[None, None, :, :] & padding_mask[:, None, None, :].bool()

    def _cached_training_mask(self, key, build):
        """Memoize a training attention mask across steps.

        Every training mask here is a pure function of (seqlen, block_size,
        device) -- all constant for an entire run -- yet the forward rebuilt
        one (draft-KV-reuse: two) on every micro-batch.  create_block_mask
        evaluates the predicate over the whole block grid and, with
        _compile=True, goes through torch.compile's guard machinery each call;
        at 32 accumulation steps that is 32-64 rebuilds per optimizer step of
        an object that never changes.  Keyed by device too, so a model moved
        between devices cannot serve a stale mask.
        """

        cache = getattr(self, "_training_mask_cache", None)
        if cache is None:
            cache = {}
            self._training_mask_cache = cache
        hit = cache.get(key)
        if hit is None:
            hit = build()
            cache[key] = hit
        return hit

    def gen_causal_mask(self, seqlen, batch_size, num_heads, device):
        """Plain causal training mask (draft-KV-reuse context pass, single stream)."""
        if _HAS_FLEX_ATTENTION and create_block_mask is not None:
            # B=None/H=None + _compile=True for the same reason as gen_mask
            # below: one broadcast mask, no dense B*H materialization.
            return create_block_mask(
                causal_train_mask,
                B=None,
                H=None,
                Q_LEN=seqlen,
                KV_LEN=seqlen,
                device=device,
                _compile=True,
            )

        positions = torch.arange(seqlen, device=device)
        dense_mask = eval_ar_mask(positions[:, None], positions[None, :])
        return dense_mask.unsqueeze(0).unsqueeze(0).expand(batch_size, num_heads, -1, -1)

    def gen_mask(self, seqlen, block_size, batch_size, num_heads, device):
        if _HAS_FLEX_ATTENTION and create_block_mask is not None:
            # B=None/H=None: the block-diffusion predicate depends only on
            # (q, kv) positions, so FlexAttention broadcasts one mask over the
            # batch and all heads.  Passing the real B/H made the uncompiled
            # helper materialize B*H identical dense copies and then reduce
            # them as int64 -- 1x28x4096x4096 bool became a 3.8GB int64 sum at
            # block_size 2048 (training doubles the length), i.e. multi-GB OOM
            # before any weight was touched.  _compile=True skips the dense
            # materialization entirely, and device= builds it in place.
            del batch_size, num_heads
            return create_block_mask(
                partial(block_diff_mask, block_size=block_size, n=seqlen),
                B=None,
                H=None,
                Q_LEN=seqlen * 2,
                KV_LEN=seqlen * 2,
                device=device,
                _compile=True,
            )

        q_indices = torch.arange(seqlen * 2, device=device)
        kv_indices = torch.arange(seqlen * 2, device=device)
        dense_mask = block_diff_mask(
            None,
            None,
            q_indices[:, None],
            kv_indices[None, :],
            block_size=block_size,
            n=seqlen,
        )
        return dense_mask.unsqueeze(0).unsqueeze(0).expand(batch_size, num_heads, -1, -1)

    def forward(
        self,
        input_ids: Optional[torch.LongTensor] = None,
        labels: Optional[torch.LongTensor] = None,
        attention_mask: Optional[torch.Tensor] = None,
        position_ids: Optional[torch.LongTensor] = None,
        past_key_values: Optional[Cache] = None,
        inputs_embeds: Optional[torch.FloatTensor] = None,
        use_cache: Optional[bool] = None,
        cache_position: Optional[torch.LongTensor] = None,
        update_past_key_values: Optional[bool] = False,
        block_size: Optional[int] = 32,
        use_block_cache: Optional[bool] = False,
        block_past_key_values: Optional[Cache] = None,
        replace_position: Optional[int] = None,
        generation_mode: Optional[str] = None,
        prebuilt_attention_mask: Optional[torch.Tensor] = None,
        kv_reuse_pass: Optional[str] = None,
        layer_indices: Optional[Sequence[int]] = None,
        **kwargs,
    ):
        del kwargs
        if getattr(self, "_draft_gap_parallel_ffn_sum", False) and not self._merged_mlp_ready:
            self.build_merged_mlps()
        if kv_reuse_pass not in (None, "context", "draft"):
            raise ValueError(
                f"kv_reuse_pass must be None, 'context', or 'draft'; got {kv_reuse_pass!r}"
            )
        if layer_indices is not None:
            layer_indices = list(layer_indices)
            if not layer_indices:
                raise ValueError("layer_indices must be non-empty")
            if not all(
                0 <= i < self.config.num_hidden_layers for i in layer_indices
            ):
                raise ValueError(
                    f"layer_indices must lie in [0, {self.config.num_hidden_layers}); "
                    f"got {layer_indices}"
                )
            if list(layer_indices) != sorted(set(layer_indices)):
                raise ValueError("layer_indices must be strictly increasing")
        block_size = block_size or self.bd_size
        padding_mask = attention_mask
        if generation_mode is None:
            generation_mode = getattr(self, "_fast_dllm_generation_mode", "diffusion")
        if generation_mode not in {"ar", "diffusion"}:
            raise ValueError(
                f"generation_mode must be 'ar' or 'diffusion', got {generation_mode!r}."
            )
        if generation_mode == "ar" and use_block_cache:
            raise ValueError("use_block_cache is only valid in diffusion mode.")
        if (input_ids is None) ^ (inputs_embeds is not None):
            raise ValueError("You must specify exactly one of input_ids or inputs_embeds")

        if inputs_embeds is None:
            inputs_embeds = self.embed_tokens(input_ids)

        if use_cache and past_key_values is None:
            past_key_values = DynamicCache()
        if use_block_cache and block_past_key_values is None:
            block_past_key_values = DynamicCache()

        if cache_position is None:
            past_seen_tokens = past_key_values.get_seq_length() if past_key_values is not None else 0
            # MDM training halves the positions because the input is the
            # doubled [noisy || clean] stream; the single-stream draft-KV-reuse
            # passes need full-length positions (else branch).
            if self.training and kv_reuse_pass is None:
                cache_position = torch.arange(
                    past_seen_tokens,
                    past_seen_tokens + inputs_embeds.shape[1] // 2,
                    device=inputs_embeds.device,
                )
            elif use_block_cache:
                block_start_position = past_seen_tokens + replace_position if replace_position is not None else past_seen_tokens
                cache_position = torch.arange(
                    block_start_position,
                    block_start_position + inputs_embeds.shape[1],
                    device=inputs_embeds.device,
                )
            else:
                cache_position = torch.arange(
                    past_seen_tokens,
                    past_seen_tokens + inputs_embeds.shape[1],
                    device=inputs_embeds.device,
                )

        if position_ids is None:
            position_ids = cache_position.unsqueeze(0)

        if self.training:
            if kv_reuse_pass == "context":
                # Pass 1 of draft-KV-reuse training: plain causal over the
                # clean stream, writing the adapter-off cache -- the exact
                # attention the verifier's AR cache is built with at inference
                # (the old 2n clean stream was block-causal, which is one of
                # the representation mismatches this mode exists to remove).
                attention_mask = self._cached_training_mask(
                    ("causal", int(inputs_embeds.shape[1]), str(inputs_embeds.device)),
                    lambda: self.gen_causal_mask(
                        inputs_embeds.shape[1],
                        inputs_embeds.shape[0],
                        self.config.num_attention_heads,
                        inputs_embeds.device,
                    ),
                )
            elif kv_reuse_pass == "draft":
                # Pass 2: the caller prebuilds the per-sample [B, 1, n, 2n]
                # visibility (it depends on which positions were masked).
                if prebuilt_attention_mask is None:
                    raise ValueError(
                        "kv_reuse_pass='draft' requires prebuilt_attention_mask"
                    )
                attention_mask = prebuilt_attention_mask
                # Tensor-only: with flex available the builder returns a
                # BlockMask, which has no .dtype -- reading it unconditionally
                # (as an earlier revision did) turns the fast path into an
                # AttributeError the moment flex is present.
                if (
                    isinstance(attention_mask, torch.Tensor)
                    and attention_mask.dtype != torch.bool
                ):
                    attention_mask = attention_mask.bool()
            else:
                attention_mask = self._cached_training_mask(
                    ("bd", int(labels.shape[1]), int(self.bd_size), str(inputs_embeds.device)),
                    lambda: self.gen_mask(
                        labels.shape[1],
                        self.bd_size,
                        labels.shape[0],
                        self.config.num_attention_heads,
                        inputs_embeds.device,
                    ),
                )
        else:
            if prebuilt_attention_mask is not None:
                # Caller-supplied full boolean attention matrix (True = may
                # attend) over [cache | current] columns.  Used by quadratic
                # self-speculation, whose mixed verify/draft layout cannot be
                # expressed by the built-in ar/diffusion masks.  The 2D
                # padding-mask path is intentionally bypassed.
                attention_mask = prebuilt_attention_mask
                if attention_mask.dim() == 2:
                    attention_mask = attention_mask[None, None, :, :]
                attention_mask = attention_mask.to(device=inputs_embeds.device)
                if attention_mask.dtype != torch.bool:
                    attention_mask = attention_mask.bool()
            elif use_block_cache and block_past_key_values is not None and block_past_key_values.get_seq_length() != 0:
                attention_mask = None
            elif generation_mode == "ar":
                attention_mask = self.ar_mask(
                    inputs_embeds.shape[1],
                    past_key_values.get_seq_length() if past_key_values is not None else 0,
                    device=inputs_embeds.device,
                )
                attention_mask = self.apply_padding_mask(
                    attention_mask,
                    padding_mask,
                    inputs_embeds.shape[0],
                )
            else:
                attention_mask = self.eval_mask(
                    inputs_embeds.shape[1],
                    block_size,
                    past_key_values.get_seq_length() if past_key_values is not None else 0,
                    device=inputs_embeds.device,
                )
                attention_mask = self.apply_padding_mask(
                    attention_mask,
                    padding_mask,
                    inputs_embeds.shape[0],
                )

        hidden_states = inputs_embeds
        position_embeddings = self.rotary_emb(hidden_states, position_ids)

        # layer_indices selects the subset the draft-KV-reuse pass 2 runs; see
        # draft_layer_indices for the prefix-vs-uniform trade.  Each layer keeps
        # its own layer_idx, so it still reads its own slot of the cache.
        #
        # When it is None we must ITERATE the ModuleList, not index it by
        # position: inference selects layers by swapping self.layers for a
        # shorter subset (_SubsetDraftLayers), so range(num_hidden_layers)
        # would run off the end of the swapped list.  Slicing is safe on a
        # short list, indexing is not.
        if layer_indices is None:
            active = list(self.layers[: self.config.num_hidden_layers])
        else:
            active = [self.layers[index] for index in layer_indices]
        # See the attention forward: the draft pass must not hand its cache to
        # a checkpointed layer under the name transformers strips.
        draft_reads_cache = kv_reuse_pass == "draft"
        # draft_gap_parallel_attention: a kept layer whose successor is a gap
        # layer not executed in this pass runs that layer's attention in
        # parallel (see the decoder layer).  A full-depth pass runs every
        # layer, so it never pairs.
        executed_real = {getattr(getattr(layer, "self_attn", None), "layer_idx", None) for layer in active}
        for decoder_layer in active:
            real_layer = getattr(getattr(decoder_layer, "self_attn", None), "layer_idx", None)
            parallel = {}
            if (real_layer is not None and real_layer + 1 in self._draft_gap_parallel_layers
                    and real_layer + 1 not in executed_real):
                parallel["parallel_attention"] = self._draft_full_layers[real_layer + 1]
                if self._draft_gap_parallel_ffn_sum:
                    parallel["parallel_ffn_sum"] = True
            hidden_states = decoder_layer(
                hidden_states,
                attention_mask=attention_mask,
                position_ids=position_ids,
                past_key_value=None if draft_reads_cache else past_key_values,
                use_cache=use_cache,
                cache_position=cache_position,
                position_embeddings=position_embeddings,
                update_past_key_values=update_past_key_values,
                use_block_cache=use_block_cache,
                block_past_key_values=block_past_key_values,
                replace_position=replace_position,
                kv_reuse_pass=kv_reuse_pass,
                kv_reuse_cache=past_key_values if draft_reads_cache else None,
                **parallel,
            )

        hidden_states = self.norm(hidden_states)
        output = BaseModelOutputWithPastAndBlockCache(
            last_hidden_state=hidden_states,
            past_key_values=past_key_values if use_cache else None,
            block_past_key_values=block_past_key_values if use_block_cache else None,
        )
        return output


@contextmanager
def _gradient_checkpointing_disabled(root):
    """Turn off gradient checkpointing on every submodule that has it on.

    Used for draft-KV-reuse pass 1, which WRITES a KV cache: recompute would
    run cache.update() a second time and corrupt it, which is exactly why
    transformers' GradientCheckpointingLayer refuses to pass a cache through.
    The pass runs under no_grad, so there are no activations to trade away and
    disabling costs nothing.
    """

    toggled = [m for m in root.modules() if getattr(m, "gradient_checkpointing", False)]
    for module in toggled:
        module.gradient_checkpointing = False
    try:
        yield
    finally:
        for module in toggled:
            module.gradient_checkpointing = True


@contextmanager
def _peft_adapters_disabled(root):
    """Temporarily route every PEFT-wrapped module through its base weights.

    Duck-typed on PEFT's BaseTunerLayer/ModulesToSaveWrapper interface
    (``enable_adapters`` + ``disable_adapters``) so this file stays free of a
    peft import.  Only modules whose adapters are currently ENABLED are
    toggled, and exactly those are restored -- a module the caller already
    disabled stays disabled afterwards.
    """

    toggled = []
    for module in root.modules():
        enable = getattr(module, "enable_adapters", None)
        if callable(enable) and not bool(getattr(module, "disable_adapters", False)):
            enable(False)
            toggled.append(enable)
    try:
        yield
    finally:
        for enable in toggled:
            enable(True)


def _base_weight(module):
    return getattr(module, "base_layer", module).weight


# arm TPLM8Gavg (2026-12-08, user request): AVERAGE instead of SUM -- gate, up and down of the merged FFN
# are all (W_L*g_L + W_{L+1}*g_{L+1}) / 2 resp. (D_L + D_{L+1}) / 2. Still a single FFN weight set.
FFN_MERGE_SCALE = 0.5
# arm TPLM8Gsec (2026-12-09, user request): trainable norm before the merged FFN
FFN_NORM_MODE = 'second_train'


@torch.no_grad()
def _build_merged_mlps(model):
    """Fill every layers[L].merged_mlp / merged_norm from layers L and L+1 (arm TPLM8Gseq, mode second_train, sequential attentions)."""
    for partner in sorted(model._draft_gap_parallel_layers):
        mine, other = model._draft_full_layers[partner - 1], model._draft_full_layers[partner]
        merged = mine.merged_mlp
        norm = mine.merged_norm
        if hasattr(norm, "modules_to_save") or hasattr(norm, "original_module"):
            raise RuntimeError("merged_norm is already PEFT-wrapped: merged FFNs must be built in from_pretrained")
        g_mine = mine.post_attention_layernorm.weight.float()[None, :]
        g_other = other.post_attention_layernorm.weight.float()[None, :]
        for name in ("gate_proj", "up_proj"):
            target = _base_weight(getattr(merged, name))
            w_mine = _base_weight(getattr(mine.mlp, name)).float()
            w_other = _base_weight(getattr(other.mlp, name)).float()
            # FFN_NORM_MODE == "second_train": layer L+1's FFN weights as they are (no norm folding)
            target.copy_(w_other)
        _base_weight(merged.down_proj).copy_(_base_weight(other.mlp.down_proj).float())
        norm.weight.copy_(g_other[0])  # layer L+1's post-attention norm weight; trainable (modules_to_save)
    print(f"[TPLM8Gseq] merged FFNs built: FFN_MERGE_SCALE={FFN_MERGE_SCALE} FFN_NORM_MODE={FFN_NORM_MODE}", flush=True)
    model._merged_mlp_ready = True


Fast_dLLM_QwenModel.build_merged_mlps = _build_merged_mlps


class Fast_dLLM_QwenForCausalLM(Fast_dLLM_QwenPreTrainedModel, GenerationMixin):
    _tied_weights_keys = ["lm_head.weight"]
    _tp_plan = {"lm_head": "colwise_rep"}
    _pp_plan = {"lm_head": (["hidden_states"], ["logits"])}

    def __init__(self, config):
        super().__init__(config)
        self.model = Fast_dLLM_QwenModel(config)
        self.vocab_size = config.vocab_size
        self.lm_head = nn.Linear(config.hidden_size, config.vocab_size, bias=False)
        self.post_init()

    def _sample_kv_reuse_depth(self):
        """Deterministic round-robin over the configured depth set.

        Round-robin rather than random so that within any window of
        len(depth_set) micro-batches every depth (in particular the full
        depth) is visited: with gradient accumulation >= len(depth_set), every
        optimizer step then touches every trainable parameter, which keeps
        DeepSpeed's missing-gradient accounting satisfied without relying on
        the dummy-grad fallback below.
        """

        depth_set = getattr(self.config, "draft_depth_set", None) or [
            self.config.num_hidden_layers
        ]
        cursor = getattr(self, "_kv_reuse_depth_cursor", 0)
        self._kv_reuse_depth_cursor = cursor + 1
        return int(depth_set[cursor % len(depth_set)])

    @torch.no_grad()
    def _accumulate_position_stats(self, logits, labels, group_size, chunk=1024):
        """Add per-draft-position CE sums/counts to ``self._position_stats``.

        Uses the same shifted pairing and float32 CE as the training loss.
        Position k (1..width) is the k-th token after the anchor; position 1 is
        read out from the anchor row.  Logging only: no gradient, no effect on
        the loss.  DraftPositionLossCallback reduces and resets it per step.
        """
        shift_logits = logits[:, :-1]
        shift_labels = labels[:, 1:]
        position = torch.arange(1, labels.shape[1], device=labels.device) % group_size
        position = position.expand_as(shift_labels)
        index = (shift_labels != -100).nonzero(as_tuple=True)
        stats = getattr(self, "_position_stats", None)
        if stats is None or stats.device != logits.device or stats.shape[1] != group_size:
            stats = torch.zeros(2, group_size, dtype=torch.float64, device=logits.device)
            self._position_stats = stats
        for start in range(0, index[0].numel(), chunk):
            rows = (index[0][start:start + chunk], index[1][start:start + chunk])
            ce = F.cross_entropy(
                shift_logits[rows].float(), shift_labels[rows], reduction="none"
            )
            where = position[rows]
            stats[0].index_add_(0, where, ce.to(torch.float64))
            stats[1].index_add_(0, where, torch.ones_like(ce, dtype=torch.float64))


    @torch.no_grad()
    def _nld_rollout_teacher(self, student, teacher_logits, layout, context_cache, input_ids, block_size):
        """Paper-style NLD rollout (sec. 3.3): the frozen AR teacher re-scores the student's own drafts.

        Per block the drafts are sampled from the student at draft_nld_draft_temperature with
        probability draft_nld_sample_prob, else its argmax.  The AR (adapters off, all layers)
        then runs on the drafts at positions anchor+1..anchor+width over the context cache, so
        the target of position j > 1 conditions on drafts 1..j-1, as in verification; position 1
        keeps the context-pass logits (its prefix is the committed context either way).
        Returns (drafts [B, G, width], teacher logits [B, G, width, V]; updated in place).
        """
        config = self.config
        batch, groups, width, vocab = student.shape
        seqlen = input_ids.shape[1]
        prob = float(getattr(config, "draft_nld_sample_prob", 0.9))
        temperature = float(getattr(config, "draft_nld_draft_temperature", 1.0))
        flat = student.detach().reshape(-1, vocab)
        drafts = flat.argmax(-1)
        sampled = (torch.rand(batch, groups, device=flat.device) < prob)[..., None].expand(-1, -1, width)
        rows = sampled.reshape(-1).nonzero(as_tuple=True)[0]
        for start in range(0, rows.numel(), 512):
            index = rows[start:start + 512]
            probs = torch.softmax(flat[index].float() / temperature, -1)
            drafts[index] = torch.multinomial(probs, 1).squeeze(-1)
        drafts = drafts.view(batch, groups, width)
        starts = layout["anchors"] + 1
        offsets = torch.arange(width, device=flat.device)

        def rescore(tokens, sink):
            """Teacher logits of tokens 1..width-1 (predictions of positions 2..width), one sequence
            at a time into sink(b, logits).  lm_head must run with the adapter disabled too: the
            adapter trains its own lm_head (and embed/norm) copies, the teacher is the original AR."""
            with _peft_adapters_disabled(self), _gradient_checkpointing_disabled(self):
                hidden = self.model(
                    input_ids=tokens.flatten(1), position_ids=(starts[..., None] + offsets).flatten(1),
                    prebuilt_attention_mask=rejected_chain_attention_mask(starts, seqlen, width),
                    layer_indices=None, cache_position=torch.arange(groups * width, device=flat.device),
                    past_key_values=context_cache, use_cache=False, update_past_key_values=False,
                    generation_mode="diffusion", kv_reuse_pass="draft", block_size=block_size,
                ).last_hidden_state.view(batch, groups, width, -1)[:, :, :width - 1]
                for b in range(batch):
                    sink(b, self.lm_head(hidden[b]))

        if bool(getattr(config, "draft_nld_rollout_selftest", False)) and not getattr(self, "_nld_rollout_checked", False):
            # With the dataset tokens as "drafts" the rollout must reproduce the context-pass teacher.
            self._nld_rollout_checked = True
            data = input_ids.gather(1, (starts[..., None] + offsets).clamp_max(seqlen - 1).flatten(1)).view_as(drafts)
            check = torch.empty(batch, groups, width - 1, dtype=torch.long, device=flat.device)
            kept = {}

            def collect(b, logits):
                check[b] = logits.argmax(-1)
                if b == 0:
                    kept["first"] = logits.float()                           # [G, width-1, V], sequence 0
            rescore(data, collect)
            first = kept.pop("first")
            ref_logits = teacher_logits[:, :, 1:]
            ref = ref_logits.argmax(-1)
            valid = layout["labels"].view(batch, groups, width + 1)[:, :, 2:] != -100
            same = check == ref
            agree = (same & valid).sum().item() / max(valid.sum().item(), 1)
            by_pos = ((same & valid).sum((0, 1)).float() / valid.sum((0, 1)).clamp_min(1).float()).tolist()
            top2 = ref_logits.float().topk(2, -1).values                     # context-pass margin top1 - top2
            margin = top2[..., 0] - top2[..., 1]
            flips = (~same) & valid
            flip_margin = margin[flips]
            flip_med = flip_margin.median().item() if flip_margin.numel() else float("nan")
            flip_small = (flip_margin < 0.5).float().mean().item() if flip_margin.numel() else float("nan")
            all_small = (margin[valid] < 0.5).float().mean().item()
            diff = (first - ref_logits[0].float()).abs()
            v0 = valid[0]
            diff_max = diff[v0].max().item() if v0.any() else float("nan")
            diff_mean = diff[v0].mean().item() if v0.any() else float("nan")
            scale = ref_logits[0].float()[v0].abs().mean().item() if v0.any() else float("nan")
            del first, diff
            valid1 = layout["labels"].view(batch, groups, width + 1)[:, :, 1:] != -100
            data_is_argmax = ((data == teacher_logits.argmax(-1)) & valid1).sum().item() / max(valid1.sum().item(), 1)
            print(f"NLD_ROLLOUT_SELFTEST argmax_agreement={agree:.4f} data_token_equals_teacher_argmax={data_is_argmax:.4f} "
                  f"sampled_blocks={sampled[..., 0].float().mean().item():.3f}", flush=True)
            print(f"NLD_ROLLOUT_SELFTEST2 agree_by_pos2..{width}={[round(x, 3) for x in by_pos]} "
                  f"flip_margin_median={flip_med:.3f} flip_margin_lt0.5={flip_small:.3f} all_margin_lt0.5={all_small:.3f} "
                  f"logit_absdiff_max={diff_max:.3f} mean={diff_mean:.4f} logit_absmean={scale:.3f}", flush=True)
        def write(b, logits):
            teacher_logits[b, :, 1:] = logits
        rescore(drafts, write)
        return drafts, teacher_logits

    def _dflash_anchor_training_forward(
        self, input_ids, labels, mask_id, block_size, loss_kwargs=None
    ):
        """DFlash-style masking on our shared_ar graph, with unchanged CE.

        This is an opt-in masking objective, not a complete reproduction of
        DFlash: keep our LoRA, retained layers, shifted readout, attention
        boundaries, optimizer and loss normalization.
        """
        config = self.config
        if float(getattr(config, "draft_distill_beta", 0.0)) != 0.0:
            raise ValueError("dflash_anchor currently requires draft_distill_beta=0")
        if int(getattr(config, "draft_window_blocks", 1)) != 1:
            raise ValueError("dflash_anchor requires draft_window_blocks=1")
        batch, seqlen = input_ids.shape
        if seqlen % self.model.bd_size:
            raise ValueError("sequence length must be a multiple of bd_size")
        num_hidden_layers = config.num_hidden_layers
        width = int(getattr(config, "draft_anchor_width", 16))
        num_anchors = int(getattr(config, "draft_num_anchors", 64))
        layout = sample_dflash_anchor_blocks(
            input_ids, labels, mask_id, width, num_anchors
        )
        depth = self._sample_kv_reuse_depth()
        draft_layers = draft_layer_indices(
            num_hidden_layers, depth,
            str(getattr(config, "draft_layer_policy", "uniform")),
        )
        positions = torch.arange(seqlen, device=input_ids.device)
        with torch.no_grad(), _peft_adapters_disabled(self), _gradient_checkpointing_disabled(self):
            context_out = self.model(
                input_ids=input_ids, use_cache=True, update_past_key_values=True,
                layer_indices=None,
                position_ids=positions.unsqueeze(0).expand(batch, -1),
                cache_position=positions, generation_mode="ar",
                kv_reuse_pass="context", block_size=block_size,
            )
            context_cache = context_out.past_key_values
            teacher_logits = None
            if bool(getattr(config, "draft_nld_distill", False)):
                # NLD stage-two distillation: the frozen AR teacher's logits at the
                # positions that predict each block's draft tokens (anchor + r -> r+1).
                rows = (layout["anchors"][..., None]
                        + torch.arange(width, device=input_ids.device)).clamp_max(seqlen - 1)
                hidden = context_out.last_hidden_state.gather(
                    1, rows.flatten(1)[..., None].expand(-1, -1, context_out.last_hidden_state.shape[-1])
                )
                teacher_logits = self.lm_head(hidden).view(batch, -1, width, config.vocab_size)
                del hidden
            del context_out
        # Rebuild every forward: anchor positions change every micro-batch.
        draft_mask = dflash_anchor_attention_mask(
            layout["anchors"], width, seqlen, block_size
        )
        query_len = layout["input_ids"].shape[1]
        draft_kwargs = dict(
            past_key_values=context_cache, use_cache=False, update_past_key_values=False,
            cache_position=torch.arange(query_len, device=input_ids.device),
            generation_mode="diffusion", kv_reuse_pass="draft", block_size=block_size,
        )
        draft_out = self.model(
            input_ids=layout["input_ids"], position_ids=layout["position_ids"],
            prebuilt_attention_mask=draft_mask, layer_indices=draft_layers, **draft_kwargs,
        )
        logits = self.lm_head(draft_out.last_hidden_state)
        if getattr(config, "draft_position_stats", False):
            self._accumulate_position_stats(logits, layout["labels"], width + 1)
        ce_kwargs = dict(loss_kwargs or {})
        num_items = ce_kwargs.get("num_items_in_batch")
        if num_items is None:
            num_items = (layout["labels"][:, 1:] != -100).sum().clamp_min(1)
        elif isinstance(num_items, torch.Tensor):
            num_items = num_items.clamp_min(1)
        else:
            num_items = max(num_items, 1)
        ce_kwargs["num_items_in_batch"] = num_items
        alpha = float(getattr(config, "draft_distill_alpha", 1.0))
        gamma = float(getattr(config, "draft_position_loss_gamma", 0.0) or 0.0)
        if teacher_logits is not None:
            # Rows 0..width-1 of each group predict draft positions 1..width.
            student = logits.view(batch, -1, width + 1, logits.shape[-1])[:, :, :width]
            valid = layout["labels"].view(batch, -1, width + 1)[:, :, 1:] != -100
            drafts = None
            if bool(getattr(config, "draft_nld_rollout", False)):
                drafts, teacher_logits = self._nld_rollout_teacher(
                    student, teacher_logits, layout, context_cache, input_ids, block_size)
                drafts = drafts.flatten(0, 1)
            block_sum, blocks = _nld_distill_loss(
                student.flatten(0, 1), teacher_logits.flatten(0, 1), valid.flatten(0, 1), draft=drafts,
                temperature=float(getattr(config, "draft_nld_temperature", 3.0)),
                top_k=int(getattr(config, "draft_nld_top_k", 200)),
                eta=float(getattr(config, "draft_nld_eta", 0.5)),
                stats=self,
            )
            # Same normalization as the CE path (sum / num_items over the whole step),
            # rescaled from supervised tokens to blocks: the step loss is the mean over blocks.
            local_valid = valid.sum().clamp_min(1)
            loss = block_sum * (local_valid / max(blocks, 1)) / num_items * alpha
            del teacher_logits
        elif alpha > 0 and gamma > 0:
            # Row i predicts label i+1, which sits k = (i+1) mod (width+1) rows after its
            # group's anchor (k = 0 is the next group's anchor, never supervised).
            shift_labels = F.pad(layout["labels"], (0, 1), value=-100)[:, 1:]
            k = (torch.arange(shift_labels.shape[1], device=logits.device) + 1) % (width + 1)
            weight = torch.exp(-(k.clamp_min(1) - 1).float() / gamma)[None].expand(shift_labels.shape)
            valid = shift_labels != -100
            ce = F.cross_entropy(
                logits.float().reshape(-1, logits.shape[-1]), shift_labels.reshape(-1),
                ignore_index=-100, reduction="none",
            ).view(shift_labels.shape)
            weight = weight * valid
            weight = weight * (valid.sum() / weight.sum().clamp_min(1e-12))
            loss = (ce * weight).sum() / num_items * alpha
        else:
            loss = (self.loss_function(
                logits=logits, labels=layout["labels"],
                vocab_size=config.vocab_size, **ce_kwargs,
            ) * alpha) if alpha > 0 else logits.sum() * 0.0
        if depth < num_hidden_layers and bool(
            getattr(config, "draft_depth_grad_dummy", True)
        ):
            # Trainable params in the skipped layers received no gradient this
            # micro-batch; give them a zero-valued grad_fn so distributed
            # gradient accounting (DDP buckets / DeepSpeed reduction) never
            # waits on a gradient that will not come.  Verified cheap; if a
            # ZeRO-3 run misbehaves here, prefer round-robin coverage via
            # gradient_accumulation_steps >= len(draft_depth_set) and set
            # draft_depth_grad_dummy=0.
            dummy = None
            partitioned = 0
            executed = set(draft_layers)
            # draft_gap_parallel_attention: a partner layer's attention ran; only
            # its MLP half (and the norm in front of it) is skipped.
            gap_attention = getattr(self.model, "_draft_gap_parallel_layers", set())
            skipped = [
                (self.model.layers[i].post_attention_layernorm, self.model.layers[i].mlp)
                if i in gap_attention else (self.model.layers[i],)
                for i in range(num_hidden_layers)
                if i not in executed
            ]
            if getattr(self.model, "_draft_gap_parallel_ffn_sum", False):
                skipped += [(self.model.layers[p - 1].post_attention_layernorm, self.model.layers[p - 1].mlp)
                            for p in sorted(self.model._draft_gap_parallel_layers)]
            for modules in skipped:
                for parameter in (p for module in modules for p in module.parameters()):
                    if not parameter.requires_grad:
                        continue
                    if parameter.numel() == 0:
                        # ZeRO-3 has freed this shard (free_param installs an
                        # empty tensor).  Touching it would register a
                        # shape-(0,) gradient for a parameter whose ds_numel is
                        # large, and stage 3's reduce-scatter raises
                        # "Cannot reduce scatter gradients whose size is not
                        # same as the params" on the first backward.  Skip it:
                        # under stage 3 the coverage guarantee has to come from
                        # the round-robin instead (see below).
                        partitioned += 1
                        continue
                    term = parameter.flatten()[:1].sum() * 0.0
                    dummy = term if dummy is None else dummy + term
            if partitioned and not getattr(self, "_kv_reuse_zero3_warned", False):
                self._kv_reuse_zero3_warned = True
                print(
                    f"draft-KV-reuse: {partitioned} skipped-layer parameters are "
                    "ZeRO-3 partitioned, so draft_depth_grad_dummy cannot cover "
                    "them.  Set gradient_accumulation_steps >= len(draft_depth_set) "
                    "so every optimizer step visits every depth, or run ZeRO-2.",
                    flush=True,
                )
            if dummy is not None:
                loss = loss + dummy.to(loss.dtype)

        return CausalLMOutputWithPastAndBlockCache(
            loss=loss,
            logits=logits,
            past_key_values=None,
            hidden_states=draft_out.last_hidden_state,
            attentions=None,
            block_past_key_values=None,
        )


    def _kv_reuse_training_forward(
        self, input_ids, labels, mask_id, block_size, loss_kwargs=None
    ):
        """Draft-KV-reuse objective: train a shallow LoRA drafter that reads
        the frozen base model's causal, adapter-off K/V cache.

        Two passes, using the ar_history inference cache layout:

          pass 1 "context" (no_grad, adapters OFF, full depth, plain causal):
            the clean sequence -> per-layer K/V cache.  For the same tokens,
            weights and positions, this has the verifier's causal semantics;
            kernel/precision differences can still affect numerical equality.
            The LM head is only evaluated here when distillation is enabled.

          pass 2 "draft" (grad, adapters ON, selected original layers):
            the partially masked stream, attending [cache | itself] under
            kv_reuse_draft_attention_mask: earlier blocks from the cache
            (adapter-off, causal), the whole current block from the stream
            (adapter-on, bidirectional) -- the ar_history inference layout.
            Each retained layer reads its ORIGINAL layer index in the cache,
            including when non-adjacent layers are retained by uniform policy.

        ``config.draft_window_blocks`` sets how many trailing blocks are
        recomputed adapter-on instead of read from the cache.

        The trained drafter is therefore only faithful under
        ``cache_strategy='ar_history'`` at inference, with a matching
        ``SELF_SPEC_DRAFT_WINDOW_BLOCKS``; shared_ar puts the current block's
        committed tokens in the cache instead of the draft input, which is a
        different graph.

        Loss = alpha * CE(mask positions, data)
             + beta  * softCE(mask positions, teacher top-k distribution).

        Differences from the 2n MDM objective, all deliberate:
          * clean context is causal + adapter-off (was block-causal,
            adapter-on);
          * complementary masking is not applied (it would need a doubled
            cache batch); compare equal supervised-token budgets when timing;
          * with window_blocks=1, blocks can train in parallel while each sees
            only earlier clean AR context and its own noisy tokens. Masking
            and teacher-forced history still differ from generated rollouts.
        """

        pattern = getattr(self.config, "draft_mask_pattern", "random_token")
        if pattern == "dflash_anchor":
            return self._dflash_anchor_training_forward(
                input_ids, labels, mask_id, block_size, loss_kwargs
            )
        if pattern != "random_token":
            raise ValueError(f"unknown draft_mask_pattern: {pattern}")

        config = self.config
        num_hidden_layers = config.num_hidden_layers
        batch, seqlen = input_ids.shape
        if seqlen % self.model.bd_size:
            raise ValueError(
                f"sequence length {seqlen} is not a multiple of bd_size "
                f"{self.model.bd_size}"
            )

        # -- block noising, identical recipe to the MDM branch ---------------
        noisy_input_ids = input_ids.clone()
        blocks = input_ids.reshape(
            batch * seqlen // self.model.bd_size, self.model.bd_size
        )
        block_rows, block_len = blocks.shape
        t = torch.rand((block_rows,), device=input_ids.device)
        eps = 1e-3
        p_mask = ((1 - eps) * t + eps)[:, None].repeat(1, block_len)
        mask_indices = torch.rand(
            (block_rows, block_len), device=input_ids.device
        ) < p_mask
        x_t = torch.where(mask_indices, mask_id, blocks).reshape(labels.shape)
        noisy_input_ids[labels != -100] = x_t[labels != -100]
        labels = labels.clone()
        labels[noisy_input_ids != mask_id] = -100

        positions = torch.arange(seqlen, device=input_ids.device)
        position_ids = positions.unsqueeze(0).expand(batch, -1)
        depth = self._sample_kv_reuse_depth()
        distill_beta = float(getattr(config, "draft_distill_beta", 0.0))
        distill_alpha = float(getattr(config, "draft_distill_alpha", 1.0))
        distill_topk = int(getattr(config, "draft_distill_topk", 64))
        # Predictor rows: the shifted readout means the row at p-1 carries the
        # prediction for a mask at p.
        predictor_rows = labels[:, 1:] != -100
        teacher_top_values = None
        teacher_top_indices = None

        # -- pass 1: clean causal context, adapters off, full depth ----------
        draft_layers = draft_layer_indices(
            num_hidden_layers,
            depth,
            str(getattr(config, "draft_layer_policy", "uniform")),
        )
        # History always follows the full verifier, independently of the
        # chosen draft depth/policy. Only the noisy stream below skips layers.
        with torch.no_grad(), _peft_adapters_disabled(
            self
        ), _gradient_checkpointing_disabled(self):
            context_out = self.model(
                input_ids=input_ids,
                use_cache=True,
                update_past_key_values=True,
                layer_indices=None,
                position_ids=position_ids,
                cache_position=positions,
                generation_mode="ar",
                kv_reuse_pass="context",
                block_size=block_size,
            )
            context_cache = context_out.past_key_values
            if distill_beta > 0.0 and bool(predictor_rows.any()):
                teacher_rows = context_out.last_hidden_state[:, :-1][predictor_rows]
                teacher_logits = self.lm_head(teacher_rows).float()
                if distill_topk > 0:
                    teacher_top_values, teacher_top_indices = teacher_logits.topk(
                        distill_topk, dim=-1
                    )
                else:
                    teacher_top_values = teacher_logits
            del context_out

        # -- pass 2: masked stream, adapters on, selected draft layers -------
        window_blocks = int(getattr(config, "draft_window_blocks", 1))
        draft_mask = self.model._cached_training_mask(
            ("kv_reuse_draft", seqlen, int(self.model.bd_size), window_blocks,
             str(input_ids.device)),
            lambda: kv_reuse_draft_attention_mask(
                seqlen, self.model.bd_size, input_ids.device,
                window_blocks=window_blocks,
            ),
        )
        draft_out = self.model(
            input_ids=noisy_input_ids,
            past_key_values=context_cache,
            use_cache=False,
            update_past_key_values=False,
            position_ids=position_ids,
            cache_position=positions,
            generation_mode="diffusion",
            kv_reuse_pass="draft",
            prebuilt_attention_mask=draft_mask,
            layer_indices=draft_layers,
            block_size=block_size,
        )
        logits = self.lm_head(draft_out.last_hidden_state)

        # **loss_kwargs carries num_items_in_batch, which transformers' loss
        # uses to scale correctly across gradient-accumulation micro-batches.
        # Dropping it (as an earlier revision did) silently changes the
        # effective loss scale relative to every other objective in this file.
        # Two selectable supervision sources, mixed by weight:
        #   alpha > 0 -- CE against the DATA (the ordinary block-diffusion
        #     objective, just computed on the KV-reuse graph);
        #   beta  > 0 -- soft CE against the VERIFIER's own next-token
        #     distribution, which is what acceptance actually measures.
        # alpha=1,beta=0 is pure data; alpha=0,beta=1 is pure distillation.
        num_items = (loss_kwargs or {}).get("num_items_in_batch")
        # A random corruption can mask no supervised tokens, especially in a
        # prompt-heavy micro-batch. Mean CE over an empty target set is NaN.
        # Sum / max(count, 1) gives a differentiable zero without a GPU sync.
        ce_kwargs = dict(loss_kwargs or {})
        if num_items is None:
            ce_kwargs["num_items_in_batch"] = predictor_rows.sum().clamp_min(1)
        elif isinstance(num_items, torch.Tensor):
            num_items = num_items.clamp_min(1)
            ce_kwargs["num_items_in_batch"] = num_items
        else:
            num_items = max(num_items, 1)
            ce_kwargs["num_items_in_batch"] = num_items
        loss = None
        if distill_alpha > 0.0:
            # Skipped entirely when alpha == 0: loss_function makes a full
            # [B, n, vocab] fp32 copy of the logits, too expensive to compute
            # and then multiply by zero.
            data_loss = self.loss_function(
                logits=logits,
                labels=labels,
                vocab_size=config.vocab_size,
                **ce_kwargs,
            )
            loss = data_loss if distill_alpha == 1.0 else data_loss * distill_alpha
        if teacher_top_values is not None:
            student_rows = logits[:, :-1][predictor_rows].float()
            # Renormalized top-k soft cross-entropy: cheap, and the tail beyond
            # the teacher's top-64 carries next to no probability.
            teacher_probs = torch.nn.functional.softmax(teacher_top_values, dim=-1)
            if teacher_top_indices is not None:
                # gather-then-logsumexp rather than log_softmax-then-gather:
                # log_softmax would materialize a full [K, vocab] fp32 tensor
                # AND keep it alive for backward (it saves its own output),
                # when only topk columns are ever read.  Same value.
                student_sel = student_rows.gather(
                    -1, teacher_top_indices
                ) - student_rows.logsumexp(-1, keepdim=True)
            else:
                student_sel = torch.nn.functional.log_softmax(student_rows, dim=-1)
            per_row = -(teacher_probs * student_sel).sum(dim=-1)
            # Normalize the SAME way the CE term does.  ForCausalLMLoss returns
            # sum / num_items_in_batch, i.e. over the whole accumulation window,
            # and Trainer skips its own /gradient_accumulation_steps when the
            # model accepts loss kwargs.  A per-micro-batch .mean() here would
            # therefore be ~gradient_accumulation_steps times larger than the CE
            # term, silently changing what beta means.
            distill_loss = (
                per_row.sum() / num_items if num_items is not None else per_row.mean()
            )
            term = distill_beta * distill_loss
            loss = term if loss is None else loss + term
        if loss is None:
            # alpha == 0 and this micro-batch masked nothing, so the teacher was
            # never read.  Emit a grad-carrying zero rather than None so the
            # backward still runs and distributed reduction is not left waiting.
            loss = logits.sum() * 0.0

        if depth < num_hidden_layers and bool(
            getattr(config, "draft_depth_grad_dummy", True)
        ):
            # Trainable params in the skipped layers received no gradient this
            # micro-batch; give them a zero-valued grad_fn so distributed
            # gradient accounting (DDP buckets / DeepSpeed reduction) never
            # waits on a gradient that will not come.  Verified cheap; if a
            # ZeRO-3 run misbehaves here, prefer round-robin coverage via
            # gradient_accumulation_steps >= len(draft_depth_set) and set
            # draft_depth_grad_dummy=0.
            dummy = None
            partitioned = 0
            skipped = [
                self.model.layers[i]
                for i in range(num_hidden_layers)
                if i not in set(draft_layers)
            ]
            for layer in skipped:
                for parameter in layer.parameters():
                    if not parameter.requires_grad:
                        continue
                    if parameter.numel() == 0:
                        # ZeRO-3 has freed this shard (free_param installs an
                        # empty tensor).  Touching it would register a
                        # shape-(0,) gradient for a parameter whose ds_numel is
                        # large, and stage 3's reduce-scatter raises
                        # "Cannot reduce scatter gradients whose size is not
                        # same as the params" on the first backward.  Skip it:
                        # under stage 3 the coverage guarantee has to come from
                        # the round-robin instead (see below).
                        partitioned += 1
                        continue
                    term = parameter.flatten()[:1].sum() * 0.0
                    dummy = term if dummy is None else dummy + term
            if partitioned and not getattr(self, "_kv_reuse_zero3_warned", False):
                self._kv_reuse_zero3_warned = True
                print(
                    f"draft-KV-reuse: {partitioned} skipped-layer parameters are "
                    "ZeRO-3 partitioned, so draft_depth_grad_dummy cannot cover "
                    "them.  Set gradient_accumulation_steps >= len(draft_depth_set) "
                    "so every optimizer step visits every depth, or run ZeRO-2.",
                    flush=True,
                )
            if dummy is not None:
                loss = loss + dummy.to(loss.dtype)

        return CausalLMOutputWithPastAndBlockCache(
            loss=loss,
            logits=logits,
            past_key_values=None,
            hidden_states=draft_out.last_hidden_state,
            attentions=None,
            block_past_key_values=None,
        )

    def get_input_embeddings(self):
        return self.model.embed_tokens

    def set_input_embeddings(self, value):
        self.model.embed_tokens = value

    def get_output_embeddings(self):
        return self.lm_head

    def set_output_embeddings(self, new_embeddings):
        self.lm_head = new_embeddings

    def set_decoder(self, decoder):
        self.model = decoder

    def get_decoder(self):
        return self.model

    @can_return_tuple
    def forward(
        self,
        input_ids: Optional[torch.LongTensor] = None,
        attention_mask: Optional[torch.Tensor] = None,
        position_ids: Optional[torch.LongTensor] = None,
        past_key_values: Optional[Cache] = None,
        inputs_embeds: Optional[torch.FloatTensor] = None,
        labels: Optional[torch.LongTensor] = None,
        use_cache: Optional[bool] = None,
        cache_position: Optional[torch.LongTensor] = None,
        logits_to_keep: Union[int, torch.Tensor] = 0,
        update_past_key_values: Optional[bool] = False,
        block_size: Optional[int] = 32,
        use_block_cache: Optional[bool] = False,
        block_past_key_values: Optional[Cache] = None,
        replace_position: Optional[int] = None,
        mask_id: Optional[int] = None,
        generation_mode: Optional[str] = None,
        prebuilt_attention_mask: Optional[torch.Tensor] = None,
        **kwargs,
    ):
        if generation_mode is None:
            generation_mode = getattr(self, "_fast_dllm_generation_mode", "diffusion")
        delta_controller = getattr(self, "_switchable_delta_controller", None)
        if delta_controller is not None and delta_controller.mode != generation_mode:
            raise RuntimeError(
                "generation_mode and switchable-delta mode disagree. Use "
                "model.use_generation_mode(...) to switch weights and attention atomically."
            )
        block_size = block_size or self.model.bd_size
        if self.training:
            if labels is None or input_ids is None:
                raise ValueError("Training Fast-dLLM requires both input_ids and labels.")

            if mask_id is None:
                mask_id = self.config.mask_token_id
            if mask_id is None:
                raise ValueError("mask_id is required for Fast-dLLM training and was not found in config.")

            if getattr(self.config, "draft_kv_reuse_training", False):
                return self._kv_reuse_training_forward(
                    input_ids=input_ids,
                    labels=labels,
                    mask_id=mask_id,
                    block_size=block_size,
                    loss_kwargs=kwargs,
                )

            original_labels = labels.clone()
            original_input_ids = input_ids.clone()
            noisy_input_ids = input_ids.clone()

            clean_input_ids = input_ids.reshape(
                input_ids.shape[0] * input_ids.shape[1] // self.model.bd_size,
                self.model.bd_size,
            )
            batch_size, block_len = clean_input_ids.shape
            t = torch.rand((batch_size,), device=input_ids.device)
            eps = 1e-3
            p_mask = ((1 - eps) * t + eps)[:, None].repeat(1, block_len)

            mask_indices = torch.rand((batch_size, block_len), device=input_ids.device) < p_mask
            x_t = torch.where(mask_indices, mask_id, clean_input_ids).reshape(labels.shape)
            noisy_input_ids[labels != -100] = x_t[labels != -100]
            labels = labels.clone()
            labels[noisy_input_ids != mask_id] = -100
            input_ids = torch.cat([noisy_input_ids, clean_input_ids.reshape(labels.shape)], dim=1)

            if self.config.conplemenrary_mask:
                complementary_noisy_input_ids = original_input_ids.clone()
                complementary_labels = original_labels.clone()
                complementary_clean = original_input_ids.reshape(
                    original_input_ids.shape[0] * original_input_ids.shape[1] // self.model.bd_size,
                    self.model.bd_size,
                )
                complementary_mask_indices = ~mask_indices
                complementary_x_t = torch.where(
                    complementary_mask_indices,
                    mask_id,
                    complementary_clean,
                ).reshape(labels.shape)
                complementary_noisy_input_ids[complementary_labels != -100] = complementary_x_t[
                    complementary_labels != -100
                ]
                complementary_labels[complementary_noisy_input_ids != mask_id] = -100
                complementary_input_ids = torch.cat(
                    [complementary_noisy_input_ids, complementary_clean.reshape(complementary_labels.shape)],
                    dim=1,
                )
                input_ids = torch.cat([input_ids, complementary_input_ids], dim=0)
                labels = torch.cat([labels, complementary_labels], dim=0)

        outputs = self.model(
            input_ids=input_ids,
            labels=labels,
            attention_mask=attention_mask,
            position_ids=position_ids,
            past_key_values=past_key_values,
            inputs_embeds=inputs_embeds,
            use_cache=use_cache,
            cache_position=cache_position,
            update_past_key_values=update_past_key_values,
            block_size=block_size,
            use_block_cache=use_block_cache,
            block_past_key_values=block_past_key_values,
            replace_position=replace_position,
            generation_mode=generation_mode,
            prebuilt_attention_mask=prebuilt_attention_mask,
        )

        hidden_states = outputs.last_hidden_state
        # MDM training reads the noisy half of the doubled stream.
        if self.training:
            hidden_states = hidden_states[:, : hidden_states.shape[1] // 2, :]

        slice_indices = slice(-logits_to_keep, None) if isinstance(logits_to_keep, int) else logits_to_keep
        logits = self.lm_head(hidden_states[:, slice_indices, :])

        loss = None
        if labels is not None:
            loss = self.loss_function(
                logits=logits,
                labels=labels,
                vocab_size=self.config.vocab_size,
                **kwargs,
            )

        return CausalLMOutputWithPastAndBlockCache(
            loss=loss,
            logits=logits,
            past_key_values=outputs.past_key_values,
            hidden_states=hidden_states,
            attentions=outputs.attentions,
            block_past_key_values=outputs.block_past_key_values,
        )

    @torch.no_grad()
    def generate_ar(
        self,
        input_ids,
        max_new_tokens=None,
        max_length=None,
        stop_token=None,
        temperature=0.0,
        top_p=0.95,
        return_dict_in_generate=False,
        output_scores=False,
        output_hidden_states=False,
        **kwargs,
    ):
        """Generate with strict causal attention using the AR weight mode.

        Weight switching is intentionally owned by the switchable-delta
        controller.  Call this method while that controller is in ``ar`` mode.
        """
        del kwargs
        if max_new_tokens is None and max_length is None:
            raise ValueError("Either max_new_tokens or max_length must be specified")
        if max_new_tokens is None:
            max_new_tokens = max_length - input_ids.shape[1]
        if max_new_tokens < 0:
            raise ValueError("max_new_tokens must be non-negative")

        if stop_token is None:
            stop_token = self.config.eos_token_id
            if isinstance(stop_token, list):
                stop_token = stop_token[0]

        scores_list = [] if output_scores else None
        decoder_hidden_states = [] if output_hidden_states else None
        sequences = input_ids
        if max_new_tokens == 0:
            if return_dict_in_generate:
                return GenerateDecoderOnlyOutput(sequences=sequences)
            return sequences

        output = self.forward(
            input_ids=sequences,
            use_cache=True,
            update_past_key_values=True,
            generation_mode="ar",
            block_size=1,
        )
        past_key_values = output.past_key_values
        finished = torch.zeros(sequences.shape[0], dtype=torch.bool, device=sequences.device)

        for step in range(max_new_tokens):
            next_logits = output.logits[:, -1:, :]
            next_token, _ = self.sample_with_top_p(
                next_logits,
                top_p=top_p,
                temperature=temperature,
            )
            if stop_token is not None:
                next_token = torch.where(
                    finished[:, None],
                    torch.full_like(next_token, stop_token),
                    next_token,
                )
            sequences = torch.cat([sequences, next_token], dim=1)

            if output_scores:
                scores_list.append(next_logits)
            if output_hidden_states:
                decoder_hidden_states.append(output.hidden_states)

            if stop_token is not None:
                finished = finished | (next_token.squeeze(-1) == stop_token)
                if finished.all():
                    break
            if step + 1 == max_new_tokens:
                break

            output = self.forward(
                input_ids=next_token,
                past_key_values=past_key_values,
                use_cache=True,
                update_past_key_values=True,
                generation_mode="ar",
                block_size=1,
            )
            past_key_values = output.past_key_values

        if return_dict_in_generate:
            return GenerateDecoderOnlyOutput(
                sequences=sequences,
                scores=tuple(scores_list) if scores_list else None,
                hidden_states=tuple(decoder_hidden_states) if decoder_hidden_states else None,
            )
        return sequences

    @torch.no_grad()
    def generate(
        self,
        input_ids,
        max_new_tokens=None,
        max_length=None,
        tokenizer=None,
        mask_id=None,
        threshold=1,
        small_block_size=8,
        block_size=None,
        stop_token=None,
        stopping_criteria=None,
        top_p=0.95,
        temperature=0,
        use_block_cache=False,
        return_dict_in_generate=False,
        output_scores=False,
        output_hidden_states=False,
        generation_mode=None,
        **kwargs,
    ):
        del stopping_criteria
        if generation_mode is None:
            generation_mode = getattr(self, "_fast_dllm_generation_mode", "diffusion")
        delta_controller = getattr(self, "_switchable_delta_controller", None)
        if delta_controller is not None and delta_controller.mode != generation_mode:
            raise RuntimeError(
                "generation_mode and switchable-delta mode disagree. Use "
                "model.use_generation_mode(...) to switch weights and attention atomically."
            )
        if generation_mode == "ar":
            return self.generate_ar(
                input_ids=input_ids,
                max_new_tokens=max_new_tokens,
                max_length=max_length,
                stop_token=stop_token,
                temperature=temperature,
                top_p=top_p,
                return_dict_in_generate=return_dict_in_generate,
                output_scores=output_scores,
                output_hidden_states=output_hidden_states,
                **kwargs,
            )
        if generation_mode != "diffusion":
            raise ValueError(
                f"generation_mode must be 'ar' or 'diffusion', got {generation_mode!r}."
            )
        del kwargs
        if mask_id is None:
            mask_id = self.config.mask_token_id
        block_size = block_size or self.model.bd_size
        if stop_token is None:
            eos_token_id = self.config.eos_token_id
            if isinstance(eos_token_id, list):
                stop_token = eos_token_id[0]
            else:
                stop_token = eos_token_id
        if max_new_tokens is None and max_length is None:
            raise ValueError("Either max_new_tokens or max_length must be specified")
        if max_new_tokens is None:
            max_new_tokens = max_length - input_ids.shape[1]

        scores_list = [] if output_scores else None
        decoder_hidden_states = [] if output_hidden_states else None
        num_blocks = max_new_tokens // block_size
        original_input_length = input_ids.shape[1]

        if input_ids.shape[1] > block_size:
            output = self.forward(
                input_ids=input_ids[:, : (input_ids.shape[1] // block_size * block_size)],
                use_cache=True,
                update_past_key_values=True,
                block_size=block_size,
                mask_id=mask_id,
            )
            logits, past_key_values = output.logits, output.past_key_values
            if output_scores:
                scores_list.append(logits)
            if output_hidden_states:
                decoder_hidden_states.append(output.hidden_states)
            if input_ids.shape[1] % block_size == 0:
                next_token = logits[:, -1:, :].argmax(dim=-1)
                input_ids = torch.cat([input_ids, next_token], dim=1)
        else:
            past_key_values = None

        num_small_blocks = block_size // small_block_size

        for _ in range(num_blocks):
            if stop_token in input_ids[:, original_input_length:]:
                break
            prompt_length = input_ids.shape[1]
            x_init = mask_id * torch.ones(
                (input_ids.shape[0], block_size - prompt_length % block_size),
                device=self.device,
                dtype=torch.long,
            )
            x_init = torch.cat([input_ids, x_init], dim=1)
            x_t = x_init.clone()
            block_past_key_values = None

            while True:
                if stop_token in x_t[:, prompt_length:]:
                    stop_token_idx = (x_t[:, prompt_length:] == stop_token).nonzero()[0][1]
                    if (x_t[:, prompt_length : prompt_length + stop_token_idx] == mask_id).sum() == 0:
                        break

                mask_idx = x_t[:, -block_size:] == mask_id
                if mask_idx.sum() == 0:
                    output = self.forward(
                        input_ids=x_t[:, -block_size:],
                        use_cache=True,
                        past_key_values=past_key_values,
                        update_past_key_values=True,
                        block_size=block_size,
                        mask_id=mask_id,
                    )
                    logits, past_key_values = output.logits, output.past_key_values
                    if output_scores:
                        scores_list.append(logits)
                    if output_hidden_states:
                        decoder_hidden_states.append(output.hidden_states)
                    next_token = logits[:, -1:, :].argmax(dim=-1)
                    x_t = torch.cat([x_t, next_token], dim=1)
                    break

                for small_block_idx in range(num_small_blocks):
                    small_block_start_idx = small_block_idx * small_block_size
                    small_block_end_idx = small_block_start_idx + small_block_size
                    start = -block_size + small_block_start_idx
                    end = None if block_size == small_block_end_idx else -block_size + small_block_end_idx

                    while True:
                        mask_idx = x_t[:, -block_size:] == mask_id
                        if mask_idx[:, start:end].sum() == 0:
                            break
                        if stop_token in x_t[:, prompt_length:]:
                            stop_token_idx = (x_t[:, prompt_length:] == stop_token).nonzero()[0][1]
                            if (x_t[:, prompt_length : prompt_length + stop_token_idx] == mask_id).sum() == 0:
                                break

                        if use_block_cache:
                            if block_past_key_values is None or (x_t[:, -block_size + small_block_start_idx] == mask_id).any():
                                output = self.forward(
                                    input_ids=x_t[:, -block_size:],
                                    use_cache=True,
                                    past_key_values=past_key_values,
                                    update_past_key_values=False,
                                    use_block_cache=True,
                                    mask_id=mask_id,
                                )
                                logits, block_past_key_values = output.logits, output.block_past_key_values
                                logits = torch.cat([logits[:, :1, :], logits[:, :-1, :]], dim=1)
                                logits = logits[:, start:end]
                            else:
                                output = self.forward(
                                    input_ids=x_t[:, start:end],
                                    use_cache=True,
                                    past_key_values=past_key_values,
                                    update_past_key_values=False,
                                    use_block_cache=True,
                                    block_past_key_values=block_past_key_values,
                                    replace_position=small_block_start_idx,
                                    mask_id=mask_id,
                                )
                                logits = torch.cat([output.logits[:, :1, :], output.logits[:, :-1, :]], dim=1)
                        else:
                            output = self.forward(
                                input_ids=x_t[:, -block_size:],
                                use_cache=True,
                                past_key_values=past_key_values,
                                update_past_key_values=False,
                                mask_id=mask_id,
                            )
                            logits = torch.cat([output.logits[:, :1, :], output.logits[:, :-1, :]], dim=1)
                            logits = logits[:, start:end]

                        if output_scores:
                            scores_list.append(logits)
                        if output_hidden_states:
                            decoder_hidden_states.append(output.hidden_states)

                        x_1, p_1t = self.sample_with_top_p(logits, top_p=top_p, temperature=temperature)
                        x1_p = torch.squeeze(
                            torch.gather(p_1t, dim=-1, index=torch.unsqueeze(x_1, -1)),
                            -1,
                        )
                        x1_p = torch.where(mask_idx[:, start:end], x1_p, -torch.inf)
                        unmask_idx = x1_p > threshold
                        max_prob_idx = x1_p.argmax(dim=-1)
                        unmask_idx[torch.arange(x_1.shape[0]), max_prob_idx] = True
                        unmask_idx = unmask_idx & mask_idx[:, start:end]
                        x_t[:, start:end][unmask_idx] = x_1[unmask_idx]

            input_ids = x_t

        if stop_token in input_ids[:, original_input_length:]:
            stop_token_idx = (input_ids[:, original_input_length:] == stop_token).nonzero()[0][1]
            input_ids = input_ids[:, : stop_token_idx + original_input_length + 1]

        if return_dict_in_generate:
            return GenerateDecoderOnlyOutput(
                sequences=input_ids,
                scores=tuple(scores_list) if output_scores and scores_list else None,
                hidden_states=tuple(decoder_hidden_states) if output_hidden_states and decoder_hidden_states else None,
            )
        return input_ids

    def sample_with_top_p(self, logits, top_p=0.95, temperature=1.0):
        if temperature > 0:
            scaled_logits = logits / temperature
        else:
            probs = F.softmax(logits, dim=-1)
            return probs.argmax(dim=-1), probs

        probs = F.softmax(scaled_logits, dim=-1)
        sorted_probs, sorted_indices = torch.sort(probs, descending=True)
        cumulative_probs = torch.cumsum(sorted_probs, dim=-1)
        sorted_indices_to_remove = cumulative_probs > top_p
        sorted_indices_to_remove[..., 1:] = sorted_indices_to_remove[..., :-1].clone()
        sorted_indices_to_remove[..., 0] = 0
        indices_to_remove = torch.zeros_like(probs, dtype=torch.bool).scatter_(
            dim=-1,
            index=sorted_indices,
            src=sorted_indices_to_remove,
        )
        probs[indices_to_remove] = 0
        probs_sum = torch.sum(probs, dim=-1, keepdim=True)
        normalized_probs = probs / probs_sum
        flat_probs = normalized_probs.reshape(-1, normalized_probs.shape[-1])
        x_1 = torch.multinomial(flat_probs, num_samples=1).reshape(normalized_probs.shape[:-1])
        return x_1, normalized_probs

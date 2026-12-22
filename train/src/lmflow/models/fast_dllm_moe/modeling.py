"""Fast-dLLM-v2-aligned Qwen MoE model definition."""

from __future__ import annotations

from dataclasses import dataclass
from functools import partial
import math
import os
from typing import Callable, List, Optional, Sequence, Union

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
from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS, PreTrainedModel
from transformers.processing_utils import Unpack
from transformers.utils import can_return_tuple, logging

from .configuration import Fast_dLLM_MoE_QwenConfig


logger = logging.get_logger(__name__)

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

    block_diagonal = (block_q == block_kv) & (x0_flag_q == x0_flag_kv)
    offset_block_causal = (block_q > block_kv) & x0_flag_kv & (~x0_flag_q)
    block_causal = (block_q >= block_kv) & x0_flag_kv & x0_flag_q
    return block_diagonal | offset_block_causal | block_causal


def eval_block_diff_mask(q_idx, kv_idx, block_size=None):
    block_q = q_idx // block_size
    block_kv = kv_idx // block_size
    return block_q >= block_kv


class Fast_dLLM_MoE_QwenRMSNorm(nn.Module):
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


class BasicMLP(nn.Module):
    def __init__(self, config: Fast_dLLM_MoE_QwenConfig, is_shared_expert: bool = False):
        super().__init__()
        self.hidden_size = config.hidden_size
        self.intermediate_size = (
            config.intermediate_size
            if is_shared_expert
            else config.intermediate_size // config.experts_per_domain
        )
        self.gate_proj = nn.Linear(self.hidden_size, self.intermediate_size, bias=False)
        self.up_proj = nn.Linear(self.hidden_size, self.intermediate_size, bias=False)
        self.down_proj = nn.Linear(self.intermediate_size, self.hidden_size, bias=False)
        self.act_fn = ACT2FN[config.hidden_act]

    def forward(self, x):
        return self.down_proj(self.act_fn(self.gate_proj(x)) * self.up_proj(x))


class Fast_dLLM_MoERouter(nn.Module):
    def __init__(self, config: Fast_dLLM_MoE_QwenConfig):
        super().__init__()
        self.config = config
        self.hidden_size = config.hidden_size
        self.num_domain_groups = config.num_domain_groups
        self.experts_per_domain = config.experts_per_domain
        self.total_num_experts = config.total_num_experts
        self.num_experts_per_tok = config.num_experts_per_tok
        self.aux_loss_alpha = config.aux_loss_alpha
        self.moe_router_pre_softmax = config.moe_router_pre_softmax

        self.router_weights = nn.Parameter(torch.zeros(self.total_num_experts, self.hidden_size))
        if config.router_bias:
            self.router_bias = nn.Parameter(torch.zeros(self.total_num_experts))
        else:
            self.register_parameter("router_bias", None)
        self.reset_parameters()

    def reset_parameters(self):
        base_weights = torch.empty(self.num_domain_groups, self.hidden_size)
        nn.init.kaiming_uniform_(base_weights, a=math.sqrt(5))
        self.router_weights.data.copy_(
            base_weights.repeat_interleave(self.experts_per_domain, dim=0)
        )

        if self.router_bias is not None:
            base_bias = torch.empty(self.num_domain_groups)
            bound = 1 / math.sqrt(self.hidden_size)
            nn.init.uniform_(base_bias, -bound, bound)
            self.router_bias.data.copy_(base_bias.repeat_interleave(self.experts_per_domain))

    def forward(self, hidden_states):
        batch_size, seq_len, hidden_size = hidden_states.shape
        flat_hidden = hidden_states.reshape(-1, hidden_size)
        router_logits = F.linear(flat_hidden, self.router_weights, self.router_bias)
        router_logits = router_logits.view(batch_size, seq_len, self.total_num_experts)
        grouped_logits = router_logits.view(
            batch_size,
            seq_len,
            self.num_domain_groups,
            self.experts_per_domain,
        )

        if self.config.routing_type == "diversity_augmented":
            top_domain_scores, top_domain_indices = torch.max(grouped_logits, dim=-1)
            domain_offsets = torch.arange(
                0,
                self.total_num_experts,
                self.experts_per_domain,
                device=hidden_states.device,
            ).view(1, 1, self.num_domain_groups)
            top_domain_indices = top_domain_indices + domain_offsets

            _, sorted_domains = torch.sort(top_domain_scores, dim=-1, descending=True)
            top_k_domains = sorted_domains[:, :, : self.num_experts_per_tok]
            expert_indices = torch.gather(top_domain_indices, dim=-1, index=top_k_domains)
            router_probs = F.softmax(router_logits, dim=-1, dtype=torch.float32).type_as(router_logits)
            expert_weights = torch.gather(router_probs, dim=-1, index=expert_indices)
        else:
            if self.moe_router_pre_softmax:
                router_probs = F.softmax(router_logits, dim=-1, dtype=torch.float32).type_as(router_logits)
                expert_weights, expert_indices = torch.topk(
                    router_probs,
                    k=self.num_experts_per_tok,
                    dim=-1,
                )
            else:
                _, expert_indices = torch.topk(
                    router_logits,
                    k=self.num_experts_per_tok,
                    dim=-1,
                )
                selected_logits = torch.gather(router_logits, dim=-1, index=expert_indices)
                expert_weights = F.softmax(
                    selected_logits,
                    dim=-1,
                    dtype=torch.float32,
                ).type_as(router_logits)
                router_probs = F.softmax(router_logits, dim=-1, dtype=torch.float32).type_as(router_logits)

        if self.config.norm_router_scores:
            expert_weights = expert_weights / (
                torch.sum(expert_weights, dim=-1, keepdim=True) + 1e-9
            )

        aux_loss = None
        if self.training and self.aux_loss_alpha > 0:
            num_tokens = batch_size * seq_len
            expert_mask = F.one_hot(
                expert_indices,
                num_classes=self.total_num_experts,
            ).float()
            tokens_per_expert = expert_mask.sum(dim=2).sum(dim=[0, 1])
            token_fraction = tokens_per_expert / (num_tokens * self.num_experts_per_tok)
            router_prob_fraction = router_probs.mean(dim=[0, 1])
            aux_loss = (
                torch.sum(token_fraction * router_prob_fraction)
                * self.total_num_experts
                * self.aux_loss_alpha
            )

        return expert_indices, expert_weights, aux_loss


class AddAuxiliaryLoss(torch.autograd.Function):
    @staticmethod
    def forward(ctx, output, loss):
        ctx.save_for_backward(loss)
        return output

    @staticmethod
    def backward(ctx, grad_output):
        (loss,) = ctx.saved_tensors
        return grad_output, torch.ones_like(loss)


class Fast_dLLM_MoEMLP(nn.Module):
    def __init__(self, config: Fast_dLLM_MoE_QwenConfig):
        super().__init__()
        self.hidden_size = config.hidden_size
        self.total_num_experts = config.total_num_experts
        self.num_experts_per_tok = config.num_experts_per_tok
        self.use_shared_expert = config.use_shared_expert
        self.act_fn = ACT2FN[config.hidden_act]
        self.grouped_expert_chunk_size = max(
            1,
            int(os.environ.get("FAST_DLLM_MOE_GROUPED_EXPERT_CHUNK_SIZE", "8")),
        )
        self.disable_batched_experts = (
            os.environ.get("FAST_DLLM_MOE_DISABLE_BATCHED_EXPERTS", "0") == "1"
        )
        self.experts = nn.ModuleList([BasicMLP(config) for _ in range(self.total_num_experts)])
        self.shared_expert = BasicMLP(config, is_shared_expert=True) if self.use_shared_expert else None
        self.router = Fast_dLLM_MoERouter(config)

    def _touch_expert_params(self, expert: BasicMLP, dtype: torch.dtype) -> torch.Tensor:
        # Touch one scalar from each parameter tensor so distributed full-parameter
        # training still registers these expert parameters in the autograd graph
        # even when no token is routed to the expert on a given rank.
        return (
            expert.gate_proj.weight.view(-1)[0].to(dtype) * 0
            + expert.up_proj.weight.view(-1)[0].to(dtype) * 0
            + expert.down_proj.weight.view(-1)[0].to(dtype) * 0
        )

    def _dispatch_grouped_loop(
        self,
        flat_hidden: torch.Tensor,
        expert_indices: torch.Tensor,
        expert_weights: torch.Tensor,
        ensure_parameter_usage: bool,
    ) -> tuple[torch.Tensor, Optional[torch.Tensor]]:
        num_tokens, hidden_size = flat_hidden.shape
        flat_output = flat_hidden.new_zeros((num_tokens, hidden_size))

        token_indices = (
            torch.arange(num_tokens, device=flat_hidden.device)
            .unsqueeze(1)
            .expand(-1, self.num_experts_per_tok)
            .reshape(-1)
        )
        flat_expert_indices = expert_indices.reshape(-1)
        flat_expert_weights = expert_weights.reshape(-1)

        order = torch.argsort(flat_expert_indices)
        sorted_expert_indices = flat_expert_indices.index_select(0, order)
        sorted_token_indices = token_indices.index_select(0, order)
        sorted_hidden = flat_hidden.index_select(0, sorted_token_indices)
        sorted_weights = flat_expert_weights.index_select(0, order).unsqueeze(-1)

        counts = torch.bincount(sorted_expert_indices, minlength=self.total_num_experts)
        cumulative_counts = counts.cumsum(0)

        start = 0
        zero_touch = flat_hidden.new_zeros(()) if ensure_parameter_usage else None

        for expert_idx, expert in enumerate(self.experts):
            end = int(cumulative_counts[expert_idx].item())
            if end > start:
                hidden_chunk = sorted_hidden[start:end]
                output_chunk = expert(hidden_chunk).to(flat_output.dtype)
                weighted_output = (
                    output_chunk * sorted_weights[start:end].to(output_chunk.dtype)
                ).to(flat_output.dtype)
                flat_output.index_add_(0, sorted_token_indices[start:end], weighted_output)
                start = end
            elif ensure_parameter_usage:
                zero_touch = zero_touch + self._touch_expert_params(expert, flat_output.dtype)

        return flat_output, zero_touch

    def _batched_apply_experts(
        self,
        packed_hidden: torch.Tensor,
        expert_modules: Sequence[BasicMLP],
    ) -> torch.Tensor:
        gate_proj_weight = torch.stack([expert.gate_proj.weight for expert in expert_modules], dim=0)
        up_proj_weight = torch.stack([expert.up_proj.weight for expert in expert_modules], dim=0)
        down_proj_weight = torch.stack([expert.down_proj.weight for expert in expert_modules], dim=0)

        gate_output = torch.bmm(packed_hidden, gate_proj_weight.transpose(1, 2))
        up_output = torch.bmm(packed_hidden, up_proj_weight.transpose(1, 2))
        intermediate = self.act_fn(gate_output) * up_output
        return torch.bmm(intermediate, down_proj_weight.transpose(1, 2))

    def _dispatch_grouped_batched(
        self,
        flat_hidden: torch.Tensor,
        expert_indices: torch.Tensor,
        expert_weights: torch.Tensor,
        ensure_parameter_usage: bool,
    ) -> tuple[torch.Tensor, Optional[torch.Tensor]]:
        num_tokens, hidden_size = flat_hidden.shape
        flat_output = flat_hidden.new_zeros((num_tokens, hidden_size))

        token_indices = (
            torch.arange(num_tokens, device=flat_hidden.device)
            .unsqueeze(1)
            .expand(-1, self.num_experts_per_tok)
            .reshape(-1)
        )
        flat_expert_indices = expert_indices.reshape(-1)
        flat_expert_weights = expert_weights.reshape(-1)

        order = torch.argsort(flat_expert_indices)
        sorted_expert_indices = flat_expert_indices.index_select(0, order)
        sorted_token_indices = token_indices.index_select(0, order)
        sorted_hidden = flat_hidden.index_select(0, sorted_token_indices)
        sorted_weights = flat_expert_weights.index_select(0, order)

        counts = torch.bincount(sorted_expert_indices, minlength=self.total_num_experts)
        cumulative_counts = counts.cumsum(0)
        expert_offsets = torch.cat([counts.new_zeros(1), cumulative_counts], dim=0)
        active_experts = torch.nonzero(counts > 0, as_tuple=False).flatten()

        zero_touch = flat_hidden.new_zeros(()) if ensure_parameter_usage else None
        if ensure_parameter_usage and active_experts.numel() < self.total_num_experts:
            inactive_experts = torch.nonzero(counts == 0, as_tuple=False).flatten().tolist()
            for expert_idx in inactive_experts:
                zero_touch = zero_touch + self._touch_expert_params(
                    self.experts[expert_idx], flat_output.dtype
                )

        if active_experts.numel() == 0:
            return flat_output, zero_touch

        chunk_size = min(self.grouped_expert_chunk_size, active_experts.numel())
        active_expert_list = active_experts.tolist()
        for chunk_start in range(0, len(active_expert_list), chunk_size):
            chunk_expert_ids = active_expert_list[chunk_start : chunk_start + chunk_size]
            chunk_counts = counts[chunk_expert_ids]
            max_tokens_per_expert = int(chunk_counts.max().item())
            if max_tokens_per_expert == 0:
                continue

            current_chunk_size = len(chunk_expert_ids)
            packed_hidden = flat_hidden.new_zeros((current_chunk_size, max_tokens_per_expert, hidden_size))
            packed_weights = flat_hidden.new_zeros((current_chunk_size, max_tokens_per_expert, 1))
            packed_token_indices = torch.zeros(
                (current_chunk_size, max_tokens_per_expert),
                dtype=torch.long,
                device=flat_hidden.device,
            )

            for row, expert_idx in enumerate(chunk_expert_ids):
                start = int(expert_offsets[expert_idx].item())
                end = int(expert_offsets[expert_idx + 1].item())
                count = end - start
                if count == 0:
                    continue
                packed_hidden[row, :count] = sorted_hidden[start:end]
                packed_weights[row, :count, 0] = sorted_weights[start:end].to(packed_hidden.dtype)
                packed_token_indices[row, :count] = sorted_token_indices[start:end]

            expert_modules = [self.experts[expert_idx] for expert_idx in chunk_expert_ids]
            chunk_output = self._batched_apply_experts(packed_hidden, expert_modules).to(flat_output.dtype)
            chunk_output = chunk_output * packed_weights

            for row, expert_idx in enumerate(chunk_expert_ids):
                count = int(counts[expert_idx].item())
                if count == 0:
                    continue
                flat_output.index_add_(
                    0,
                    packed_token_indices[row, :count],
                    chunk_output[row, :count],
                )

        return flat_output, zero_touch

    def _dispatch_grouped(
        self,
        flat_hidden: torch.Tensor,
        expert_indices: torch.Tensor,
        expert_weights: torch.Tensor,
        ensure_parameter_usage: bool,
    ) -> tuple[torch.Tensor, Optional[torch.Tensor]]:
        if self.disable_batched_experts or self.grouped_expert_chunk_size <= 1:
            return self._dispatch_grouped_loop(
                flat_hidden,
                expert_indices,
                expert_weights,
                ensure_parameter_usage,
            )
        return self._dispatch_grouped_batched(
            flat_hidden,
            expert_indices,
            expert_weights,
            ensure_parameter_usage,
        )

    def forward(self, hidden_states):
        batch_size, seq_len, hidden_size = hidden_states.shape
        expert_indices, expert_weights, aux_loss = self.router(hidden_states)
        flat_hidden = hidden_states.reshape(-1, hidden_size)
        flat_output, zero_touch = self._dispatch_grouped(
            flat_hidden,
            expert_indices,
            expert_weights,
            ensure_parameter_usage=self.training,
        )
        output = flat_output.view(batch_size, seq_len, hidden_size)

        if self.shared_expert is not None:
            output = output + self.shared_expert(hidden_states)
        if zero_touch is not None:
            output = output + zero_touch

        if aux_loss is not None:
            output = AddAuxiliaryLoss.apply(output, aux_loss)
        return output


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


class Fast_dLLM_MoE_QwenAttention(nn.Module):
    def __init__(self, config: Fast_dLLM_MoE_QwenConfig, layer_idx: int):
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
            Fast_dLLM_MoE_QwenRMSNorm(self.head_dim, eps=config.qk_norm_eps)
            if config.qk_norm
            else None
        )
        self.k_norm = (
            Fast_dLLM_MoE_QwenRMSNorm(self.head_dim, eps=config.qk_norm_eps)
            if config.qk_norm
            else None
        )
        self.sliding_window = (
            config.sliding_window
            if config.layer_types[layer_idx] == "sliding_attention"
            else None
        )

    def _apply_training_attention(self, query_states, key_states, value_states, attention_mask):
        if _HAS_FLEX_ATTENTION and fused_flex_attention is not None:
            attn_output = fused_flex_attention(query_states, key_states, value_states, mask=attention_mask)
            return attn_output.transpose(1, 2).contiguous()

        expanded_key_states = repeat_kv(key_states, self.num_key_value_groups)
        expanded_value_states = repeat_kv(value_states, self.num_key_value_groups)
        if attention_mask is not None and attention_mask.dim() == 4:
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
        **kwargs: Unpack[FlashAttentionKwargs],
    ):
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
        if self.training:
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

        if past_key_value is not None:
            if update_past_key_values:
                cache_kwargs = {"sin": sin, "cos": cos, "cache_position": cache_position}
                key_states, value_states = past_key_value.update(
                    key_states,
                    value_states,
                    self.layer_idx,
                    cache_kwargs,
                )
            elif len(past_key_value) > self.layer_idx:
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
            attention_interface = ALL_ATTENTION_FUNCTIONS["sdpa"]
            attn_output, _ = attention_interface(
                self,
                query_states,
                key_states,
                value_states,
                attention_mask,
                is_causal=False,
                dropout=0.0 if not self.training else self.attention_dropout,
                scaling=self.scaling,
                sliding_window=self.sliding_window,
                **kwargs,
            )

        attn_output = attn_output.reshape(*input_shape, -1).contiguous()
        attn_output = self.o_proj(attn_output)
        return attn_output


class Fast_dLLM_MoE_QwenDecoderLayer(GradientCheckpointingLayer):
    def __init__(self, config: Fast_dLLM_MoE_QwenConfig, layer_idx: int):
        super().__init__()
        self.hidden_size = config.hidden_size
        self.self_attn = Fast_dLLM_MoE_QwenAttention(config=config, layer_idx=layer_idx)
        self.mlp = Fast_dLLM_MoEMLP(config)
        self.input_layernorm = Fast_dLLM_MoE_QwenRMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.post_attention_layernorm = Fast_dLLM_MoE_QwenRMSNorm(config.hidden_size, eps=config.rms_norm_eps)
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
        hidden_states = residual + hidden_states

        residual = hidden_states
        hidden_states = self.post_attention_layernorm(hidden_states)
        hidden_states = self.mlp(hidden_states)
        hidden_states = residual + hidden_states
        return hidden_states


class Fast_dLLM_MoE_QwenPreTrainedModel(PreTrainedModel):
    config_class = Fast_dLLM_MoE_QwenConfig
    base_model_prefix = "model"
    supports_gradient_checkpointing = True
    _no_split_modules = ["Fast_dLLM_MoE_QwenDecoderLayer"]
    _skip_keys_device_placement = ["past_key_values"]
    _supports_flash_attn_2 = True
    _supports_sdpa = True
    _supports_flex_attn = _HAS_FLEX_ATTENTION
    _supports_cache_class = True
    _supports_quantized_cache = True
    _supports_static_cache = True
    _supports_attention_backend = True
    _can_record_outputs = {
        "hidden_states": Fast_dLLM_MoE_QwenDecoderLayer,
        "attentions": Fast_dLLM_MoE_QwenAttention,
    }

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
        elif isinstance(module, Fast_dLLM_MoE_QwenRMSNorm):
            module.weight.data.fill_(1.0)


class Fast_dLLM_MoE_QwenRotaryEmbedding(nn.Module):
    def __init__(self, config: Fast_dLLM_MoE_QwenConfig, device=None):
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


class Fast_dLLM_MoE_QwenModel(Fast_dLLM_MoE_QwenPreTrainedModel):
    def __init__(self, config: Fast_dLLM_MoE_QwenConfig):
        super().__init__(config)
        self.padding_idx = config.pad_token_id
        self.vocab_size = config.vocab_size
        self.bd_size = config.bd_size
        self.embed_tokens = nn.Embedding(config.vocab_size, config.hidden_size, self.padding_idx)
        self.layers = nn.ModuleList(
            [Fast_dLLM_MoE_QwenDecoderLayer(config, layer_idx) for layer_idx in range(config.num_hidden_layers)]
        )
        self.norm = Fast_dLLM_MoE_QwenRMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.rotary_emb = Fast_dLLM_MoE_QwenRotaryEmbedding(config=config)
        self.gradient_checkpointing = True
        self.post_init()

    def get_input_embeddings(self):
        return self.embed_tokens

    def set_input_embeddings(self, value):
        self.embed_tokens = value

    def eval_mask(self, seqlen, block_size, cache_seq_len):
        q_indices = torch.arange(seqlen) + cache_seq_len
        k_indices = torch.arange(seqlen + cache_seq_len)
        return eval_block_diff_mask(
            q_idx=q_indices[:, None],
            kv_idx=k_indices[None, :],
            block_size=block_size,
        )

    def gen_mask(self, seqlen, block_size, batch_size, num_heads, device):
        if _HAS_FLEX_ATTENTION and create_block_mask is not None:
            return create_block_mask(
                partial(block_diff_mask, block_size=block_size, n=seqlen),
                B=batch_size,
                H=num_heads,
                Q_LEN=seqlen * 2,
                KV_LEN=seqlen * 2,
            ).to(device=device)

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
        **kwargs,
    ):
        block_size = block_size or self.bd_size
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
            if self.training:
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
            attention_mask = self.gen_mask(
                labels.shape[1],
                self.bd_size,
                labels.shape[0],
                self.config.num_attention_heads,
                inputs_embeds.device,
            )
        else:
            if use_block_cache and block_past_key_values is not None and block_past_key_values.get_seq_length() != 0:
                attention_mask = None
            else:
                attention_mask = self.eval_mask(
                    input_ids.shape[1],
                    block_size,
                    past_key_values.get_seq_length() if past_key_values is not None else 0,
                ).to(device=inputs_embeds.device)

        hidden_states = inputs_embeds
        position_embeddings = self.rotary_emb(hidden_states, position_ids)

        for decoder_layer in self.layers[: self.config.num_hidden_layers]:
            hidden_states = decoder_layer(
                hidden_states,
                attention_mask=attention_mask,
                position_ids=position_ids,
                past_key_value=past_key_values,
                use_cache=use_cache,
                cache_position=cache_position,
                position_embeddings=position_embeddings,
                update_past_key_values=update_past_key_values,
                use_block_cache=use_block_cache,
                block_past_key_values=block_past_key_values,
                replace_position=replace_position,
                **kwargs,
            )

        hidden_states = self.norm(hidden_states)
        return BaseModelOutputWithPastAndBlockCache(
            last_hidden_state=hidden_states,
            past_key_values=past_key_values if use_cache else None,
            block_past_key_values=block_past_key_values if use_block_cache else None,
        )


class Fast_dLLM_MoE_QwenForCausalLM(Fast_dLLM_MoE_QwenPreTrainedModel, GenerationMixin):
    _tied_weights_keys = ["lm_head.weight"]
    _tp_plan = {"lm_head": "colwise_rep"}
    _pp_plan = {"lm_head": (["hidden_states"], ["logits"])}

    def __init__(self, config):
        super().__init__(config)
        self.model = Fast_dLLM_MoE_QwenModel(config)
        self.vocab_size = config.vocab_size
        self.lm_head = nn.Linear(config.hidden_size, config.vocab_size, bias=False)
        self.post_init()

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

    @staticmethod
    def _get_language_config(config):
        text_config = getattr(config, "text_config", None)
        if text_config is not None and hasattr(text_config, "hidden_size"):
            return text_config
        return config

    @staticmethod
    def _get_transformer_backbone(model):
        current = model
        visited = set()
        while id(current) not in visited:
            visited.add(id(current))
            if hasattr(current, "layers"):
                return current
            next_module = None
            for attr_name in ("model", "language_model", "text_model", "transformer"):
                candidate = getattr(current, attr_name, None)
                if isinstance(candidate, nn.Module):
                    next_module = candidate
                    break
            if next_module is None:
                break
            current = next_module
        raise ValueError(
            f"Could not locate a transformer backbone with `.layers` on model class "
            f"{model.__class__.__name__}."
        )

    @classmethod
    def _validate_supported_dense_architecture(cls, model_name_or_path: str, dense_config) -> None:
        architectures = [str(name) for name in getattr(dense_config, "architectures", [])]
        architecture_blob = " ".join(architectures).lower()
        hybrid_attention_fields = (
            "linear_conv_kernel_dim",
            "linear_key_head_dim",
            "linear_value_head_dim",
            "linear_num_key_heads",
            "linear_num_value_heads",
        )
        uses_hybrid_attention = any(
            getattr(dense_config, field, None) not in (None, 0)
            for field in hybrid_attention_fields
        )
        if "deltanet" in architecture_blob or uses_hybrid_attention:
            raise NotImplementedError(
                "Official Qwen3.5-style hybrid backbones are not supported by the current "
                "Fast_dLLM_MoE_Qwen backend. This backend assumes a Qwen2/Qwen3-style "
                "decoder with standard q_proj/k_proj/v_proj/o_proj attention and gate/up/down "
                f"MLPs. Please use a Qwen3 dense base model instead, or implement a dedicated "
                f"Qwen3.5 hybrid Fast-dLLM backend. Offending model: {model_name_or_path}"
            )

    @staticmethod
    def _extract_rope_kwargs(dense_config):
        rope_theta = getattr(dense_config, "rope_theta", None)
        rope_scaling = getattr(dense_config, "rope_scaling", None)
        rope_parameters = getattr(dense_config, "rope_parameters", None)

        if rope_scaling is None and isinstance(rope_parameters, dict):
            rope_scaling = dict(rope_parameters)
            rope_theta = rope_scaling.pop("rope_theta", rope_theta)
            if not rope_scaling:
                rope_scaling = None

        if rope_theta is None:
            rope_theta = 10000.0
        return rope_theta, rope_scaling

    @classmethod
    def from_dense_models(
        cls,
        base_model_name_or_path: str,
        domain_model_name_or_paths: Optional[Sequence[str]] = None,
        num_domain_groups: Optional[int] = None,
        num_experts_per_domain: int = 4,
        non_expert_init_strategy: str = "base",
        trust_remote_code: bool = True,
        **kwargs,
    ):
        from transformers import AutoModelForCausalLM

        logger.info("Loading base dense model from %s", base_model_name_or_path)
        base_model = AutoModelForCausalLM.from_pretrained(
            base_model_name_or_path,
            trust_remote_code=trust_remote_code,
        )
        base_backbone = cls._get_transformer_backbone(base_model)
        base_config = cls._get_language_config(base_model.config)
        cls._validate_supported_dense_architecture(base_model_name_or_path, base_config)

        if domain_model_name_or_paths:
            domain_model_paths = list(domain_model_name_or_paths)
            domain_models = [
                AutoModelForCausalLM.from_pretrained(path, trust_remote_code=trust_remote_code)
                for path in domain_model_paths
            ]
            for path, domain_model in zip(domain_model_paths, domain_models):
                cls._validate_supported_dense_architecture(
                    path,
                    cls._get_language_config(domain_model.config),
                )
        else:
            if num_domain_groups is None or num_domain_groups < 1:
                raise ValueError(
                    "Pass domain_model_name_or_paths or set num_domain_groups >= 1 "
                    "to duplicate the base dense model into MoE domain groups."
                )
            domain_model_paths = [base_model_name_or_path] * num_domain_groups
            domain_models = [base_model] * num_domain_groups

        if num_domain_groups is not None and len(domain_models) != num_domain_groups:
            raise ValueError(
                f"num_domain_groups={num_domain_groups} does not match "
                f"{len(domain_models)} domain models."
            )

        cls._validate_dense_model_compatibility(base_config, domain_models)
        mask_token_id = kwargs.pop("mask_token_id", getattr(base_config, "mask_token_id", None))
        bd_size = kwargs.pop("bd_size", getattr(base_config, "bd_size", 32))
        rope_theta, rope_scaling = cls._extract_rope_kwargs(base_config)
        first_attn_layer = base_backbone.layers[0].self_attn

        config = Fast_dLLM_MoE_QwenConfig(
            vocab_size=base_config.vocab_size,
            hidden_size=base_config.hidden_size,
            intermediate_size=base_config.intermediate_size,
            num_hidden_layers=base_config.num_hidden_layers,
            num_attention_heads=base_config.num_attention_heads,
            num_key_value_heads=getattr(base_config, "num_key_value_heads", base_config.num_attention_heads),
            head_dim=getattr(base_config, "head_dim", None),
            hidden_act=getattr(base_config, "hidden_act", "silu"),
            max_position_embeddings=base_config.max_position_embeddings,
            initializer_range=getattr(base_config, "initializer_range", 0.02),
            rms_norm_eps=getattr(base_config, "rms_norm_eps", 1e-6),
            use_cache=getattr(base_config, "use_cache", True),
            pad_token_id=getattr(base_config, "pad_token_id", None),
            bos_token_id=getattr(base_config, "bos_token_id", None),
            eos_token_id=getattr(base_config, "eos_token_id", None),
            tie_word_embeddings=getattr(base_config, "tie_word_embeddings", False),
            rope_theta=rope_theta,
            rope_scaling=rope_scaling,
            use_sliding_window=getattr(base_config, "use_sliding_window", False),
            sliding_window=getattr(base_config, "sliding_window", 4096),
            max_window_layers=getattr(base_config, "max_window_layers", 28),
            layer_types=getattr(base_config, "layer_types", None),
            attention_dropout=getattr(base_config, "attention_dropout", 0.0),
            attention_bias=getattr(base_config, "attention_bias", True),
            qk_norm=getattr(first_attn_layer, "q_norm", None) is not None,
            qk_norm_eps=getattr(base_config, "qk_norm_eps", getattr(base_config, "rms_norm_eps", 1e-6)),
            bd_size=bd_size,
            mask_token_id=mask_token_id,
            num_domain_groups=len(domain_models),
            experts_per_domain=num_experts_per_domain,
            **kwargs,
        )

        logger.info(
            "Initializing Fast-dLLM MoE with %s domain groups and %s experts per domain",
            config.num_domain_groups,
            config.experts_per_domain,
        )
        model = cls(config)

        cls._copy_non_moe_weights(
            target_model=model,
            source_models=[base_model] if non_expert_init_strategy == "base" else [base_model, *domain_models],
        )
        cls._initialize_experts_from_dense_models(
            model=model,
            base_model=base_model,
            domain_models=domain_models,
        )
        return model

    @staticmethod
    def _validate_dense_model_compatibility(base_config, domain_models):
        for idx, domain_model in enumerate(domain_models):
            domain_config = Fast_dLLM_MoE_QwenForCausalLM._get_language_config(domain_model.config)
            fields = [
                "hidden_size",
                "intermediate_size",
                "num_hidden_layers",
                "num_attention_heads",
                "num_key_value_heads",
            ]
            for field in fields:
                if getattr(base_config, field) != getattr(domain_config, field):
                    raise ValueError(
                        f"Domain model {idx} has incompatible {field}: "
                        f"{getattr(domain_config, field)} vs {getattr(base_config, field)}"
                    )
            base_head_dim = getattr(base_config, "head_dim", None)
            domain_head_dim = getattr(domain_config, "head_dim", None)
            if base_head_dim is not None and domain_head_dim is not None and base_head_dim != domain_head_dim:
                raise ValueError(
                    f"Domain model {idx} has incompatible head_dim: {domain_head_dim} vs {base_head_dim}"
                )

    @staticmethod
    def _copy_non_moe_weights(target_model, source_models):
        if not source_models:
            return

        source_param_maps = [dict(model.named_parameters()) for model in source_models]
        skip_fragments = (
            ".mlp.experts.",
            ".mlp.shared_expert.",
            ".mlp.router.",
        )

        with torch.no_grad():
            for name, param in target_model.named_parameters():
                if any(fragment in name for fragment in skip_fragments):
                    continue
                if ".mlp." in name:
                    continue

                matched_params = []
                for param_map in source_param_maps:
                    source_name = name
                    source_param = param_map.get(source_name)
                    if source_param is None and source_name.startswith("model."):
                        source_param = param_map.get(source_name[6:])
                    if source_param is not None and source_param.shape == param.shape:
                        matched_params.append(source_param)

                if not matched_params:
                    continue

                if len(matched_params) == 1:
                    param.copy_(matched_params[0].to(dtype=param.dtype))
                else:
                    avg = torch.zeros_like(param)
                    for matched in matched_params:
                        avg.add_(matched.to(dtype=param.dtype) / len(matched_params))
                    param.copy_(avg)

    @classmethod
    def _initialize_experts_from_dense_models(cls, model, base_model, domain_models):
        config = model.config
        granularity = config.experts_per_domain
        expansion_rate = max(1, config.total_num_experts // max(1, granularity))
        hidden_act = getattr(base_model.config, "hidden_act", "silu")
        is_gated_linear_unit = hidden_act in ["silu", "swiglu", "gelu"]

        if config.moe_router_pre_softmax:
            moe_activation_scale = (
                expansion_rate * granularity * granularity
            ) / config.num_experts_per_tok
        else:
            moe_activation_scale = granularity

        weight_scale = (
            moe_activation_scale ** (1.0 / 3.0)
            if is_gated_linear_unit
            else moe_activation_scale ** (1.0 / 2.0)
        )
        logger.info("Initializing experts with granular upcycling scale %.6f", weight_scale)

        with torch.no_grad():
            base_backbone = cls._get_transformer_backbone(base_model)
            domain_backbones = [cls._get_transformer_backbone(domain_model) for domain_model in domain_models]
            for layer_idx in range(config.num_hidden_layers):
                for domain_idx, domain_backbone in enumerate(domain_backbones):
                    source_mlp = domain_backbone.layers[layer_idx].mlp
                    expert_start = domain_idx * config.experts_per_domain
                    expert_end = expert_start + config.experts_per_domain
                    experts = model.model.layers[layer_idx].mlp.experts[expert_start:expert_end]

                    source_gate_weight = source_mlp.gate_proj.weight.clone() * weight_scale
                    source_up_weight = source_mlp.up_proj.weight.clone() * weight_scale
                    source_down_weight = source_mlp.down_proj.weight.clone() * weight_scale
                    split_size = source_gate_weight.shape[0] // config.experts_per_domain

                    for expert_idx, expert in enumerate(experts):
                        start_idx = expert_idx * split_size
                        end_idx = (expert_idx + 1) * split_size
                        gate_chunk = source_gate_weight[start_idx:end_idx, :]
                        up_chunk = source_up_weight[start_idx:end_idx, :]
                        down_chunk = source_down_weight[:, start_idx:end_idx]
                        cls._copy_weight(expert.gate_proj.weight, gate_chunk, "gate_proj")
                        cls._copy_weight(expert.up_proj.weight, up_chunk, "up_proj")
                        cls._copy_weight(expert.down_proj.weight, down_chunk, "down_proj")

                if config.use_shared_expert:
                    source_mlp = base_backbone.layers[layer_idx].mlp
                    shared_expert = model.model.layers[layer_idx].mlp.shared_expert
                    cls._copy_weight(shared_expert.gate_proj.weight, source_mlp.gate_proj.weight, "shared.gate_proj")
                    cls._copy_weight(shared_expert.up_proj.weight, source_mlp.up_proj.weight, "shared.up_proj")
                    cls._copy_weight(shared_expert.down_proj.weight, source_mlp.down_proj.weight, "shared.down_proj")

    @staticmethod
    def _copy_weight(target_param, source_param, param_name):
        if target_param.shape == source_param.shape:
            target_param.copy_(source_param)
            return
        if target_param.shape == source_param.t().shape:
            target_param.copy_(source_param.t())
            return
        raise ValueError(
            f"Cannot copy {param_name}: source shape {tuple(source_param.shape)} "
            f"does not match target shape {tuple(target_param.shape)}."
        )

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
        **kwargs,
    ):
        block_size = block_size or self.model.bd_size
        if self.training:
            if labels is None or input_ids is None:
                raise ValueError("Training Fast-dLLM MoE requires both input_ids and labels.")

            if mask_id is None:
                mask_id = self.config.mask_token_id
            if mask_id is None:
                raise ValueError("mask_id is required for Fast-dLLM training and was not found in config.")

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
            **kwargs,
        )

        hidden_states = outputs.last_hidden_state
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
        **kwargs,
    ):
        del stopping_criteria, kwargs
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
        x_1 = torch.multinomial(normalized_probs[0], num_samples=1).unsqueeze(0).squeeze(-1)
        return x_1, normalized_probs

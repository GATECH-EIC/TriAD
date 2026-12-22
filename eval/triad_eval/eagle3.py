"""Checkpoint-compatible one-layer EAGLE3 inference head.

Architecture formulas are adapted from EAGLE's Apache-2.0 ``model/cnets.py``
(upstream commit cb7e0841fe0c206c6ed74a197ad5e2a1f13f5a2b).  This module deliberately
does not own or modify the target embedding: callers supply the frozen target
AR base embedding tensor, which is registered as a non-persistent reference.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import torch
import torch.nn.functional as F
from torch import nn


@dataclass(frozen=True)
class Eagle3Config:
    hidden_size: int
    intermediate_size: int
    num_attention_heads: int
    num_key_value_heads: int
    vocab_size: int
    draft_vocab_size: int
    rope_theta: float = 1_000_000.0
    rms_norm_eps: float = 1e-6
    max_position_embeddings: int = 8192
    head_dim: int | None = None

    @property
    def attention_head_dim(self):
        return (
            self.head_dim
            if self.head_dim is not None
            else self.hidden_size // self.num_attention_heads
        )

    @classmethod
    def from_json(cls, path, max_position_embeddings=None):
        value = json.loads(Path(path).read_text())
        fields = {
            name: value[name]
            for name in (
                "hidden_size",
                "intermediate_size",
                "num_attention_heads",
                "num_key_value_heads",
                "vocab_size",
                "draft_vocab_size",
            )
        }
        fields["rope_theta"] = value.get("rope_theta", 1_000_000.0)
        fields["rms_norm_eps"] = value.get("rms_norm_eps", 1e-6)
        fields["head_dim"] = value.get("head_dim")
        fields["max_position_embeddings"] = int(
            max_position_embeddings or value.get("max_position_embeddings", 8192)
        )
        return cls(**fields)

    def validate(self):
        if self.hidden_size <= 0 or self.intermediate_size <= 0 or self.num_attention_heads <= 0:
            raise ValueError("invalid EAGLE3 dimensions")
        if self.num_key_value_heads <= 0 or self.num_attention_heads % self.num_key_value_heads:
            raise ValueError("invalid grouped-query head geometry")
        if self.head_dim is None and self.hidden_size % self.num_attention_heads:
            raise ValueError("invalid grouped-query head geometry")
        if self.attention_head_dim <= 0 or self.attention_head_dim % 2:
            raise ValueError("attention head dimension must be positive and even for RoPE")
        if self.vocab_size <= 0 or self.draft_vocab_size <= 0 or self.max_position_embeddings <= 0:
            raise ValueError("invalid vocabulary or position capacity")


class Eagle3RMSNorm(nn.Module):
    def __init__(self, size, eps):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(size))
        self.variance_epsilon = float(eps)

    def forward(self, value):
        dtype = value.dtype
        normalized = value.float() * torch.rsqrt(
            value.float().pow(2).mean(-1, keepdim=True) + self.variance_epsilon
        )
        return self.weight * normalized.to(dtype)


class Eagle3StaticCache:
    """One-layer KV storage whose Python length changes only outside forward."""

    def __init__(self, config, max_cache_len, *, device=None, dtype=torch.bfloat16):
        config.validate()
        self.max_cache_len = int(max_cache_len)
        if self.max_cache_len <= 0:
            raise ValueError("max_cache_len must be positive")
        head_dim = config.attention_head_dim
        shape = (1, config.num_key_value_heads, self.max_cache_len, head_dim)
        self.key = torch.zeros(shape, device=device, dtype=dtype)
        self.value = torch.zeros_like(self.key)
        self.length = 0


def _rotate_half(value):
    half = value.shape[-1] // 2
    return torch.cat((-value[..., half:], value[..., :half]), dim=-1)


class Eagle3Attention(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.hidden_size = config.hidden_size
        self.num_heads = config.num_attention_heads
        self.num_kv_heads = config.num_key_value_heads
        self.groups = self.num_heads // self.num_kv_heads
        self.head_dim = config.attention_head_dim
        self.rope_theta = float(config.rope_theta)
        self.attention_width = self.num_heads * self.head_dim
        self.q_proj = nn.Linear(2 * self.hidden_size, self.attention_width, bias=False)
        self.k_proj = nn.Linear(2 * self.hidden_size, self.num_kv_heads * self.head_dim, bias=False)
        self.v_proj = nn.Linear(2 * self.hidden_size, self.num_kv_heads * self.head_dim, bias=False)
        self.o_proj = nn.Linear(self.attention_width, self.hidden_size, bias=False)
        inv = 1.0 / (
            self.rope_theta
            ** (torch.arange(0, self.head_dim, 2, dtype=torch.float32) / self.head_dim)
        )
        frequencies = torch.outer(
            torch.arange(config.max_position_embeddings, dtype=torch.float32), inv
        )
        embedding = torch.cat((frequencies, frequencies), dim=-1)
        self.register_buffer("cos_cached", embedding.cos(), persistent=False)
        self.register_buffer("sin_cached", embedding.sin(), persistent=False)

    def forward(self, value, position_ids, ancestry_mask, cache, prefix_length):
        Q = value.shape[1]
        q = self.q_proj(value).view(1, Q, self.num_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(value).view(1, Q, self.num_kv_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(value).view(1, Q, self.num_kv_heads, self.head_dim).transpose(1, 2)
        cos = self.cos_cached[position_ids][:, None]
        sin = self.sin_cached[position_ids][:, None]
        q = q * cos + _rotate_half(q) * sin
        k = k * cos + _rotate_half(k) * sin
        cache.key.index_copy_(2, cache.write_positions, k)
        cache.value.index_copy_(2, cache.write_positions, v)
        # Optional read view for length-bucket graphs. Writes retain the full
        # backing (including masked teacher padding / speculative scratch).
        read_capacity = getattr(cache, "read_capacity", cache.key.shape[2])
        output = F.scaled_dot_product_attention(
            q,
            cache.key[:, :, :read_capacity],
            cache.value[:, :, :read_capacity],
            attn_mask=ancestry_mask[:, None],
            enable_gqa=self.groups != 1,
        )
        output = output.transpose(1, 2).contiguous().reshape(1, Q, self.attention_width)
        return self.o_proj(output)


class Eagle3MLP(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.gate_proj = nn.Linear(config.hidden_size, config.intermediate_size, bias=False)
        self.up_proj = nn.Linear(config.hidden_size, config.intermediate_size, bias=False)
        self.down_proj = nn.Linear(config.intermediate_size, config.hidden_size, bias=False)

    def forward(self, value):
        return self.down_proj(F.silu(self.gate_proj(value)) * self.up_proj(value))


class Eagle3Layer(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.hidden_norm = Eagle3RMSNorm(config.hidden_size, config.rms_norm_eps)
        self.input_layernorm = Eagle3RMSNorm(config.hidden_size, config.rms_norm_eps)
        self.self_attn = Eagle3Attention(config)
        self.post_attention_layernorm = Eagle3RMSNorm(config.hidden_size, config.rms_norm_eps)
        self.mlp = Eagle3MLP(config)

    def forward(self, input_embedding, hidden, position_ids, ancestry_mask, cache, prefix_length):
        residual = hidden
        joined = torch.cat(
            (self.input_layernorm(input_embedding), self.hidden_norm(hidden)), dim=-1
        )
        hidden = residual + self.self_attn(
            joined, position_ids, ancestry_mask, cache, prefix_length
        )
        return hidden + self.mlp(self.post_attention_layernorm(hidden))


class Eagle3Drafter(nn.Module):
    def __init__(self, config, target_embedding_weight, *, dtype=None):
        super().__init__()
        config.validate()
        self.config = config
        if (
            not isinstance(target_embedding_weight, torch.Tensor)
            or target_embedding_weight.ndim != 2
            or tuple(target_embedding_weight.shape) != (config.vocab_size, config.hidden_size)
        ):
            raise ValueError("target embedding must be exact [target_vocab,H] base-AR weight")
        if not target_embedding_weight.is_floating_point():
            raise ValueError("target embedding must be floating point")
        self.register_buffer("_target_embedding", target_embedding_weight, persistent=False)
        self.fc = nn.Linear(3 * config.hidden_size, config.hidden_size, bias=False)
        self.midlayer = Eagle3Layer(config)
        self.norm = Eagle3RMSNorm(config.hidden_size, config.rms_norm_eps)
        self.lm_head = nn.Linear(config.hidden_size, config.draft_vocab_size, bias=False)
        self.register_buffer("d2t", torch.zeros(config.draft_vocab_size, dtype=torch.int32))
        self.register_buffer("t2d", torch.zeros(config.vocab_size, dtype=torch.bool))
        if dtype is not None:
            self.to(dtype=dtype)

    @classmethod
    def from_checkpoint(
        cls, path, target_embedding_weight, *, max_position_embeddings=8192, device=None
    ):
        path = Path(path)
        config = Eagle3Config.from_json(path / "config.json", max_position_embeddings)
        if target_embedding_weight.dtype != torch.bfloat16:
            raise RuntimeError("checkpoint inference requires the exact BF16 target base embedding")
        model = cls(config, target_embedding_weight, dtype=torch.bfloat16)
        if (path / "model.safetensors").is_file():
            from safetensors.torch import load_file

            state = load_file(str(path / "model.safetensors"), device="cpu")
        elif (path / "pytorch_model.bin").is_file():
            # AngelSlim publishes a zip-format PyTorch state dict, not a
            # safetensors file. Never allow arbitrary checkpoint pickle code;
            # mmap also avoids a second full checkpoint copy in host memory.
            state = torch.load(
                path / "pytorch_model.bin", map_location="cpu", weights_only=True, mmap=True
            )
        else:
            raise FileNotFoundError(f"No EAGLE3 checkpoint found in {path}")
        if not isinstance(state, dict) or any(
            not isinstance(tensor, torch.Tensor) for tensor in state.values()
        ):
            raise RuntimeError("checkpoint must be a flat tensor state dict")
        # Some upstream exporters include the shared target embedding. It is
        # not a trainable drafter parameter: accept it only when byte-identical
        # to the caller-owned base embedding, without replacing that reference.
        if "embed_tokens.weight" in state:
            embedding = state.pop("embed_tokens.weight")
            if (
                embedding.shape != target_embedding_weight.shape
                or embedding.dtype != target_embedding_weight.dtype
            ):
                raise RuntimeError("checkpoint target embedding differs from base embedding")
            for begin in range(0, embedding.shape[0], 4096):
                if not torch.equal(
                    embedding[begin : begin + 4096].cpu().contiguous().view(torch.uint8),
                    target_embedding_weight[begin : begin + 4096]
                    .cpu()
                    .contiguous()
                    .view(torch.uint8),
                ):
                    raise RuntimeError("checkpoint target embedding differs from base embedding")
        expected = set(model.state_dict())
        actual = set(state)
        if actual != expected:
            raise RuntimeError(
                f"checkpoint key mismatch missing={sorted(expected - actual)} unexpected={sorted(actual - expected)}"
            )
        if any(
            tensor.dtype != torch.bfloat16
            for name, tensor in state.items()
            if name not in ("d2t", "t2d")
        ):
            raise RuntimeError("all floating checkpoint tensors must be BF16")
        if state["d2t"].dtype not in (torch.int32, torch.int64) or state["t2d"].dtype != torch.bool:
            raise RuntimeError("invalid checkpoint mapping dtypes")
        # Validate before load_state_dict can narrow the original int64 d2t to
        # the runtime int32 buffer, so overflow cannot hide an invalid mapping.
        if bool(
            (
                (state["d2t"].long() < -config.vocab_size)
                | (state["d2t"].long() > config.vocab_size)
            ).any()
        ):
            raise RuntimeError("checkpoint mapping offset outside target vocabulary")
        model.load_state_dict(state, strict=True)
        model._validate_mapping()
        model.requires_grad_(False)
        model.eval()
        if device is not None:
            model.to(device)
        return model

    def _validate_mapping(self):
        if self.d2t.dtype not in (torch.int32, torch.int64) or self.t2d.dtype != torch.bool:
            raise RuntimeError("invalid mapping dtypes")
        mapped = (
            torch.arange(self.config.draft_vocab_size, device=self.d2t.device, dtype=torch.int64)
            + self.d2t.long()
        )
        if (
            bool(((mapped < 0) | (mapped >= self.config.vocab_size)).any())
            or mapped.unique().numel() != mapped.numel()
        ):
            raise RuntimeError("draft-to-target mapping is out of range or non-unique")
        if not bool(self.t2d[mapped].all()) or int(self.t2d.sum()) != self.config.draft_vocab_size:
            raise RuntimeError("t2d membership does not exactly match d2t")

    def draft_to_target_ids(self, draft_ids):
        if draft_ids.dtype != torch.long:
            raise ValueError("draft ids must be int64")
        return draft_ids + self.d2t[draft_ids].long()

    def new_cache(self, max_cache_len, *, device=None, dtype=None):
        parameter = next(self.parameters())
        return Eagle3StaticCache(
            self.config,
            max_cache_len,
            device=device or parameter.device,
            dtype=dtype or parameter.dtype,
        )

    def forward(
        self,
        *,
        next_token_ids,
        position_ids,
        ancestry_mask,
        cache,
        teacher_features=None,
        recurrent_features=None,
    ):
        if (teacher_features is None) == (recurrent_features is None):
            raise ValueError("provide exactly one of teacher_features or recurrent_features")
        features = teacher_features if teacher_features is not None else recurrent_features
        if (
            features.ndim != 3
            or features.shape[0] != 1
            or features.shape[-1] not in (self.config.hidden_size, 3 * self.config.hidden_size)
        ):
            raise ValueError("features must be [1,Q,H] recurrent or [1,Q,3H] teacher")
        if teacher_features is not None and features.shape[-1] != 3 * self.config.hidden_size:
            raise ValueError("teacher features must concatenate three target layers")
        if recurrent_features is not None and features.shape[-1] != self.config.hidden_size:
            raise ValueError("recurrent features must have drafter hidden size")
        Q = features.shape[1]
        if next_token_ids.shape != (1, Q) or next_token_ids.dtype != torch.long:
            raise ValueError("shifted next_token_ids must be int64 [1,Q]")
        # Value-range validation belongs before graph capture via
        # validate_target_token_ids; F.embedding remains the eager fail-closed
        # boundary without introducing a device-to-host scalar here.
        hidden = self.fc(features) if teacher_features is not None else features
        embedding = F.embedding(next_token_ids, self._target_embedding).to(hidden.dtype)
        prefix_length = cache.length
        recurrent = self.midlayer(
            embedding, hidden, position_ids, ancestry_mask, cache, prefix_length
        )
        logits = self.lm_head(self.norm(recurrent))
        return recurrent, logits

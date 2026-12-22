"""TriAD draft: premerge a Qwen3 LoRA adapter, then draft with 8 sequential layer pairs.

The drafter owns its merged weights. Verification always calls the original
target, whose weights and committed KV prefix are never modified by the draft.
"""

import json
import math
from pathlib import Path

import torch
from safetensors import safe_open
from torch import nn
from torch.nn import functional as F

from .triad_attention import overlay_attention


def checkpoint_layout(training, peft, target):
    """Return trained layer pairs and LoRA scale; reject incompatible adapters.

    The TriAD draft uses tail_pairs: the last 2*depth layers as pairs (L, L+1), each pair with two
    attentions and ONE FFN (draft_gap_parallel_ffn_sum). The released draft has depth 8: (20,21)..(34,35).
    """
    if not (training.get("draft_layer_policy") == "tail_pairs"
            and training.get("draft_gap_parallel_ffn_sum")):
        raise ValueError("Unsupported TriAD draft: expected tail_pairs with draft_gap_parallel_ffn_sum")
    depth_set = training.get("draft_depth_set")
    depth = depth_set[0] if isinstance(depth_set, list) and len(depth_set) == 1 else None
    if type(depth) is not int or not 1 <= depth <= 18 or target.num_hidden_layers != 36 \
            or target.model_type != "qwen3":
        raise ValueError("Unsupported tail_pairs depth or target (requires a 36-layer Qwen3)")
    stages = [(i, i + 1) for i in range(36 - 2 * depth, 36, 2)]
    required = dict(
        format_version=1,
        num_hidden_layers=36,
        draft_depth_set=[len(stages)],
        cache_strategy="shared_ar",
        draft_kv_reuse_training=True,
        draft_gap_parallel_layer=False,
        draft_gap_parallel_attention=True,
        draft_mask_pattern="dflash_anchor",
        draft_anchor_width=16,
        draft_window_blocks=1,
        draft_progressive_drop_steps=0,
    )
    if any(training.get(k) != v for k, v in required.items()):
        raise ValueError("Unsupported TriAD depth, masking, or KV reuse configuration")
    if (
        any(
            training.get(k)
            for k in (
                "draft_gap_linear",
                "draft_gap_attention",
                "history_adapter_enabled",
                "draft_gap_parallel_ffn",
                "draft_bonus_deep_ar",
                "draft_bonus_lora_path",
                "draft_bonus_prev_inject",
                "draft_bonus_reject_inject",
            )
        )
        or training.get("draft_gap_parallel_partner", "next") != "next"
    ):
        raise ValueError("Unsupported TriAD branch or bonus configuration")
    mask = training.get("mask_token_id")
    if type(mask) is not int or not 0 <= mask < target.vocab_size:
        raise ValueError("TriAD mask_token_id is outside the base vocabulary")
    layers = peft.get("layers_to_transform")
    if layers is not None and layers != [i for stage in stages for i in stage]:
        raise ValueError("Adapter layer IDs do not match the trained branch layout")
    unsupported = (
        "use_dora",
        "use_rslora",
        "fan_in_fan_out",
        "rank_pattern",
        "alpha_pattern",
        "lora_bias",
        "use_qalora",
        "use_bdlora",
        "layer_replication",
        "alora_invocation_tokens",
        "trainable_token_indices",
        "target_parameters",
        "ensure_weight_tying",
    )
    if (
        peft.get("peft_type") != "LORA"
        or peft.get("bias") != "none"
        or any(peft.get(k) for k in unsupported)
    ):
        raise ValueError("Expected an ordinary bias-free PEFT LoRA adapter")
    rank, alpha = peft.get("r"), peft.get("lora_alpha")
    if (
        type(rank) is not int
        or rank <= 0
        or type(alpha) not in (float, int)
        or not math.isfinite(alpha)
        or alpha <= 0
    ):
        raise ValueError("Invalid LoRA rank or scale")
    return stages, alpha / rank


def _rms(x, weight, eps):
    y = x.float()
    return (y * torch.rsqrt(y.square().mean(-1, keepdim=True) + eps)).to(x.dtype) * weight


def _rotate_half(x):
    left, right = x.chunk(2, dim=-1)
    return torch.cat((-right, left), dim=-1)


class SecondFfnStage(nn.Module):
    """TriAD draft pair: two sequential attentions, then ONE FFN = layer L+1's FFN + merged_mlp LoRA,
    after the trained merged_norm (initialized from layer L+1's post-attention norm). Layer L's FFN is skipped.

    m1 = h + A_L(LN_L h);  mid = m1 + A_{L+1}(LN_{L+1} m1);  out = mid + FFN_{L+1}(merged_norm(mid))
    """

    def __init__(self, layers, config, merged, norm, second_ffn, merged_norm):
        super().__init__()
        self.first = layers[0]
        self.count = len(layers)
        self.heads, self.kv_heads = config.num_attention_heads, config.num_key_value_heads
        self.dim, self.eps = config.head_dim, config.rms_norm_eps
        self.q_size = self.heads * self.dim
        self.kv_size = self.kv_heads * self.dim
        qkv, outputs = [], []
        prefixes = [f"model.layers.{i}." for i in layers]
        for p in prefixes:
            qkv.append(torch.cat([merged(p + f"self_attn.{k}_proj") for k in ("q", "k", "v")]).T)
            outputs.append(merged(p + "self_attn.o_proj").T)
        self.register_buffer("qkv", torch.stack(qkv).contiguous())
        self.register_buffer("o", torch.stack(outputs).contiguous())
        self.register_buffer(
            "gu",
            torch.cat([second_ffn(self.first, "gate_proj"), second_ffn(self.first, "up_proj")])
            .T.contiguous(),
        )
        self.register_buffer("down", second_ffn(self.first, "down_proj").contiguous())
        self.register_buffer("ln2", merged_norm(self.first))
        for name, key in (
            ("ln", "input_layernorm"),
            ("qn", "self_attn.q_norm"),
            ("kn", "self_attn.k_norm"),
        ):
            self.register_buffer(name, torch.stack([norm(p + key) for p in prefixes]))

    def _attend(self, x, lo, hi, cos, sin, cache, start, bucket, valid_width):
        """Attention incl. o_proj of layers first+lo .. first+hi-1; x: (hi-lo, width, hidden)."""
        n, width = hi - lo, x.shape[1]
        q, k, v = torch.bmm(x, self.qkv[lo:hi]).split(
            (self.q_size, self.kv_size, self.kv_size), dim=-1
        )
        q = q.view(n, width, self.heads, self.dim).transpose(1, 2)
        k = k.view(n, width, self.kv_heads, self.dim).transpose(1, 2)
        v = v.view(n, width, self.kv_heads, self.dim).transpose(1, 2)
        q = _rms(q, self.qn[lo:hi, None, None], self.eps)
        k = _rms(k, self.kn[lo:hi, None, None], self.eps)
        q, k = q * cos + _rotate_half(q) * sin, k * cos + _rotate_half(k) * sin
        attn = overlay_attention(q, k, v, cache, self.first + lo, start, valid_width, bucket)
        return torch.bmm(attn.transpose(1, 2).reshape(n, width, self.q_size), self.o[lo:hi])

    def forward(self, hidden, cos, sin, cache, start, bucket, valid_width):
        mid = hidden
        for i in range(self.count):
            x = _rms(mid, self.ln[i : i + 1, None], self.eps)
            mid = mid + self._attend(x, i, i + 1, cos, sin, cache, start, bucket, valid_width)
        gate, up = (_rms(mid, self.ln2, self.eps) @ self.gu).chunk(2, dim=-1)
        return mid + F.linear(F.silu(gate) * up, self.down)


class TriADDraft(nn.Module):
    def __init__(self, target, path):
        super().__init__()
        path, config = Path(path), target.config
        for filename in (
            "adapter_config.json",
            "draft_training_config.json",
            "adapter_model.safetensors",
        ):
            if not (path / filename).is_file():
                raise ValueError(f"Missing TriAD checkpoint file: {filename}")
        peft = json.loads((path / "adapter_config.json").read_text())
        training = json.loads((path / "draft_training_config.json").read_text())
        stages, scale = checkpoint_layout(training, peft, config)
        rope = getattr(config, "rope_parameters", None) or {}
        if (
            getattr(config, "attention_bias", False)
            or config.hidden_act != "silu"
            or rope.get("rope_type", "default") != "default"
        ):
            raise ValueError(
                "Expected standard, bias-free Qwen3 attention, SiLU and rotary embeddings"
            )
        heads, kv_heads = config.num_attention_heads, config.num_key_value_heads
        if config.head_dim not in (32, 64, 128) or heads % kv_heads or heads // kv_heads > 8:
            raise ValueError(
                "Unsupported TriAD overlay head geometry (head_dim 32/64/128, GQA ratio <= 8)"
            )
        self.mask_token_id, self.eps = training["mask_token_id"], config.rms_norm_eps
        base = target.state_dict()
        with safe_open(path / "adapter_model.safetensors", framework="pt", device="cpu") as adapter:
            names = set(adapter.keys())

            def get(key, shape, weight):
                if key not in names or tuple(adapter.get_slice(key).get_shape()) != tuple(shape):
                    raise ValueError(
                        f"Invalid or missing adapter tensor: {key} (expected {tuple(shape)})"
                    )
                return adapter.get_tensor(key).to(weight.device)

            def merged(name):
                weight = base[name + ".weight"]
                emb = name == "model.embed_tokens"
                rows, cols = weight.shape
                prefix = "base_model.model." + name
                a = get(
                    prefix + (".lora_embedding_A" if emb else ".lora_A.weight"),
                    (peft["r"], rows if emb else cols),
                    weight,
                )
                b = get(
                    prefix + (".lora_embedding_B" if emb else ".lora_B.weight"),
                    (cols if emb else rows, peft["r"]),
                    weight,
                )
                delta = b.float() @ a.float()
                return (weight.float() + scale * (delta.T if emb else delta)).to(weight.dtype)

            def norm(name):
                weight = base[name + ".weight"]
                return get("base_model.model." + name + ".weight", weight.shape, weight).to(
                    weight.dtype
                )

            # Each pair carries a trained merged_norm. Released checkpoints record the pair mode as
            # draft_pair_mode; only the sequential ("seq") layout is supported.
            recorded = training.get("draft_pair_mode")
            if recorded is not None and recorded != "seq":
                raise ValueError(f"Unsupported draft_pair_mode {recorded!r}; expected 'seq'")
            if not any(k.endswith(".merged_norm.weight") for k in names):
                raise ValueError("TriAD draft adapter lacks the trained merged_norm weights")

            def second_ffn(layer, proj):
                # merged_mlp base = layer L+1's FFN weights as they are (no norm folding)
                w = base[f"model.layers.{layer + 1}.mlp.{proj}.weight"]
                rows, cols = w.shape
                prefix = f"base_model.model.model.layers.{layer}.merged_mlp.{proj}"
                a = get(prefix + ".lora_A.weight", (peft["r"], cols), w)
                b = get(prefix + ".lora_B.weight", (rows, peft["r"]), w)
                return (w.float() + scale * (b.float() @ a.float())).to(w.dtype)

            def merged_norm(layer):
                ref = base[f"model.layers.{layer + 1}.post_attention_layernorm.weight"]
                key = f"base_model.model.model.layers.{layer}.merged_norm.weight"
                return get(key, ref.shape, ref).to(ref.dtype)

            self.register_buffer("embedding", merged("model.embed_tokens"))
            self.register_buffer("head", merged("lm_head"))
            self.register_buffer("norm", norm("model.norm"))
            self.stages = nn.ModuleList(
                SecondFfnStage(ids, config, merged, norm, second_ffn, merged_norm) for ids in stages
            )
        theta = rope.get("rope_theta", getattr(config, "rope_theta", 1e6))
        freq = (
            torch.arange(0, config.head_dim, 2, device=self.embedding.device).float()
            / config.head_dim
        )
        self.register_buffer("inv_freq", 1.0 / (theta**freq))

    def forward(self, ids, positions, cache, start, bucket, width):
        hidden = F.embedding(ids, self.embedding)
        freq = positions.float()[..., None] * self.inv_freq
        angles = torch.cat((freq, freq), dim=-1)
        cos, sin = angles.cos().to(hidden.dtype)[:, None], angles.sin().to(hidden.dtype)[:, None]
        for stage in self.stages:
            hidden = stage(hidden, cos, sin, cache, start, bucket, width)
        return F.linear(_rms(hidden[:, :-1], self.norm, self.eps), self.head)


@torch.inference_mode()
def build_triad(
    target,
    draft_dir,
    *,
    capacity,
    buckets,
    compile_forward=True,
    temperature=0.0,
    use_cuda_graph=True,
):
    """Build the optimized draft with a stock Qwen3 SDPA verifier. Call prepare() once."""
    from .triad_runtime import TriADRuntime

    if type(target).__name__ != "Qwen3ForCausalLM" or target.config._attn_implementation != "sdpa":
        raise ValueError("TriAD verification requires the unmodified Qwen3ForCausalLM with SDPA")
    if use_cuda_graph and (target.device.type != "cuda" or target.dtype != torch.bfloat16):
        raise ValueError("The optimized TriAD benchmark requires CUDA and a BF16 base model")
    return TriADRuntime(
        target,
        TriADDraft(target, draft_dir).eval(),
        capacity,
        buckets=buckets,
        compile_forward=compile_forward,
        use_cuda_graph=use_cuda_graph,
        temperature=temperature,
    )

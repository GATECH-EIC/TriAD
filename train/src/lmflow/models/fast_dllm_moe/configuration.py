"""Fast-dLLM-v2-aligned Qwen MoE configuration."""

from transformers.configuration_utils import PretrainedConfig, layer_type_validation
from transformers.modeling_rope_utils import rope_config_validation
from transformers.utils import logging


logger = logging.get_logger(__name__)


class Fast_dLLM_MoE_QwenConfig(PretrainedConfig):
    model_type = "Fast_dLLM_MoE_Qwen"
    keys_to_ignore_at_inference = ["past_key_values"]

    base_model_tp_plan = {
        "layers.*.self_attn.q_proj": "colwise",
        "layers.*.self_attn.k_proj": "colwise",
        "layers.*.self_attn.v_proj": "colwise",
        "layers.*.self_attn.o_proj": "rowwise",
        "layers.*.mlp.experts.*.gate_proj": "colwise",
        "layers.*.mlp.experts.*.up_proj": "colwise",
        "layers.*.mlp.experts.*.down_proj": "rowwise",
        "layers.*.mlp.shared_expert.gate_proj": "colwise",
        "layers.*.mlp.shared_expert.up_proj": "colwise",
        "layers.*.mlp.shared_expert.down_proj": "rowwise",
    }
    base_model_pp_plan = {
        "embed_tokens": (["input_ids"], ["inputs_embeds"]),
        "layers": (["hidden_states", "attention_mask"], ["hidden_states"]),
        "norm": (["hidden_states"], ["hidden_states"]),
    }

    def __init__(
        self,
        vocab_size=151936,
        hidden_size=4096,
        intermediate_size=22016,
        num_hidden_layers=32,
        num_attention_heads=32,
        num_key_value_heads=32,
        head_dim=None,
        hidden_act="silu",
        max_position_embeddings=32768,
        initializer_range=0.02,
        rms_norm_eps=1e-6,
        use_cache=True,
        tie_word_embeddings=False,
        rope_theta=10000.0,
        rope_scaling=None,
        use_sliding_window=False,
        sliding_window=4096,
        max_window_layers=28,
        layer_types=None,
        attention_dropout=0.0,
        attention_bias=True,
        qk_norm=False,
        qk_norm_eps=1e-6,
        bd_size=32,
        conplemenrary_mask=True,
        mask_token_id=None,
        num_domain_groups=1,
        experts_per_domain=4,
        num_experts_per_tok=2,
        use_shared_expert=True,
        aux_loss_alpha=0.01,
        router_bias=False,
        norm_router_scores=False,
        routing_type="topk",
        moe_router_pre_softmax=True,
        **kwargs,
    ):
        self.vocab_size = vocab_size
        self.max_position_embeddings = max_position_embeddings
        self.hidden_size = hidden_size
        self.intermediate_size = intermediate_size
        self.num_hidden_layers = num_hidden_layers
        self.num_attention_heads = num_attention_heads
        self.use_sliding_window = use_sliding_window
        self.sliding_window = sliding_window if self.use_sliding_window else None
        self.max_window_layers = max_window_layers

        if num_key_value_heads is None:
            num_key_value_heads = num_attention_heads

        self.num_key_value_heads = num_key_value_heads
        self.head_dim = head_dim if head_dim is not None else hidden_size // num_attention_heads
        self.hidden_act = hidden_act
        self.initializer_range = initializer_range
        self.rms_norm_eps = rms_norm_eps
        self.use_cache = use_cache
        self.rope_theta = rope_theta
        self.rope_scaling = rope_scaling
        self.attention_dropout = attention_dropout
        self.attention_bias = attention_bias
        self.qk_norm = qk_norm
        self.qk_norm_eps = qk_norm_eps
        self.bd_size = bd_size
        self.conplemenrary_mask = conplemenrary_mask
        self.mask_token_id = mask_token_id

        if self.rope_scaling is not None and "type" in self.rope_scaling:
            self.rope_scaling["rope_type"] = self.rope_scaling["type"]
        rope_config_validation(self)

        self.layer_types = layer_types
        if self.layer_types is None:
            self.layer_types = [
                "sliding_attention"
                if self.sliding_window is not None and i >= self.max_window_layers
                else "full_attention"
                for i in range(self.num_hidden_layers)
            ]
        layer_type_validation(self.layer_types)

        self.num_domain_groups = num_domain_groups
        self.experts_per_domain = experts_per_domain
        self.total_num_experts = num_domain_groups * experts_per_domain
        self.num_experts_per_tok = num_experts_per_tok
        self.use_shared_expert = use_shared_expert
        self.aux_loss_alpha = aux_loss_alpha
        self.router_bias = router_bias
        self.norm_router_scores = norm_router_scores
        self.routing_type = routing_type
        self.moe_router_pre_softmax = moe_router_pre_softmax

        super().__init__(tie_word_embeddings=tie_word_embeddings, **kwargs)

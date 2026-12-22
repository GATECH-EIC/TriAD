"""Fast-dLLM-v2-aligned Qwen MoE custom model."""

from transformers import AutoConfig, AutoModel, AutoModelForCausalLM

from .configuration import Fast_dLLM_MoE_QwenConfig
from .modeling import Fast_dLLM_MoE_QwenForCausalLM, Fast_dLLM_MoE_QwenModel


def _register_fast_dllm_moe_model():
    try:
        AutoConfig.register(Fast_dLLM_MoE_QwenConfig.model_type, Fast_dLLM_MoE_QwenConfig)
    except ValueError:
        pass

    try:
        AutoModel.register(Fast_dLLM_MoE_QwenConfig, Fast_dLLM_MoE_QwenModel)
    except ValueError:
        pass

    try:
        AutoModelForCausalLM.register(
            Fast_dLLM_MoE_QwenConfig,
            Fast_dLLM_MoE_QwenForCausalLM,
        )
    except ValueError:
        pass


_register_fast_dllm_moe_model()


__all__ = [
    "Fast_dLLM_MoE_QwenConfig",
    "Fast_dLLM_MoE_QwenModel",
    "Fast_dLLM_MoE_QwenForCausalLM",
]

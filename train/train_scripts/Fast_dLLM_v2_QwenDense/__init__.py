"""Fast-dLLM-v2-aligned Qwen dense custom model."""

from transformers import AutoConfig, AutoModel, AutoModelForCausalLM

from .configuration import Fast_dLLM_QwenConfig
from .modeling import Fast_dLLM_QwenForCausalLM, Fast_dLLM_QwenModel


def _register_fast_dllm_dense_model():
    try:
        AutoConfig.register(Fast_dLLM_QwenConfig.model_type, Fast_dLLM_QwenConfig)
    except ValueError:
        pass

    try:
        AutoModel.register(Fast_dLLM_QwenConfig, Fast_dLLM_QwenModel)
    except ValueError:
        pass

    try:
        AutoModelForCausalLM.register(
            Fast_dLLM_QwenConfig,
            Fast_dLLM_QwenForCausalLM,
        )
    except ValueError:
        pass


_register_fast_dllm_dense_model()


__all__ = [
    "Fast_dLLM_QwenConfig",
    "Fast_dLLM_QwenModel",
    "Fast_dLLM_QwenForCausalLM",
]

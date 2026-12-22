"""Fail-closed checks used by the Fast-dLLM training entry point.

This module intentionally has no ML-framework imports so the checks can be
unit-tested without loading a model (or even installing torch).
"""

from __future__ import annotations

from collections import deque
from typing import Any, Iterator


SUPPORTED_FAST_DLLM_MODEL_TYPES = frozenset(
    {
        "Fast_dLLM_Qwen",
        "Fast_dLLM_MoE_Qwen",
    }
)


def _iter_wrapped_models(model: Any) -> Iterator[Any]:
    """Yield a model and common PEFT/distributed wrapper layers once each."""

    pending = deque([model])
    visited: set[int] = set()
    while pending:
        current = pending.popleft()
        if current is None or id(current) in visited:
            continue
        visited.add(id(current))
        yield current

        for attribute in ("base_model", "model", "module"):
            child = getattr(current, attribute, None)
            if child is not None and child is not current:
                pending.append(child)

        get_base_model = getattr(current, "get_base_model", None)
        if callable(get_base_model):
            try:
                child = get_base_model()
            except (AttributeError, RuntimeError, TypeError):
                child = None
            if child is not None and child is not current:
                pending.append(child)


def validate_fast_dllm_mdm_backend(*, mdm_enabled: bool, backend_model: Any) -> None:
    """Reject ``--mdm`` unless the instantiated backend is Fast-dLLM.

    ``--mdm`` used to affect tokenizer setup only.  Consequently, pointing the
    training command at an ordinary Qwen checkpoint silently trained an AR
    objective even though the command said ``--mdm 1``.  Checking both the
    configuration and the actual instantiated class prevents a renamed config
    (or disabled ``trust_remote_code``) from bypassing the guard.
    """

    if not mdm_enabled:
        return

    wrapped_models = list(_iter_wrapped_models(backend_model))
    configs = []
    seen_configs: set[int] = set()
    for candidate in wrapped_models:
        config = getattr(candidate, "config", None)
        if config is not None and id(config) not in seen_configs:
            configs.append(config)
            seen_configs.add(id(config))

    model_types = {
        getattr(config, "model_type", None)
        for config in configs
        if getattr(config, "model_type", None) is not None
    }
    class_names = {candidate.__class__.__name__ for candidate in wrapped_models}
    has_supported_config = bool(model_types & SUPPORTED_FAST_DLLM_MODEL_TYPES)
    has_fast_dllm_class = any(name.startswith("Fast_dLLM_") for name in class_names)

    if has_supported_config and has_fast_dllm_class:
        return

    observed_types = ", ".join(sorted(model_types)) or "<missing>"
    observed_classes = ", ".join(sorted(class_names)) or "<missing>"
    supported_types = ", ".join(sorted(SUPPORTED_FAST_DLLM_MODEL_TYPES))
    raise RuntimeError(
        "--mdm 1 requires a Fast-dLLM training checkpoint and custom model "
        "implementation; otherwise the run would silently optimize the AR "
        "objective. "
        f"Observed config.model_type={observed_types}; model classes={observed_classes}. "
        f"Expected one of config.model_type={supported_types} and an instantiated "
        "Fast_dLLM_* class. Point --model_name_or_path at the converted "
        "qwen_ar_fast_skeleton/Fast-dLLM checkpoint and enable "
        "--trust_remote_code true. For intentional ordinary Qwen AR LoRA "
        "training, set --mdm 0."
    )

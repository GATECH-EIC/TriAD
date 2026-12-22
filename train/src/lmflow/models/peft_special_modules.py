"""Helpers for configuring non-projection modules in PEFT adapters.

This module intentionally has no torch/transformers/peft imports.  Keeping the
discovery logic dependency-free makes it possible to exercise it in lightweight
unit tests, while the actual PEFT integration remains in ``hf_model_mixin``.
"""

from typing import Any, Iterable, List


def ordered_unique(values: Iterable[str]) -> List[str]:
    """Return non-empty strings in first-seen order without duplicates."""

    result = []
    seen = set()
    for value in values:
        if not value or value in seen:
            continue
        result.append(value)
        seen.add(value)
    return result


def named_modules_with_duplicates(model: Any):
    """Call ``named_modules`` without losing aliases when the API supports it."""

    try:
        return model.named_modules(remove_duplicate=False)
    except TypeError:
        # ``remove_duplicate`` was added after the original named_modules API.
        return model.named_modules()


def module_paths_for_instance(model: Any, target_module: Any) -> List[str]:
    """Find all non-root paths that refer to ``target_module`` by identity."""

    if target_module is None:
        return []
    return ordered_unique(
        name
        for name, module in named_modules_with_duplicates(model)
        if name and module is target_module
    )


def is_normalization_module(module: Any) -> bool:
    """Recognize torch and model-specific LayerNorm/RMSNorm implementations."""

    class_name = type(module).__name__.replace("_", "").lower()
    return class_name.endswith("layernorm") or class_name.endswith("rmsnorm")


def normalization_module_paths(model: Any) -> List[str]:
    """Return fully-qualified paths for every LayerNorm or RMSNorm module."""

    return ordered_unique(
        name
        for name, module in named_modules_with_duplicates(model)
        if name and is_normalization_module(module)
    )


def extend_config_module_names(config: Any, attribute: str, additions: Iterable[str]) -> None:
    """Add module names to a PEFT config while preserving list/set semantics."""

    current = getattr(config, attribute, None)
    additions = ordered_unique(additions)
    if isinstance(current, set):
        current.update(additions)
        return

    combined = ordered_unique([*(current or []), *additions])
    setattr(config, attribute, combined or None)

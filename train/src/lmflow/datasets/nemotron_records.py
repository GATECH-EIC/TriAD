#!/usr/bin/env python
# coding=utf-8
"""Schema helpers for NVIDIA Nemotron post-training SFT records.

Two public releases are supported:

* ``nvidia/Llama-Nemotron-Post-Training-Dataset`` (v1).  Every record carries
  ``input`` (a prompt string or a message list) and ``output`` (the response).
* ``nvidia/Nemotron-Post-Training-Dataset-v2``.  Every record carries a
  ``messages`` list of ``{"role", "content"}`` objects plus ``uuid``,
  ``license``, ``generator``, ``version``, ``category`` and ``reasoning``.
  ``generator`` is one comma-separated string when several models produced a
  record, for example ``"Qwen3-235B-A22B, Qwen3-30B-A3B"``.  Reasoning traces
  are inline in the assistant content as ``<think>...</think>``; reasoning-off
  responses start with an empty ``<think></think>`` block.  The LMFlow
  ``qwen3`` conversation template understands both forms, so records are
  converted without touching the assistant text.

This module deliberately imports nothing beyond the standard library so the
streaming exporter and the offline tests can use it without torch/datasets.
The package ``lmflow/__init__.py`` imports transformers; load this file by
path (``importlib.util.spec_from_file_location``) from dependency-light code.
"""

# No ``from __future__ import annotations`` on purpose: dependency-light callers
# load this file by path, and dataclasses cannot resolve string annotations for
# a module that is absent from ``sys.modules``.
from dataclasses import dataclass, field
import fnmatch
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple


LMFLOW_WRAPPER_KEYS = ("type", "instances")
V1_REQUIRED_KEYS = ("input", "output")
V2_REQUIRED_KEYS = ("messages",)
V2_KNOWN_ROLES = frozenset({"system", "user", "assistant", "tool"})
V2_METADATA_KEYS = ("uuid", "license", "generator", "version", "category", "reasoning")
REASONING_VALUES = ("on", "off")
GENERATOR_MATCH_MODES = ("any", "all", "exact")


def is_lmflow_wrapper(record: Any) -> bool:
    """LMFlow JSON files wrap instances as ``{"type": ..., "instances": [...]}``."""

    return isinstance(record, Mapping) and any(key in record for key in LMFLOW_WRAPPER_KEYS)


def is_nemotron_v1_record(record: Any) -> bool:
    if not isinstance(record, Mapping) or is_lmflow_wrapper(record):
        return False
    if any(key not in record for key in V1_REQUIRED_KEYS):
        return False
    return isinstance(record["input"], (str, Mapping, list)) and isinstance(
        record["output"], (str, Mapping, list)
    )


def is_nemotron_v2_record(record: Any) -> bool:
    """Structural check only; :func:`validate_nemotron_v2_record` explains failures."""

    if not isinstance(record, Mapping) or is_lmflow_wrapper(record):
        return False
    if any(key in record for key in V1_REQUIRED_KEYS):
        return False
    messages = record.get("messages")
    if not isinstance(messages, list) or not messages:
        return False
    return all(
        isinstance(message, Mapping)
        and isinstance(message.get("role"), str)
        and isinstance(message.get("content"), str)
        for message in messages
    )


def split_generator_field(value: Any) -> Tuple[str, ...]:
    """Return the individual generator names recorded on one record.

    The v2 release stores several contributors as one comma-separated string;
    a list is accepted as well.  Empty entries are dropped and order is kept.
    """

    if value is None:
        return ()
    if isinstance(value, str):
        parts: Iterable[Any] = value.split(",")
    elif isinstance(value, (list, tuple)):
        parts = value
    else:
        raise TypeError(f"generator must be a string or a list of strings, got {type(value).__name__}")
    result: List[str] = []
    for part in parts:
        if not isinstance(part, str):
            raise TypeError("generator entries must be strings")
        cleaned = part.strip()
        if cleaned:
            result.append(cleaned)
    return tuple(result)


def validate_nemotron_v2_record(record: Any, *, context: str = "record") -> None:
    """Raise ``ValueError`` describing the first schema violation, if any."""

    if not isinstance(record, Mapping):
        raise ValueError(f"{context} is not a JSON object: {type(record).__name__}")
    if is_lmflow_wrapper(record):
        raise ValueError(f"{context} is an LMFlow wrapper, not a Nemotron record")
    present_v1 = [key for key in V1_REQUIRED_KEYS if key in record]
    if present_v1:
        raise ValueError(
            f"{context} carries v1 field(s) {', '.join(present_v1)}; expected a v2 'messages' record"
        )
    messages = record.get("messages")
    if not isinstance(messages, list) or not messages:
        raise ValueError(f"{context} must contain a non-empty 'messages' list")

    saw_user = False
    for index, message in enumerate(messages):
        if not isinstance(message, Mapping):
            raise ValueError(f"{context} message {index} is not an object")
        role = message.get("role")
        content = message.get("content")
        if not isinstance(role, str) or not role.strip():
            raise ValueError(f"{context} message {index} has no string 'role'")
        if not isinstance(content, str):
            raise ValueError(f"{context} message {index} has no string 'content'")
        normalized_role = role.strip().lower()
        if normalized_role not in V2_KNOWN_ROLES:
            raise ValueError(f"{context} message {index} has unknown role {role!r}")
        if normalized_role == "user":
            saw_user = True
    if not saw_user:
        raise ValueError(f"{context} has no user message")
    last_role = str(messages[-1]["role"]).strip().lower()
    if last_role != "assistant":
        raise ValueError(f"{context} must end with an assistant message, got {last_role!r}")

    generator = record.get("generator")
    if generator is not None:
        try:
            split_generator_field(generator)
        except TypeError as exc:
            raise ValueError(f"{context}: {exc}") from exc
    reasoning = record.get("reasoning")
    if reasoning is not None and not isinstance(reasoning, str):
        raise ValueError(f"{context} 'reasoning' must be a string, got {type(reasoning).__name__}")
    category = record.get("category")
    if category is not None and not isinstance(category, str):
        raise ValueError(f"{context} 'category' must be a string, got {type(category).__name__}")


def normalize_nemotron_v2_messages(
    record: Mapping[str, Any],
    *,
    drop_empty_system: bool = True,
) -> List[Dict[str, str]]:
    """Return ``role``/``content`` messages ready for a chat template.

    Every public v2 record starts with a system message whose content is the
    empty string.  Rendering it would emit an empty ``<|im_start|>system``
    block that inference prompts never contain, so empty system messages are
    dropped by default.  Non-empty system prompts and all assistant text
    (including ``<think>`` blocks) are preserved verbatim.
    """

    validate_nemotron_v2_record(record)
    normalized: List[Dict[str, str]] = []
    for message in record["messages"]:
        role = str(message["role"]).strip().lower()
        content = message["content"]
        if role == "system" and drop_empty_system and not content.strip():
            continue
        normalized.append({"role": role, "content": content})
    return normalized


def convert_nemotron_v2_record(
    record: Mapping[str, Any],
    *,
    drop_empty_system: bool = True,
) -> Dict[str, Any]:
    """Convert one raw v2 record into an LMFlow ``conversation`` instance."""

    return {
        "messages": normalize_nemotron_v2_messages(
            record,
            drop_empty_system=drop_empty_system,
        )
    }


def _normalize_names(values: Iterable[str]) -> Tuple[str, ...]:
    seen: List[str] = []
    for value in values:
        if not isinstance(value, str):
            raise ValueError("names must be strings")
        cleaned = value.strip()
        if cleaned and cleaned not in seen:
            seen.append(cleaned)
    return tuple(seen)


def parse_name_list(value: Optional[str]) -> Tuple[str, ...]:
    """Parse a comma-separated CLI list; ``None``/blank means "no constraint"."""

    if value is None:
        return ()
    return _normalize_names(value.split(","))


def _pattern_matches(pattern: str, name: str) -> bool:
    return fnmatch.fnmatchcase(name.lower(), pattern.lower())


@dataclass(frozen=True)
class NemotronV2Filter:
    """Record-level selection used by the exporter.

    ``generators`` are matched case-insensitively and may contain ``fnmatch``
    wildcards (``Qwen3-*``).  ``generator_match`` decides how the requested
    names relate to the names recorded on a record:

    * ``any``: at least one recorded generator matches one requested pattern;
    * ``all``: every requested pattern matches some recorded generator;
    * ``exact``: ``all`` and, additionally, every recorded generator matches
      some requested pattern (no unrequested contributor).
    """

    generators: Tuple[str, ...] = ()
    generator_match: str = "any"
    reasoning: Optional[str] = None
    categories: Tuple[str, ...] = field(default=())

    def __post_init__(self) -> None:
        object.__setattr__(self, "generators", _normalize_names(self.generators))
        object.__setattr__(self, "categories", _normalize_names(self.categories))
        if self.generator_match not in GENERATOR_MATCH_MODES:
            raise ValueError(
                f"generator_match must be one of {GENERATOR_MATCH_MODES}, got {self.generator_match!r}"
            )
        if self.reasoning is not None:
            normalized = str(self.reasoning).strip().lower()
            if normalized in ("", "all", "any"):
                normalized_value: Optional[str] = None
            elif normalized in REASONING_VALUES:
                normalized_value = normalized
            else:
                raise ValueError(
                    f"reasoning must be one of {REASONING_VALUES + ('all',)}, got {self.reasoning!r}"
                )
            object.__setattr__(self, "reasoning", normalized_value)

    @classmethod
    def from_cli(
        cls,
        *,
        generators: Optional[str] = None,
        generator_match: str = "any",
        reasoning: Optional[str] = None,
        categories: Optional[str] = None,
    ) -> "NemotronV2Filter":
        return cls(
            generators=parse_name_list(generators),
            generator_match=generator_match,
            reasoning=reasoning,
            categories=parse_name_list(categories),
        )

    @property
    def is_noop(self) -> bool:
        return not self.generators and self.reasoning is None and not self.categories

    def generators_match(self, recorded: Sequence[str]) -> bool:
        if not self.generators:
            return True
        recorded_names = tuple(recorded)
        if self.generator_match == "any":
            return any(
                _pattern_matches(pattern, name)
                for name in recorded_names
                for pattern in self.generators
            )
        every_pattern_hit = all(
            any(_pattern_matches(pattern, name) for name in recorded_names)
            for pattern in self.generators
        )
        if self.generator_match == "all":
            return every_pattern_hit
        every_name_requested = all(
            any(_pattern_matches(pattern, name) for pattern in self.generators)
            for name in recorded_names
        )
        return bool(recorded_names) and every_pattern_hit and every_name_requested

    def matches(self, record: Mapping[str, Any]) -> bool:
        if self.categories:
            category = record.get("category")
            if not isinstance(category, str) or category.strip() not in self.categories:
                return False
        if self.reasoning is not None:
            reasoning = record.get("reasoning")
            if not isinstance(reasoning, str) or reasoning.strip().lower() != self.reasoning:
                return False
        if self.generators:
            recorded = split_generator_field(record.get("generator"))
            if not self.generators_match(recorded):
                return False
        return True

    def describe(self) -> Dict[str, Any]:
        return {
            "generators": list(self.generators),
            "generator_match": self.generator_match,
            "reasoning": self.reasoning if self.reasoning is not None else "all",
            "categories": list(self.categories),
            "is_noop": self.is_noop,
        }


__all__ = [
    "GENERATOR_MATCH_MODES",
    "NemotronV2Filter",
    "REASONING_VALUES",
    "V2_METADATA_KEYS",
    "convert_nemotron_v2_record",
    "is_lmflow_wrapper",
    "is_nemotron_v1_record",
    "is_nemotron_v2_record",
    "normalize_nemotron_v2_messages",
    "parse_name_list",
    "split_generator_field",
    "validate_nemotron_v2_record",
]

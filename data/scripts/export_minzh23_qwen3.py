#!/usr/bin/env python3
"""Convert ``minzh23/Qwen3-8B-Nemotron-Post-Training-Dataset-v2`` into Nemotron-v2-style SFT JSONL.

The dataset re-answers the prompts of ``nvidia/Nemotron-Post-Training-Dataset-v2``
with **Qwen3-8B in non-thinking mode** (the author's SGLang pipeline applies the
Qwen3 non-thinking chat template; ``model_reasoning`` is empty in every row).  For
a Fast-dLLM drafter whose verifier is that same Qwen3-8B, these responses are the
verifier's own output distribution, which is exactly what block-wise greedy
acceptance rewards.  Parquet layout of the pinned revision::

    data/math-*.parquet    239,467 rows     data/code-*.parquet    175,000 rows
    data/chat-*.parquet    627,466 rows     data/alpaca-*.parquet   20,022 rows (unusable)

Columns: ``id`` (the Nemotron-v2 uuid), ``system_prompt`` (always empty),
``input_text``, ``model_reasoning`` (always empty), ``model_response``,
``is_finished`` (hard-coded ``True`` by the generation pipeline; no information).

Target: ``<think></think>\\n{model_response}`` -- the Nemotron-v2 reasoning-off
convention that the LMFlow ``qwen3`` template renders as the empty think block an
``enable_thinking=False`` inference prompt ends with.

Filters (first hit wins; every drop is counted per split in the manifest):

* ``reasoning_present``             non-empty ``model_reasoning`` (a thinking-mode row)
* ``empty_prompt`` / ``empty_response``
* ``leading_whitespace``            response starts with a space/tab (raw-template artefact)
* ``special_tokens``                response contains ``<think>``, ``</think>``,
                                    ``<|im_start|>``, ``<|im_end|>``, ...
* ``prompt_too_long_chars``         ``--max-prompt-chars`` (0 = unlimited)
* ``response_too_long_tokens``      response tokens >= ``--max-response-tokens`` (default
                                    3060): generation ran with ``max_new_tokens=3072`` and
                                    rows at the cap are cut mid-derivation (about 8.7% of
                                    math, 3.2% of code, 1.8% of chat)
* ``conversation_too_long_tokens``  prompt + response + template overhead >
                                    ``--max-conversation-tokens`` (default 2048 = one
                                    training block; longer conversations are packed
                                    across blocks and train their tail without the prompt)
* ``repetitive_response``           degenerate loops (40-char tail repeated 8x / zlib ratio < 0.13)
* ``decontaminated``                prompt shares an n-gram with ``--decontaminate-file``
* ``duplicate_prompt``              whitespace/case-normalised prompt already exported
* ``midjourney_downsampled``        WildChat's Midjourney prompt-generator template
                                    (18.8% of chat) kept 1-in-``--midjourney-keep-every``
* ``sample_fraction``               ``--sample-fraction chat=0.3`` deterministic per-split
                                    subsampling (hash of seed, split and row id)

Token filters need ``--tokenizer`` (the training skeleton's Qwen3 tokenizer); without
it they are disabled and the manifest records that.  The ``alpaca`` split
(CodeAlpaca-20k fed through the raw Stanford Alpaca template; 93% chain-of-thought
leakage, 98% at the token cap) is refused unless ``--allow-alpaca`` is given.
Output records use the same key set as ``export_am_qwen3_distilled.py`` so both
exports can be concatenated into one JSONL (``--extra-v2-jsonl``).  Passthrough
records are projected onto that key set and their ``verify_score`` is cleared,
because every column must keep one type across the whole file: the JSON reader
behind ``load_dataset("json", ...)`` infers a schema per chunk and rejects a
column that is null in one chunk and a number in another (AM records carry a
float score, minzh23 rows have none).  ``--passthrough-verbatim`` keeps the
records untouched for a mixture whose types already agree.
"""

import argparse
from collections import Counter
from contextlib import suppress
from datetime import datetime, timezone
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import re
import sys
import time
from typing import Any, Callable, Dict, Iterator, List, Mapping, Optional, Sequence, Tuple
import uuid
import zlib


_SCRIPT_DIR = Path(__file__).resolve().parent


def _load_module_by_path(name: str, path: Path):
    existing = sys.modules.get(name)
    if existing is not None and getattr(existing, "__file__", None) == str(path):
        return existing
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise ImportError(f"cannot load {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


# Shared machinery (decontamination index, target rendering, manifest helpers).
_am = _load_module_by_path("export_am_qwen3_distilled", _SCRIPT_DIR / "export_am_qwen3_distilled.py")
_v1 = _am._v1
validate_nemotron_v2_record = _am.validate_nemotron_v2_record
ContaminationIndex = _am.ContaminationIndex
load_decontamination_texts = _am.load_decontamination_texts
render_assistant = _am.render_assistant
Composition = _am.Composition
ConversionError = _am.ConversionError

DEFAULT_REPOSITORY = "minzh23/Qwen3-8B-Nemotron-Post-Training-Dataset-v2"
DEFAULT_REVISION = "76563ba61337bc9c6c6768d244c55b3e679ff953"
DEFAULT_GENERATOR = "Qwen3-8B"
DEFAULT_VERSION = "minzh23-qwen3-8b-nemotron-v2"
DEFAULT_LICENSE = (
    "unspecified (minzh23/Qwen3-8B-Nemotron-Post-Training-Dataset-v2); prompts from "
    "nvidia/Nemotron-Post-Training-Dataset-v2 (CC BY 4.0), responses generated by Qwen3-8B (Apache-2.0)"
)
KNOWN_SPLITS = ("math", "code", "chat", "alpaca")
DEFAULT_SPLITS = ("math", "code", "chat")
REQUIRED_COLUMNS = ("id", "input_text", "model_response")
OPTIONAL_COLUMNS = ("system_prompt", "model_reasoning", "is_finished")
ALL_COLUMNS = REQUIRED_COLUMNS + OPTIONAL_COLUMNS
DEFAULT_MAX_RESPONSE_TOKENS = 3060
DEFAULT_MAX_CONVERSATION_TOKENS = 2048
# <|im_start|>user\n ... <|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n ... <|im_end|>\n
TEMPLATE_OVERHEAD_TOKENS = 14
DEFAULT_MIDJOURNEY_KEEP_EVERY = 8
DEFAULT_NGRAM = _am.DEFAULT_NGRAM
DEFAULT_BATCH_SIZE = 1024
DEFAULT_PROGRESS_EVERY = 50_000
SPECIAL_TOKEN_RE = re.compile(
    r"<think>|</think>|<\|im_start\|>|<\|im_end\|>|<\|endoftext\|>|<\|user\|>|<\|assistant\|>|\[INST\]"
)
MIDJOURNEY_MARKER = 'As a prompt generator for a generative AI called "Midjourney"'
UUID_NAMESPACE = uuid.UUID("3c1d9a0e-8f7b-4a52-9e6d-0b2a7c4f1e83")
DROP_REASONS = (
    "invalid",
    "reasoning_present",
    "empty_prompt",
    "empty_response",
    "leading_whitespace",
    "special_tokens",
    "prompt_too_long_chars",
    "response_too_long_tokens",
    "conversation_too_long_tokens",
    "repetitive_response",
    "decontaminated",
    "duplicate_prompt",
    "midjourney_downsampled",
    "sample_fraction",
    "source_not_selected",
    "source_limit",
)

CANONICAL_KEYS = (
    "uuid",
    "license",
    "generator",
    "version",
    "category",
    "reasoning",
    "source",
    "prompt_source_file",
    "verify_score",
    "messages",
)
CANONICAL_STRING_KEYS = tuple(k for k in CANONICAL_KEYS if k not in ("verify_score", "messages"))

TokenCounter = Callable[[Sequence[str]], List[int]]
# Maps one raw row of a foreign layout onto the minzh23 column set and names its
# split: returns (split, row) or None when the row belongs to an unselected source.
RowAdapter = Callable[[Mapping[str, Any]], Optional[Tuple[str, Dict[str, Any]]]]


# --------------------------------------------------------------------------- deterministic sampling
def _hash_unit(key: str) -> float:
    digest = hashlib.sha256(key.encode("utf-8")).digest()
    return int.from_bytes(digest[:8], "big") / float(1 << 64)


def keep_by_fraction(key: str, fraction: float) -> bool:
    """Deterministic Bernoulli(fraction) draw keyed on ``key``."""

    if fraction >= 1.0:
        return True
    if fraction <= 0.0:
        return False
    return _hash_unit(key) < fraction


def keep_every(key: str, every: int) -> bool:
    """Keep one row in ``every`` (0 drops all, 1 keeps all), deterministically."""

    if every <= 0:
        return False
    if every == 1:
        return True
    digest = hashlib.sha256(key.encode("utf-8")).digest()
    return int.from_bytes(digest[:8], "big") % every == 0


# --------------------------------------------------------------------------- text heuristics
def looks_repetitive(
    text: str,
    *,
    min_chars: int = 1500,
    max_ratio: float = 0.13,
    window: int = 40,
    repeats: int = 8,
) -> bool:
    """Heuristic for degenerate loops.

    Long texts that zlib compresses below ``max_ratio`` of their size, or whose
    last ``window`` characters occur ``repeats`` or more times, are loops.  Normal
    prose compresses to roughly 0.3-0.4, code to 0.2-0.3.  The defaults were tuned
    on 1,000-row samples against real token counts: they flag no response below
    the 3,072-token generation cap while catching about half of the capped loops
    (a looser 60-char/3-repeat rule hit legitimate answers whose final boxed
    expression or closing sentence repeats earlier text).
    """

    if not text:
        return False
    encoded = text.encode("utf-8")
    if len(text) >= min_chars:
        compressed = len(zlib.compress(encoded, 6))
        if compressed / float(len(encoded)) < max_ratio:
            return True
    tail = text[-window:]
    if len(tail) == window and text.count(tail) >= repeats:
        return True
    return False


def normalized_prompt_digest(prompt: str) -> bytes:
    normalized = re.sub(r"\s+", " ", prompt).strip().lower()
    return hashlib.sha1(normalized.encode("utf-8")).digest()


def is_midjourney_prompt(prompt: str) -> bool:
    return MIDJOURNEY_MARKER in prompt


def stable_uuid(split: str, row_id: str) -> str:
    """Keep the Nemotron-v2 uuid when the id is one; otherwise derive a uuid5."""

    try:
        return str(uuid.UUID(row_id.strip()))
    except ValueError:
        return str(uuid.uuid5(UUID_NAMESPACE, f"{split}|{row_id}"))


# --------------------------------------------------------------------------- record conversion
def convert_row(
    row: Mapping[str, Any],
    *,
    split: str,
    source_file: str,
    generator: str = DEFAULT_GENERATOR,
    license_note: str = DEFAULT_LICENSE,
    repository: str = DEFAULT_REPOSITORY,
    version: str = DEFAULT_VERSION,
) -> Dict[str, Any]:
    """Convert one source row into a v2-schema record (same key set as the AM export).

    A row may carry ``_source`` (set by a row adapter) to label the record's
    ``source`` field; otherwise ``<repository>/<split>`` is used.
    """

    if not isinstance(row, Mapping):
        raise ConversionError(f"row is not a mapping: {type(row).__name__}")
    row_id = row.get("id")
    prompt = row.get("input_text")
    response = row.get("model_response")
    if not isinstance(row_id, str) or not row_id.strip():
        raise ConversionError("row has no string 'id'")
    if not isinstance(prompt, str):
        raise ConversionError("'input_text' is not a string")
    if not isinstance(response, str):
        raise ConversionError("'model_response' is not a string")
    if not prompt.strip():
        raise ConversionError("'input_text' is empty")
    if not response.strip():
        raise ConversionError("'model_response' is empty")

    messages: List[Dict[str, str]] = []
    system = row.get("system_prompt")
    if isinstance(system, str) and system.strip():
        messages.append({"role": "system", "content": system})
    messages.append({"role": "user", "content": prompt})
    messages.append({"role": "assistant", "content": render_assistant("", response, thinking=False)})

    converted: Dict[str, Any] = {
        "uuid": stable_uuid(split, row_id),
        "license": license_note,
        "generator": generator,
        "version": version,
        "category": split,
        "reasoning": "off",
        "source": row["_source"] if isinstance(row.get("_source"), str) and row["_source"] else f"{repository}/{split}",
        "prompt_source_file": source_file,
        "verify_score": None,
        "messages": messages,
    }
    try:
        validate_nemotron_v2_record(converted, context="converted record")
    except ValueError as exc:
        raise ConversionError(str(exc)) from exc
    return converted


class FilterConfig:
    """Filter thresholds; ``0`` disables a length limit."""

    def __init__(
        self,
        *,
        max_prompt_chars: int = 0,
        max_response_tokens: int = DEFAULT_MAX_RESPONSE_TOKENS,
        max_conversation_tokens: int = DEFAULT_MAX_CONVERSATION_TOKENS,
        template_overhead_tokens: int = TEMPLATE_OVERHEAD_TOKENS,
        drop_repetitive: bool = True,
        dedupe: bool = True,
        midjourney_keep_every: int = DEFAULT_MIDJOURNEY_KEEP_EVERY,
        sample_fractions: Optional[Mapping[str, float]] = None,
        seed: int = 0,
    ) -> None:
        for name, value in (
            ("max_prompt_chars", max_prompt_chars),
            ("max_response_tokens", max_response_tokens),
            ("max_conversation_tokens", max_conversation_tokens),
            ("template_overhead_tokens", template_overhead_tokens),
            ("midjourney_keep_every", midjourney_keep_every),
            ("seed", seed),
        ):
            if int(value) != value or value < 0:
                raise ValueError(f"{name} must be a non-negative integer")
        fractions = dict(sample_fractions or {})
        for split, fraction in fractions.items():
            if not 0.0 <= float(fraction) <= 1.0:
                raise ValueError(f"sample fraction for {split!r} must be in [0, 1]")
        self.max_prompt_chars = int(max_prompt_chars)
        self.max_response_tokens = int(max_response_tokens)
        self.max_conversation_tokens = int(max_conversation_tokens)
        self.template_overhead_tokens = int(template_overhead_tokens)
        self.drop_repetitive = bool(drop_repetitive)
        self.dedupe = bool(dedupe)
        self.midjourney_keep_every = int(midjourney_keep_every)
        self.sample_fractions = {k: float(v) for k, v in fractions.items()}
        self.seed = int(seed)

    @property
    def uses_tokens(self) -> bool:
        return self.max_response_tokens > 0 or self.max_conversation_tokens > 0

    def to_dict(self, *, token_filters_active: bool) -> Dict[str, Any]:
        return {
            "max_prompt_chars": self.max_prompt_chars,
            "max_response_tokens": self.max_response_tokens,
            "max_conversation_tokens": self.max_conversation_tokens,
            "template_overhead_tokens": self.template_overhead_tokens,
            "token_filters_active": token_filters_active,
            "drop_repetitive": self.drop_repetitive,
            "dedupe": self.dedupe,
            "midjourney_keep_every": self.midjourney_keep_every,
            "sample_fractions": dict(sorted(self.sample_fractions.items())),
            "seed": self.seed,
        }


def classify_row(
    row: Mapping[str, Any],
    *,
    split: str,
    config: FilterConfig,
    prompt_tokens: Optional[int],
    response_tokens: Optional[int],
    contamination: Optional[ContaminationIndex],
    seen_prompts: Optional[set],
) -> Optional[str]:
    """Return the drop reason for ``row`` or ``None`` when it should be exported.

    Raises :class:`ConversionError` for structurally invalid rows.  ``seen_prompts``
    is updated only for rows that reach the duplicate check, so a dropped copy
    never blocks a later good copy of the same prompt.
    """

    if not isinstance(row, Mapping):
        raise ConversionError(f"row is not a mapping: {type(row).__name__}")
    row_id = row.get("id")
    prompt = row.get("input_text")
    response = row.get("model_response")
    if not isinstance(row_id, str) or not row_id.strip():
        raise ConversionError("row has no string 'id'")
    if not isinstance(prompt, str) or not isinstance(response, str):
        raise ConversionError("'input_text' and 'model_response' must be strings")
    reasoning = row.get("model_reasoning")
    if isinstance(reasoning, str) and reasoning.strip():
        return "reasoning_present"
    if not prompt.strip():
        return "empty_prompt"
    if not response.strip():
        return "empty_response"
    body = response.strip("\n")
    if body[:1] in (" ", "\t"):
        return "leading_whitespace"
    if SPECIAL_TOKEN_RE.search(response):
        return "special_tokens"
    if config.max_prompt_chars and len(prompt) > config.max_prompt_chars:
        return "prompt_too_long_chars"
    if response_tokens is not None and config.max_response_tokens and response_tokens >= config.max_response_tokens:
        return "response_too_long_tokens"
    if (
        prompt_tokens is not None
        and response_tokens is not None
        and config.max_conversation_tokens
        and prompt_tokens + response_tokens + config.template_overhead_tokens > config.max_conversation_tokens
    ):
        return "conversation_too_long_tokens"
    if config.drop_repetitive and looks_repetitive(body):
        return "repetitive_response"
    if contamination is not None and contamination.is_contaminated(prompt):
        return "decontaminated"
    if config.dedupe and seen_prompts is not None:
        digest = normalized_prompt_digest(prompt)
        if digest in seen_prompts:
            return "duplicate_prompt"
        seen_prompts.add(digest)
    if is_midjourney_prompt(prompt) and not keep_every(f"{config.seed}|midjourney|{split}|{row_id}", config.midjourney_keep_every):
        return "midjourney_downsampled"
    fraction = config.sample_fractions.get(split)
    if fraction is not None and not keep_by_fraction(f"{config.seed}|{split}|{row_id}", fraction):
        return "sample_fraction"
    return None


def normalize_passthrough_record(record: Mapping[str, Any]) -> Tuple[Dict[str, Any], List[str]]:
    """Project a v2 record onto :data:`CANONICAL_KEYS`; returns ``(record, notes)``.

    Missing string fields become ``""`` and ``verify_score`` becomes ``None`` so
    that every column of the published JSONL keeps one type from the first record
    to the last.  Extra keys are dropped and counted.
    """

    normalized: Dict[str, Any] = {}
    for key in CANONICAL_STRING_KEYS:
        value = record.get(key)
        normalized[key] = value if isinstance(value, str) else ""
    normalized["verify_score"] = None
    normalized["messages"] = record["messages"]
    notes: List[str] = []
    if isinstance(record.get("verify_score"), (int, float)):
        notes.append("passthrough_verify_score_cleared")
    if any(key not in CANONICAL_KEYS for key in record):
        notes.append("passthrough_extra_keys_dropped")
    return normalized, notes


def row_notes(row: Mapping[str, Any]) -> List[str]:
    notes = []
    if row.get("is_finished") is False:
        notes.append("is_finished_false")
    system = row.get("system_prompt")
    if isinstance(system, str) and system.strip():
        notes.append("system_prompt_kept")
    return notes


# --------------------------------------------------------------------------- inputs
def infer_split(path: Path) -> str:
    """``data/math-00000-of-00002.parquet`` -> ``math``; ``chat.jsonl`` -> ``chat``."""

    stem = path.name.split(".")[0]
    match = re.match(r"^([A-Za-z0-9_]+?)(?:-\d+-of-\d+)?$", stem)
    return (match.group(1) if match else stem).lower()


def _split_files(directory: Path, split: str) -> List[Path]:
    found: List[Path] = []
    for base in (directory / "data", directory):
        if not base.is_dir():
            continue
        for pattern in (f"{split}-*.parquet", f"{split}.parquet", f"{split}-*.jsonl", f"{split}.jsonl"):
            found.extend(sorted(p for p in base.glob(pattern) if p.is_file()))
    unique: List[Path] = []
    for path in found:
        if path not in unique:
            unique.append(path)
    return unique


def resolve_inputs(
    inputs: Sequence[Path],
    input_dir: Optional[Path],
    splits: Sequence[str],
    *,
    allow_alpaca: bool = False,
) -> List[Tuple[str, Path]]:
    """Return ``(split, path)`` pairs for explicit files and/or a snapshot directory."""

    pairs: List[Tuple[str, Path]] = []
    if input_dir is not None:
        if not input_dir.is_dir():
            raise FileNotFoundError(f"input directory does not exist: {input_dir}")
        if not splits:
            raise ValueError("--input-dir needs at least one split")
        for split in splits:
            files = _split_files(input_dir, split)
            if not files:
                raise FileNotFoundError(f"no {split}-*.parquet/.jsonl under {input_dir} (or {input_dir / 'data'})")
            pairs.extend((split, path) for path in files)
    for path in inputs:
        if not path.is_file():
            raise FileNotFoundError(f"input file does not exist: {path}")
        pairs.append((infer_split(path), path))
    if not pairs:
        raise ValueError("no input files; pass --input FILE... or --input-dir DIR --splits ...")
    if not allow_alpaca and any(split == "alpaca" for split, _ in pairs):
        raise ValueError(
            "the alpaca split was generated on the raw Alpaca template (93% chain-of-thought leakage, "
            "98% at the token cap); pass --allow-alpaca if you really want it"
        )
    unknown = sorted({split for split, _ in pairs if split not in KNOWN_SPLITS})
    if unknown:
        print(f"note: unknown split name(s) {', '.join(unknown)}; used verbatim as category", file=sys.stderr)
    return pairs


def iter_source_batches(path: Path, batch_size: int, limit: Optional[int] = None) -> Iterator[List[Dict[str, Any]]]:
    """Yield lists of row dicts from a parquet or JSONL file."""

    if batch_size <= 0:
        raise ValueError("batch_size must be positive")
    remaining = limit
    if path.suffix.lower() == ".parquet":
        try:
            import pyarrow.parquet as pq  # type: ignore
        except ImportError as exc:  # pragma: no cover - environment dependent
            raise RuntimeError("reading parquet needs pyarrow (pip install pyarrow)") from exc
        parquet = pq.ParquetFile(str(path))
        names = set(parquet.schema_arrow.names)
        missing = [column for column in REQUIRED_COLUMNS if column not in names]
        if missing:
            raise ConversionError(f"{path.name}: missing column(s) {', '.join(missing)}")
        columns = [column for column in ALL_COLUMNS if column in names]
        for batch in parquet.iter_batches(batch_size=batch_size, columns=columns):
            rows = batch.to_pylist()
            if remaining is not None:
                rows = rows[:remaining]
                remaining -= len(rows)
            if rows:
                yield rows
            if remaining is not None and remaining <= 0:
                return
        return

    pending: List[Dict[str, Any]] = []
    for _, record in _am._iter_jsonl(path):
        if remaining is not None and remaining <= 0:
            break
        if not isinstance(record, Mapping):
            raise ConversionError(f"{path.name}: record is not a JSON object")
        pending.append(dict(record))
        if remaining is not None:
            remaining -= 1
        if len(pending) >= batch_size:
            yield pending
            pending = []
    if pending:
        yield pending


def build_hf_token_counter(tokenizer_path: str) -> TokenCounter:
    """Token counter backed by the training skeleton's tokenizer (transformers)."""

    try:
        from transformers import AutoTokenizer  # type: ignore
    except ImportError as exc:  # pragma: no cover - environment dependent
        raise RuntimeError("--tokenizer needs the transformers package") from exc
    tokenizer = AutoTokenizer.from_pretrained(tokenizer_path)

    def count(texts: Sequence[str]) -> List[int]:
        if not texts:
            return []
        encoded = tokenizer(list(texts), add_special_tokens=False, return_attention_mask=False)
        return [len(ids) for ids in encoded["input_ids"]]

    return count


# --------------------------------------------------------------------------- materialization
class SplitStats:
    def __init__(self) -> None:
        self.read = 0
        self.written = 0
        self.dropped: Counter = Counter()
        self.notes: Counter = Counter()
        self.prompt_tokens: List[int] = []
        self.response_tokens: List[int] = []

    def to_dict(self) -> Dict[str, Any]:
        return {
            "records_read": self.read,
            "records_written": self.written,
            "dropped": dict(sorted(self.dropped.items())),
            "notes": dict(sorted(self.notes.items())),
            "prompt_tokens": _token_stats(self.prompt_tokens),
            "response_tokens": _token_stats(self.response_tokens),
        }


def _token_stats(values: List[int]) -> Optional[Dict[str, float]]:
    if not values:
        return None
    ordered = sorted(values)
    count = len(ordered)

    def quantile(q: float) -> int:
        return ordered[min(count - 1, int(q * count))]

    return {
        "count": count,
        "mean": round(sum(ordered) / float(count), 1),
        "median": quantile(0.5),
        "p90": quantile(0.9),
        "p99": quantile(0.99),
        "max": ordered[-1],
        "total": sum(ordered),
    }


def materialize_minzh23_export(
    *,
    inputs: Sequence[Tuple[str, Path]],
    output_path: Path,
    manifest_path: Path,
    config: Optional[FilterConfig] = None,
    token_counter: Optional[TokenCounter] = None,
    tokenizer_name: Optional[str] = None,
    contamination: Optional[ContaminationIndex] = None,
    contamination_sources: Sequence[str] = (),
    extra_v2_inputs: Sequence[Path] = (),
    passthrough_verbatim: bool = False,
    generator: str = DEFAULT_GENERATOR,
    license_note: str = DEFAULT_LICENSE,
    repository: str = DEFAULT_REPOSITORY,
    version: str = DEFAULT_VERSION,
    source_kind: str = "minzh23_qwen3_8b_conversion",
    row_adapter: Optional[RowAdapter] = None,
    selected_splits: Sequence[str] = (),
    limit_per_source: Optional[int] = None,
    limit_per_input: Optional[int] = None,
    batch_size: int = DEFAULT_BATCH_SIZE,
    skip_invalid: bool = False,
    overwrite: bool = False,
    progress_every: int = DEFAULT_PROGRESS_EVERY,
) -> Dict[str, Any]:
    """Convert the selected files, append passthrough v2 files, publish JSONL + manifest.

    With ``row_adapter`` every raw row is first mapped onto the minzh23 column set
    and assigned a split by the adapter (``None`` = row of an unselected source),
    so foreign layouts such as the DFlash rollouts share this filter chain.
    ``limit_per_source`` caps the rows per split that enter the filter chain
    (smoke tests on source-ordered files); rows beyond it are never tokenized.
    """

    config = config or FilterConfig()
    if progress_every < 0:
        raise ValueError("progress_every must be non-negative")
    if limit_per_source is not None and limit_per_source <= 0:
        raise ValueError("limit_per_source must be positive")
    if not inputs and not extra_v2_inputs:
        raise ValueError("at least one input or --extra-v2-jsonl is required")
    if token_counter is None and config.uses_tokens:
        print(
            "warning: no tokenizer given; the token-based filters (response cap, conversation length) are disabled",
            file=sys.stderr,
        )
    token_filters_active = token_counter is not None and config.uses_tokens
    output_path = output_path.expanduser().resolve()
    manifest_path = manifest_path.expanduser().resolve()
    if output_path == manifest_path:
        raise ValueError("output and manifest paths must be different")
    for _, path in inputs:
        if not path.is_file():
            raise FileNotFoundError(f"input file does not exist: {path}")
    for path in extra_v2_inputs:
        if not path.is_file():
            raise FileNotFoundError(f"input file does not exist: {path}")
    for path in (output_path, manifest_path):
        if path.exists() and not overwrite:
            raise FileExistsError(f'"{path}" already exists; pass --overwrite to replace it')
        path.parent.mkdir(parents=True, exist_ok=True)

    unique_suffix = f".tmp.{os.getpid()}.{uuid.uuid4().hex}"
    output_tmp = output_path.with_name(output_path.name + unique_suffix)
    manifest_tmp = manifest_path.with_name(manifest_path.name + unique_suffix)
    output_hash = hashlib.sha256()
    output_bytes = 0
    dropped: Counter = Counter()
    notes_total: Counter = Counter()
    composition = Composition()
    split_stats: Dict[str, SplitStats] = {}
    unselected: Counter = Counter()
    considered: Counter = Counter()
    seen_prompts: Optional[set] = set() if config.dedupe else None
    input_reports: List[Dict[str, Any]] = []
    passthrough_reports: List[Dict[str, Any]] = []
    started_at = time.monotonic()
    processed = 0

    def write(record: Mapping[str, Any], *, label: str, index: int) -> None:
        nonlocal output_bytes
        encoded = _v1._encode_record(record, split=label, split_index=index, validate_schema=False)
        output_handle.write(encoded)
        output_hash.update(encoded)
        output_bytes += len(encoded)
        composition.add(record)

    def progress() -> None:
        if progress_every and processed % progress_every == 0:
            elapsed = max(time.monotonic() - started_at, 1e-9)
            print(
                f"processed {processed:,} source rows; written {composition.records:,} "
                f"({processed / elapsed:,.1f} rows/s)",
                file=sys.stderr,
                flush=True,
            )

    try:
        with output_tmp.open("wb") as output_handle:
            for file_split, path in inputs:
                if row_adapter is None:
                    split_stats.setdefault(file_split, SplitStats())
                read = written = 0
                row_index = -1
                for rows in iter_source_batches(path, batch_size, limit_per_input):
                    # 1) adapt and select: (split, row, row_index) for rows still in play
                    prepared: List[Tuple[str, Mapping[str, Any], int]] = []
                    for raw in rows:
                        row_index += 1
                        read += 1
                        processed += 1
                        if row_adapter is None:
                            prepared.append((file_split, raw, row_index))
                            continue
                        try:
                            adapted = row_adapter(raw)
                        except ConversionError as exc:
                            if skip_invalid:
                                dropped["invalid"] += 1
                                continue
                            raise RuntimeError(
                                f"{path.name} row {row_index}: {exc}; pass --skip-invalid to count and skip"
                            ) from exc
                        if adapted is None:
                            dropped["source_not_selected"] += 1
                            unselected[str(raw.get("source", "?"))] += 1
                            continue
                        prepared.append((adapted[0], adapted[1], row_index))
                    if limit_per_source is not None:
                        within: List[Tuple[str, Mapping[str, Any], int]] = []
                        for split, row, index in prepared:
                            if considered[split] >= limit_per_source:
                                dropped["source_limit"] += 1
                                continue
                            considered[split] += 1
                            within.append((split, row, index))
                        prepared = within
                    # 2) token counts only for rows that survived selection
                    prompt_counts: Optional[List[int]] = None
                    response_counts: Optional[List[int]] = None
                    if token_filters_active and prepared:
                        prompt_counts = token_counter(
                            [r.get("input_text") if isinstance(r.get("input_text"), str) else "" for _, r, _ in prepared]
                        )
                        response_counts = token_counter(
                            [r.get("model_response") if isinstance(r.get("model_response"), str) else "" for _, r, _ in prepared]
                        )
                    # 3) the filter chain and conversion
                    for position, (split, row, index) in enumerate(prepared):
                        stats = split_stats.setdefault(split, SplitStats())
                        stats.read += 1
                        prompt_tokens = prompt_counts[position] if prompt_counts is not None else None
                        response_tokens = response_counts[position] if response_counts is not None else None
                        try:
                            reason = classify_row(
                                row,
                                split=split,
                                config=config,
                                prompt_tokens=prompt_tokens,
                                response_tokens=response_tokens,
                                contamination=contamination,
                                seen_prompts=seen_prompts,
                            )
                            converted = None if reason else convert_row(
                                row,
                                split=split,
                                source_file=path.name,
                                generator=generator,
                                license_note=license_note,
                                repository=repository,
                                version=version,
                            )
                        except ConversionError as exc:
                            if skip_invalid:
                                dropped["invalid"] += 1
                                stats.dropped["invalid"] += 1
                                continue
                            raise RuntimeError(
                                f"{path.name} row {index}: {exc}; pass --skip-invalid to count and skip"
                            ) from exc
                        if reason:
                            dropped[reason] += 1
                            stats.dropped[reason] += 1
                            continue
                        assert converted is not None
                        for note in row_notes(row):
                            notes_total[note] += 1
                            stats.notes[note] += 1
                        if prompt_tokens is not None:
                            stats.prompt_tokens.append(prompt_tokens)
                        if response_tokens is not None:
                            stats.response_tokens.append(response_tokens)
                        write(converted, label=split, index=index)
                        written += 1
                        stats.written += 1
                        progress()
                input_reports.append(
                    {
                        "split": file_split if row_adapter is None else "per-row (adapter)",
                        "path": str(path),
                        "bytes": path.stat().st_size,
                        "records_read": read,
                        "records_written": written,
                    }
                )

            for path in extra_v2_inputs:
                read = written = 0
                for index, record in _am._iter_jsonl(path):
                    read += 1
                    processed += 1
                    try:
                        validate_nemotron_v2_record(record, context=f"{path.name} record {index}")
                    except ValueError as exc:
                        if skip_invalid:
                            dropped["passthrough_invalid"] += 1
                            continue
                        raise RuntimeError(f"{exc}; pass --skip-invalid to count and skip") from exc
                    if not passthrough_verbatim:
                        record, notes = normalize_passthrough_record(record)
                        for note in notes:
                            notes_total[note] += 1
                    write(record, label=path.stem, index=index)
                    written += 1
                    progress()
                passthrough_reports.append(
                    {"path": str(path), "bytes": path.stat().st_size, "records_read": read, "records_written": written}
                )

            if composition.records == 0:
                raise RuntimeError("no record survived conversion/filtering; nothing was published")
            output_handle.flush()
            os.fsync(output_handle.fileno())

        elapsed = time.monotonic() - started_at
        manifest: Dict[str, Any] = {
            "schema_version": 1,
            "complete": True,
            "generation_id": uuid.uuid4().hex,
            "created_at_utc": datetime.now(timezone.utc).isoformat(),
            "source": {
                "kind": source_kind,
                "repository": repository,
                "inputs": input_reports,
                "extra_v2_inputs": passthrough_reports,
                "record_schema": "nemotron_v2_raw",
            },
            "settings": {
                "splits": sorted(split_stats),
                "target": "non_thinking (<think></think>\\n{model_response})",
                "tokenizer": tokenizer_name,
                "filters": config.to_dict(token_filters_active=token_filters_active),
                "limit_per_input": limit_per_input,
                "limit_per_source": limit_per_source,
                "selected_splits": list(selected_splits),
                "passthrough_policy": "verbatim" if passthrough_verbatim else "normalized to the canonical key set (verify_score cleared)",
                "generator": generator,
                "system_prompt_policy": "kept when non-empty (always empty in the source)",
                "decontamination": None
                if contamination is None
                else {
                    "files": list(contamination_sources),
                    "ngram": contamination.ngram,
                    "questions": contamination.questions,
                    "index_size": len(contamination),
                },
            },
            "counts": {
                "source_records_processed": processed,
                "written_converted": sum(r["records_written"] for r in input_reports),
                "written_passthrough": sum(r["records_written"] for r in passthrough_reports),
                "dropped": dict(sorted(dropped.items())),
                "unselected_sources": dict(sorted(unselected.items())),
                "notes": dict(sorted(notes_total.items())),
            },
            "splits": {split: stats.to_dict() for split, stats in sorted(split_stats.items())},
            "composition": composition.to_dict(),
            "output": {
                "path": str(output_path),
                "format": "jsonl",
                "record_schema": "nemotron_v2_raw",
                "record_count": composition.records,
                "byte_count": output_bytes,
                "sha256": output_hash.hexdigest(),
            },
            "runtime": {
                "elapsed_seconds": elapsed,
                "python": sys.version.split()[0],
            },
        }
        _v1._write_manifest(manifest_tmp, manifest)
        os.replace(output_tmp, output_path)
        _v1._fsync_directory(output_path.parent)
        os.replace(manifest_tmp, manifest_path)
        _v1._fsync_directory(manifest_path.parent)
        return manifest
    finally:
        with suppress(FileNotFoundError):
            output_tmp.unlink()
        with suppress(FileNotFoundError):
            manifest_tmp.unlink()


# --------------------------------------------------------------------------- CLI
def parse_sample_fraction(value: str) -> Tuple[str, float]:
    if "=" not in value:
        raise argparse.ArgumentTypeError("expected SPLIT=FRACTION, e.g. chat=0.3")
    split, _, fraction_text = value.partition("=")
    split = split.strip().lower()
    if not split:
        raise argparse.ArgumentTypeError("split name is empty")
    try:
        fraction = float(fraction_text)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(f"fraction {fraction_text!r} is not a number") from exc
    if not 0.0 <= fraction <= 1.0:
        raise argparse.ArgumentTypeError("fraction must be in [0, 1]")
    return split, fraction


def parse_splits(value: str) -> List[str]:
    splits = [part.strip().lower() for part in value.split(",") if part.strip()]
    if not splits:
        raise argparse.ArgumentTypeError("at least one split is required")
    return splits


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Convert minzh23/Qwen3-8B-Nemotron-Post-Training-Dataset-v2 (Qwen3-8B, thinking off) "
            "into Nemotron-v2-style SFT records with the non-thinking target."
        ),
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--input", type=Path, nargs="*", default=[], help="parquet/JSONL files; the split is inferred from the file name")
    parser.add_argument("--input-dir", type=Path, default=None, help="snapshot directory holding data/<split>-*.parquet")
    parser.add_argument("--splits", type=parse_splits, default=list(DEFAULT_SPLITS), help="splits taken from --input-dir")
    parser.add_argument("--allow-alpaca", action="store_true", help="permit the (broken) alpaca split")
    parser.add_argument("--output", type=Path, required=True, help="output JSONL path")
    parser.add_argument("--manifest", type=Path, help="manifest path (default: OUTPUT.manifest.json)")
    parser.add_argument("--tokenizer", default=None, help="HF tokenizer directory used for the token filters (the training skeleton)")
    parser.add_argument("--max-response-tokens", type=_v1._nonnegative_integer, default=DEFAULT_MAX_RESPONSE_TOKENS, help="drop responses with at least this many tokens (0 disables)")
    parser.add_argument("--max-conversation-tokens", type=_v1._nonnegative_integer, default=DEFAULT_MAX_CONVERSATION_TOKENS, help="drop prompt+response+overhead longer than this (0 disables)")
    parser.add_argument("--template-overhead-tokens", type=_v1._nonnegative_integer, default=TEMPLATE_OVERHEAD_TOKENS)
    parser.add_argument("--max-prompt-chars", type=_v1._nonnegative_integer, default=0, help="0 = unlimited")
    parser.add_argument("--no-drop-repetitive", action="store_true", help="keep degenerate-loop responses")
    parser.add_argument("--no-dedupe", action="store_true", help="keep duplicate prompts")
    parser.add_argument("--midjourney-keep-every", type=_v1._nonnegative_integer, default=DEFAULT_MIDJOURNEY_KEEP_EVERY, help="keep 1 in N Midjourney-template prompts (1 = all, 0 = none)")
    parser.add_argument("--sample-fraction", type=parse_sample_fraction, action="append", default=[], help="SPLIT=FRACTION deterministic subsampling; may repeat")
    parser.add_argument("--seed", type=_v1._nonnegative_integer, default=0, help="seed for the deterministic sampling decisions")
    parser.add_argument("--decontaminate-file", type=Path, action="append", default=[], help="evaluation questions (.txt/.jsonl/.json); may repeat")
    parser.add_argument("--decontaminate-field", default=None, help="JSON field holding the question text")
    parser.add_argument("--decontaminate-ngram", type=_v1._positive_integer, default=DEFAULT_NGRAM)
    parser.add_argument("--extra-v2-jsonl", type=Path, action="append", default=[], help="v2-schema JSONL appended to the mixture (e.g. an AM science export)")
    parser.add_argument("--passthrough-verbatim", action="store_true", help="append --extra-v2-jsonl records unchanged instead of projecting them onto the canonical key set")
    parser.add_argument("--generator-name", default=DEFAULT_GENERATOR)
    parser.add_argument("--license-note", default=DEFAULT_LICENSE)
    parser.add_argument("--limit-per-input", type=_v1._positive_integer, default=None, help="convert at most N rows per input file (smoke tests)")
    parser.add_argument("--batch-size", type=_v1._positive_integer, default=DEFAULT_BATCH_SIZE, help="rows per parquet/tokenizer batch")
    parser.add_argument("--progress-every", type=_v1._nonnegative_integer, default=DEFAULT_PROGRESS_EVERY)
    parser.add_argument("--skip-invalid", action="store_true", help="count and skip unconvertible rows instead of aborting")
    parser.add_argument("--overwrite", action="store_true")
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    output_path = args.output.expanduser().resolve()
    if output_path.suffix != ".jsonl":
        parser.error("--output must end in .jsonl")
    manifest_path = (
        args.manifest.expanduser().resolve()
        if args.manifest is not None
        else Path(str(output_path) + ".manifest.json")
    )
    if not args.input and args.input_dir is None and not args.extra_v2_jsonl:
        parser.error("provide --input FILE..., --input-dir DIR or --extra-v2-jsonl")
    fractions: Dict[str, float] = {}
    for split, fraction in args.sample_fraction:
        if split in fractions and fractions[split] != fraction:
            parser.error(f"--sample-fraction given twice for {split}")
        fractions[split] = fraction
    try:
        config = FilterConfig(
            max_prompt_chars=args.max_prompt_chars,
            max_response_tokens=args.max_response_tokens,
            max_conversation_tokens=args.max_conversation_tokens,
            template_overhead_tokens=args.template_overhead_tokens,
            drop_repetitive=not args.no_drop_repetitive,
            dedupe=not args.no_dedupe,
            midjourney_keep_every=args.midjourney_keep_every,
            sample_fractions=fractions,
            seed=args.seed,
        )
        inputs: List[Tuple[str, Path]] = []
        if args.input or args.input_dir is not None:
            inputs = resolve_inputs(
                [p.expanduser().resolve() for p in args.input],
                args.input_dir.expanduser().resolve() if args.input_dir is not None else None,
                args.splits,
                allow_alpaca=args.allow_alpaca,
            )
        token_counter = None
        if args.tokenizer:
            token_counter = build_hf_token_counter(args.tokenizer)
            print(f"tokenizer: {args.tokenizer}", file=sys.stderr)
        contamination = None
        contamination_sources: List[str] = []
        if args.decontaminate_file:
            texts: List[str] = []
            for path in args.decontaminate_file:
                path = path.expanduser().resolve()
                loaded = load_decontamination_texts(path, args.decontaminate_field)
                if not loaded:
                    raise ValueError(f"{path}: no question texts found")
                texts.extend(loaded)
                contamination_sources.append(str(path))
            contamination = ContaminationIndex(texts, ngram=args.decontaminate_ngram)
            print(
                f"decontamination index: {contamination.questions:,} questions, "
                f"{len(contamination):,} {contamination.ngram}-grams",
                file=sys.stderr,
            )
        manifest = materialize_minzh23_export(
            inputs=inputs,
            output_path=output_path,
            manifest_path=manifest_path,
            config=config,
            token_counter=token_counter,
            tokenizer_name=args.tokenizer,
            contamination=contamination,
            contamination_sources=contamination_sources,
            extra_v2_inputs=[p.expanduser().resolve() for p in args.extra_v2_jsonl],
            passthrough_verbatim=args.passthrough_verbatim,
            generator=args.generator_name,
            license_note=args.license_note,
            limit_per_input=args.limit_per_input,
            batch_size=args.batch_size,
            skip_invalid=args.skip_invalid,
            overwrite=args.overwrite,
            progress_every=args.progress_every,
        )
        print(f"Wrote {manifest['output']['record_count']:,} records to {output_path}", file=sys.stderr)
        print("Counts: " + json.dumps(manifest["counts"], ensure_ascii=False), file=sys.stderr)
        print("Composition: " + json.dumps(manifest["composition"], ensure_ascii=False), file=sys.stderr)
        for split, stats in manifest["splits"].items():
            print(f"Split {split}: " + json.dumps(stats, ensure_ascii=False), file=sys.stderr)
        print(f"Manifest: {manifest_path}", file=sys.stderr)
        return 0
    except (FileExistsError, FileNotFoundError, RuntimeError, ValueError, OSError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())

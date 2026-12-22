#!/usr/bin/env python
# coding=utf-8
"""Persistent artifacts for final tokenized Fast-dLLM training datasets.

The Hugging Face map cache is intentionally fingerprint based.  This module
provides a more explicit artifact that can be prepared once and loaded on later
training runs without repeating JSON conversion, conversation rendering,
tokenization, or text grouping.

An artifact is published only after ``Dataset.save_to_disk`` and all metadata
have completed.  It is first written to a unique sibling directory and then
renamed into place, so readers never observe a partially written target.
"""

from __future__ import annotations

import hashlib
import json
from numbers import Integral
import os
from pathlib import Path
import shutil
from typing import Any, Dict, Mapping, Optional, Sequence, Tuple
import uuid


ARTIFACT_TYPE = "fast_dllm_tokenized_grouped_dataset"
FORMAT_VERSION = 1
MANIFEST_FILENAME = "fast_dllm_preprocessed_manifest.json"
SUCCESS_FILENAME = "_SUCCESS"
REQUIRED_COLUMNS = ("input_ids", "attention_mask", "labels")
DEFAULT_VALIDATION_SAMPLES = 32


class PreprocessedDatasetError(ValueError):
    """Raised when a prepared dataset is incomplete or incompatible."""


def tokenizer_vocab_sha256(tokenizer: Any) -> str:
    """Return a stable hash of the token-to-id mapping.

    Hashing the mapping, rather than ``str(tokenizer)``, keeps the identity
    stable when a checkpoint is moved while still protecting the embedding/id
    contract required by an already-tokenized dataset.
    """

    try:
        vocabulary = tokenizer.get_vocab()
    except Exception as exc:  # pragma: no cover - tokenizer-specific failure
        raise PreprocessedDatasetError(
            "Cannot fingerprint the tokenizer because get_vocab() failed."
        ) from exc
    if not isinstance(vocabulary, Mapping) or not vocabulary:
        raise PreprocessedDatasetError("Tokenizer vocabulary must be a non-empty mapping.")

    digest = hashlib.sha256()
    for token, token_id in sorted(vocabulary.items(), key=lambda item: item[0]):
        token_bytes = str(token).encode("utf-8")
        digest.update(len(token_bytes).to_bytes(8, byteorder="big", signed=False))
        digest.update(token_bytes)
        digest.update(b"\0")
        digest.update(str(int(token_id)).encode("ascii"))
        digest.update(b"\n")
    return digest.hexdigest()


def _unwrap_hf_dataset(dataset: Any) -> Any:
    get_backend_dataset = getattr(dataset, "get_backend_dataset", None)
    if callable(get_backend_dataset):
        dataset = get_backend_dataset()
    if dataset is None:
        raise PreprocessedDatasetError("The preprocessed dataset is None.")
    return dataset


def _column_names(dataset: Any) -> Sequence[str]:
    columns = getattr(dataset, "column_names", None)
    # DatasetDict.column_names is a mapping.  Training expects one final Dataset.
    if isinstance(columns, Mapping):
        raise PreprocessedDatasetError(
            "A single Hugging Face Dataset is required; DatasetDict is not supported."
        )
    if columns is None:
        features = getattr(dataset, "features", None)
        if isinstance(features, Mapping):
            columns = list(features)
    if columns is None:
        raise PreprocessedDatasetError(
            "The object does not expose Hugging Face Dataset column_names/features."
        )
    return list(columns)


def _sample_indices(row_count: int, sample_count: int) -> Sequence[int]:
    if row_count <= sample_count:
        return list(range(row_count))
    if sample_count <= 1:
        return [0]
    return sorted(
        {
            round(index * (row_count - 1) / (sample_count - 1))
            for index in range(sample_count)
        }
    )


def _validate_dataset_structure(
    dataset: Any,
    *,
    expected_block_size: Optional[int] = None,
    pad_mask_token: bool = False,
    mask_token_id: Optional[int] = None,
    validation_samples: int = DEFAULT_VALIDATION_SAMPLES,
) -> Dict[str, Any]:
    dataset = _unwrap_hf_dataset(dataset)
    columns = _column_names(dataset)
    missing_columns = sorted(set(REQUIRED_COLUMNS).difference(columns))
    if missing_columns:
        raise PreprocessedDatasetError(
            "Preprocessed dataset is missing required columns: "
            + ", ".join(missing_columns)
        )
    unexpected_columns = sorted(set(columns).difference(REQUIRED_COLUMNS))
    if unexpected_columns:
        raise PreprocessedDatasetError(
            "Preprocessed dataset must contain exactly input_ids, attention_mask, "
            f"and labels; unexpected columns: {', '.join(unexpected_columns)}."
        )

    try:
        row_count = len(dataset)
    except TypeError as exc:
        raise PreprocessedDatasetError(
            "Preprocessed dataset must have a known finite row count."
        ) from exc
    if row_count <= 0:
        raise PreprocessedDatasetError("Preprocessed dataset must not be empty.")
    if validation_samples <= 0:
        raise ValueError("validation_samples must be positive.")

    observed_lengths = set()
    for row_index in _sample_indices(row_count, validation_samples):
        row = dataset[row_index]
        field_lengths = {}
        for column in REQUIRED_COLUMNS:
            try:
                field_lengths[column] = len(row[column])
            except (KeyError, TypeError) as exc:
                raise PreprocessedDatasetError(
                    f"Row {row_index} column {column!r} is not a token sequence."
                ) from exc
        if len(set(field_lengths.values())) != 1:
            raise PreprocessedDatasetError(
                f"Row {row_index} has inconsistent sequence lengths: {field_lengths}."
            )
        sequence_length = field_lengths[REQUIRED_COLUMNS[0]]
        if sequence_length <= 0:
            raise PreprocessedDatasetError(
                f"Row {row_index} contains an empty token sequence."
            )
        observed_lengths.add(sequence_length)

        input_ids = row["input_ids"]
        attention_mask = row["attention_mask"]
        labels = row["labels"]
        for position, (input_id, attention, label) in enumerate(
            zip(input_ids, attention_mask, labels)
        ):
            if isinstance(input_id, bool) or not isinstance(input_id, Integral):
                raise PreprocessedDatasetError(
                    f"Row {row_index} input_ids[{position}] is not an integer."
                )
            if input_id < 0:
                raise PreprocessedDatasetError(
                    f"Row {row_index} input_ids[{position}] is negative."
                )
            if isinstance(attention, bool):
                attention = int(attention)
            if not isinstance(attention, Integral) or int(attention) not in (0, 1):
                raise PreprocessedDatasetError(
                    f"Row {row_index} attention_mask[{position}] is not 0 or 1."
                )
            if isinstance(label, bool) or not isinstance(label, Integral):
                raise PreprocessedDatasetError(
                    f"Row {row_index} labels[{position}] is not an integer."
                )
            if int(label) != -100 and int(label) != int(input_id):
                raise PreprocessedDatasetError(
                    f"Row {row_index} labels[{position}] must be -100 or match input_ids."
                )
            if int(attention) == 0:
                if int(label) != -100:
                    raise PreprocessedDatasetError(
                        f"Row {row_index} labels[{position}] must be -100 when attention is 0."
                    )
                if pad_mask_token:
                    if mask_token_id is None:
                        raise PreprocessedDatasetError(
                            "mask_token_id is required to validate pad_mask_token data."
                        )
                    if int(input_id) != int(mask_token_id):
                        raise PreprocessedDatasetError(
                            f"Row {row_index} input_ids[{position}] must equal mask_token_id "
                            "when attention is 0 and pad_mask_token is enabled."
                        )

    if len(observed_lengths) != 1:
        raise PreprocessedDatasetError(
            "Sampled rows do not have one fixed sequence length: "
            f"{sorted(observed_lengths)}. Save the final grouped/blocked dataset instead."
        )
    sequence_length = next(iter(observed_lengths))
    if expected_block_size is not None:
        expected_block_size = int(expected_block_size)
        if expected_block_size <= 0:
            raise PreprocessedDatasetError("block_size must be positive.")
        if sequence_length != expected_block_size:
            raise PreprocessedDatasetError(
                "Prepared sequence length does not match block_size: "
                f"observed {sequence_length}, expected {expected_block_size}."
            )

    return {
        "num_rows": row_count,
        "columns": columns,
        "sequence_length": sequence_length,
        "validation_samples": min(row_count, validation_samples),
        "fingerprint": getattr(dataset, "_fingerprint", None),
    }


def _argument_value(
    data_args: Any,
    model_args: Any,
    name: str,
    *,
    prefer_model_args: bool = False,
) -> Any:
    sources = (model_args, data_args) if prefer_model_args else (data_args, model_args)
    for source in sources:
        if source is None or not hasattr(source, name):
            continue
        value = getattr(source, name)
        if value is not None:
            return value
    return None


def _normalise_scalar(value: Any) -> Any:
    if value is None or isinstance(value, (str, bool, int, float)):
        return value
    if hasattr(value, "item"):
        return value.item()
    return str(value)


def _preprocessing_settings(data_args: Any, model_args: Any = None) -> Dict[str, Any]:
    settings = {
        "block_size": _argument_value(data_args, model_args, "block_size"),
        "bd_size": _argument_value(data_args, model_args, "bd_size"),
        "pad_mask_token": _argument_value(data_args, model_args, "pad_mask_token"),
        "group_texts_batch_size": _argument_value(
            data_args, model_args, "group_texts_batch_size"
        ),
        "conversation_template": _argument_value(
            data_args, model_args, "conversation_template"
        ),
        "train_on_prompt": _argument_value(data_args, model_args, "train_on_prompt"),
        "disable_group_texts": _argument_value(
            data_args, model_args, "disable_group_texts"
        ),
        "mdm": _argument_value(
            data_args, model_args, "mdm", prefer_model_args=True
        ),
    }
    return {key: _normalise_scalar(value) for key, value in settings.items()}


def _resolve_mask_token_id(data_args: Any, tokenizer: Any) -> Optional[int]:
    if data_args is not None:
        for name in ("mask_id", "mask_token_id"):
            value = getattr(data_args, name, None)
            if value is not None:
                return int(value)

    vocabulary = tokenizer.get_vocab()
    if "|<MASK>|" in vocabulary:
        return int(vocabulary["|<MASK>|"])
    value = getattr(tokenizer, "mask_token_id", None)
    return None if value is None else int(value)


def _tokenizer_settings(data_args: Any, tokenizer: Any) -> Dict[str, Any]:
    try:
        tokenizer_length = len(tokenizer)
    except TypeError as exc:
        raise PreprocessedDatasetError("Tokenizer must implement __len__().") from exc
    special_token_ids = {}
    for name in (
        "pad_token_id",
        "bos_token_id",
        "eos_token_id",
        "unk_token_id",
        "sep_token_id",
        "cls_token_id",
    ):
        value = getattr(tokenizer, name, None)
        special_token_ids[name] = None if value is None else int(value)
    additional_ids = getattr(tokenizer, "additional_special_tokens_ids", None)
    special_token_ids["additional_special_tokens_ids"] = (
        None if additional_ids is None else [int(value) for value in additional_ids]
    )

    return {
        "length": int(tokenizer_length),
        "mask_token_id": _resolve_mask_token_id(data_args, tokenizer),
        "vocab_sha256": tokenizer_vocab_sha256(tokenizer),
        "padding_side": _normalise_scalar(getattr(tokenizer, "padding_side", None)),
        "truncation_side": _normalise_scalar(
            getattr(tokenizer, "truncation_side", None)
        ),
        "model_max_length": _normalise_scalar(
            getattr(tokenizer, "model_max_length", None)
        ),
        "special_token_ids": special_token_ids,
        "class": f"{tokenizer.__class__.__module__}.{tokenizer.__class__.__qualname__}",
        "name_or_path": _normalise_scalar(getattr(tokenizer, "name_or_path", None)),
    }


def _build_manifest(
    dataset: Any,
    *,
    data_args: Any,
    tokenizer: Any,
    source_path: Optional[str] = None,
    model_args: Any = None,
    validation_samples: int = DEFAULT_VALIDATION_SAMPLES,
) -> Dict[str, Any]:
    preprocessing = _preprocessing_settings(data_args, model_args)
    tokenizer_settings = _tokenizer_settings(data_args, tokenizer)
    structure = _validate_dataset_structure(
        dataset,
        expected_block_size=preprocessing["block_size"],
        pad_mask_token=bool(preprocessing["pad_mask_token"]),
        mask_token_id=tokenizer_settings["mask_token_id"],
        validation_samples=validation_samples,
    )
    if preprocessing["block_size"] is None:
        preprocessing["block_size"] = structure["sequence_length"]

    bd_size = preprocessing["bd_size"]
    if bd_size is not None:
        bd_size = int(bd_size)
        if bd_size <= 0:
            raise PreprocessedDatasetError("bd_size must be positive.")
        preprocessing["bd_size"] = bd_size
    if preprocessing["pad_mask_token"] and bd_size is None:
        raise PreprocessedDatasetError(
            "bd_size is required when pad_mask_token is enabled."
        )
    if (
        preprocessing["pad_mask_token"]
        and int(preprocessing["block_size"]) % bd_size != 0
    ):
        raise PreprocessedDatasetError(
            "block_size must be divisible by bd_size when pad_mask_token is enabled."
        )

    manifest = {
        "artifact_type": ARTIFACT_TYPE,
        "format_version": FORMAT_VERSION,
        "complete": True,
        "dataset": structure,
        "preprocessing": preprocessing,
        "tokenizer": tokenizer_settings,
        "source_path": None if source_path is None else str(Path(source_path)),
    }
    if model_args is not None:
        manifest["model"] = {
            "model_name_or_path": _normalise_scalar(
                getattr(model_args, "model_name_or_path", None)
            ),
            "model_revision": _normalise_scalar(
                getattr(model_args, "model_revision", None)
            ),
        }
    return manifest


def _canonical_json_bytes(value: Mapping[str, Any]) -> bytes:
    return (
        json.dumps(value, ensure_ascii=False, sort_keys=True, indent=2) + "\n"
    ).encode("utf-8")


def _write_new_file(path: Path, payload: bytes) -> None:
    with path.open("xb") as output_file:
        output_file.write(payload)
        output_file.flush()
        os.fsync(output_file.fileno())


def _path_lexists(path: Path) -> bool:
    return os.path.lexists(os.fspath(path))


def _remove_owned_temporary_path(path: Path) -> None:
    if path.is_dir() and not path.is_symlink():
        shutil.rmtree(path)
    elif _path_lexists(path):
        path.unlink()


def save_preprocessed_dataset(
    hf_dataset: Any,
    path: os.PathLike[str] | str,
    *,
    data_args: Any,
    tokenizer: Any,
    source_path: Optional[str] = None,
    model_args: Any = None,
    validation_samples: int = DEFAULT_VALIDATION_SAMPLES,
    save_to_disk_kwargs: Optional[Mapping[str, Any]] = None,
) -> Dict[str, Any]:
    """Validate and atomically publish a final tokenized/grouped dataset.

    The function deliberately has no overwrite option.  Choose a new output
    directory (or explicitly move the old artifact aside) to avoid destroying
    a known-good multi-hour preprocessing result.
    """

    dataset = _unwrap_hf_dataset(hf_dataset)
    target = Path(path).expanduser()
    if _path_lexists(target):
        raise FileExistsError(
            f"Refusing to overwrite existing preprocessed dataset: {target}"
        )
    target.parent.mkdir(parents=True, exist_ok=True)

    manifest = _build_manifest(
        dataset,
        data_args=data_args,
        tokenizer=tokenizer,
        source_path=source_path,
        model_args=model_args,
        validation_samples=validation_samples,
    )
    temporary = target.parent / f".{target.name}.tmp-{uuid.uuid4().hex}"
    try:
        kwargs = dict(save_to_disk_kwargs or {})
        dataset.save_to_disk(str(temporary), **kwargs)

        manifest_payload = _canonical_json_bytes(manifest)
        _write_new_file(temporary / MANIFEST_FILENAME, manifest_payload)
        success_payload = _canonical_json_bytes(
            {
                "artifact_type": ARTIFACT_TYPE,
                "format_version": FORMAT_VERSION,
                "manifest_sha256": hashlib.sha256(manifest_payload).hexdigest(),
            }
        )
        # The completion marker is always the last file written.
        _write_new_file(temporary / SUCCESS_FILENAME, success_payload)

        if _path_lexists(target):
            raise FileExistsError(
                f"Refusing to overwrite concurrently created dataset: {target}"
            )
        temporary.rename(target)
    except Exception:
        _remove_owned_temporary_path(temporary)
        raise
    return manifest


def _read_and_verify_manifest(path: Path) -> Dict[str, Any]:
    manifest_path = path / MANIFEST_FILENAME
    success_path = path / SUCCESS_FILENAME
    if not success_path.is_file():
        raise PreprocessedDatasetError(
            f"Prepared dataset is incomplete: missing {SUCCESS_FILENAME} in {path}."
        )
    if not manifest_path.is_file():
        raise PreprocessedDatasetError(
            f"Prepared dataset is incomplete: missing {MANIFEST_FILENAME} in {path}."
        )
    try:
        manifest_payload = manifest_path.read_bytes()
        manifest = json.loads(manifest_payload)
        success = json.loads(success_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise PreprocessedDatasetError(
            f"Cannot read prepared dataset metadata from {path}."
        ) from exc

    if manifest.get("artifact_type") != ARTIFACT_TYPE:
        raise PreprocessedDatasetError(
            f"Unsupported artifact_type: {manifest.get('artifact_type')!r}."
        )
    if manifest.get("format_version") != FORMAT_VERSION:
        raise PreprocessedDatasetError(
            "Unsupported preprocessed dataset format version: "
            f"{manifest.get('format_version')!r}."
        )
    if manifest.get("complete") is not True:
        raise PreprocessedDatasetError("Preprocessed dataset manifest is not complete.")
    expected_hash = success.get("manifest_sha256")
    actual_hash = hashlib.sha256(manifest_payload).hexdigest()
    if expected_hash != actual_hash:
        raise PreprocessedDatasetError(
            "Preprocessed dataset manifest hash does not match _SUCCESS."
        )
    return manifest


def _validate_manifest_dataset(
    dataset: Any,
    manifest: Mapping[str, Any],
    *,
    validation_samples: int = DEFAULT_VALIDATION_SAMPLES,
) -> None:
    dataset_metadata = manifest.get("dataset")
    if not isinstance(dataset_metadata, Mapping):
        raise PreprocessedDatasetError("Manifest is missing dataset metadata.")
    expected_sequence_length = dataset_metadata.get("sequence_length")
    preprocessing = manifest.get("preprocessing")
    tokenizer_settings = manifest.get("tokenizer")
    if not isinstance(preprocessing, Mapping):
        raise PreprocessedDatasetError("Manifest is missing preprocessing metadata.")
    if not isinstance(tokenizer_settings, Mapping):
        raise PreprocessedDatasetError("Manifest is missing tokenizer metadata.")
    structure = _validate_dataset_structure(
        dataset,
        expected_block_size=expected_sequence_length,
        pad_mask_token=bool(preprocessing.get("pad_mask_token")),
        mask_token_id=tokenizer_settings.get("mask_token_id"),
        validation_samples=validation_samples,
    )
    if structure["num_rows"] != dataset_metadata.get("num_rows"):
        raise PreprocessedDatasetError(
            "Prepared dataset row count does not match its manifest: "
            f"{structure['num_rows']} != {dataset_metadata.get('num_rows')}."
        )
    if set(structure["columns"]) != set(dataset_metadata.get("columns", [])):
        raise PreprocessedDatasetError(
            "Prepared dataset columns do not match its manifest."
        )


def _validate_runtime_preprocessing(
    manifest: Mapping[str, Any], data_args: Any, model_args: Any
) -> None:
    expected = manifest.get("preprocessing")
    if not isinstance(expected, Mapping):
        raise PreprocessedDatasetError("Manifest is missing preprocessing metadata.")
    current = _preprocessing_settings(data_args, model_args)
    for name, current_value in current.items():
        # Missing/None values have not been resolved yet (notably bd_size before
        # model construction), so validation is deferred to the runtime call.
        if current_value is None:
            continue
        expected_value = expected.get(name)
        if current_value != expected_value:
            raise PreprocessedDatasetError(
                "Preprocessed dataset setting mismatch for "
                f"{name}: artifact={expected_value!r}, runtime={current_value!r}."
            )


def load_preprocessed_dataset(
    path: os.PathLike[str] | str,
    data_args: Any = None,
    *,
    validation_samples: int = DEFAULT_VALIDATION_SAMPLES,
) -> Tuple[Any, Dict[str, Any]]:
    """Load a completed artifact and validate its structure and data settings."""

    artifact_path = Path(path).expanduser()
    if not artifact_path.is_dir():
        raise FileNotFoundError(
            f"Preprocessed dataset directory does not exist: {artifact_path}"
        )
    manifest = _read_and_verify_manifest(artifact_path)
    try:
        from datasets import load_from_disk
    except ImportError as exc:  # pragma: no cover - project dependency
        raise RuntimeError(
            "Loading a preprocessed dataset requires the 'datasets' package."
        ) from exc
    dataset = load_from_disk(str(artifact_path))
    _validate_manifest_dataset(
        dataset, manifest, validation_samples=validation_samples
    )
    if data_args is not None:
        _validate_runtime_preprocessing(manifest, data_args, model_args=None)
    return dataset, manifest


def validate_preprocessed_dataset_runtime(
    manifest: Mapping[str, Any],
    *,
    data_args: Any,
    tokenizer: Any,
    model_args: Any = None,
) -> None:
    """Fail closed when runtime preprocessing/token-id semantics differ."""

    if manifest.get("artifact_type") != ARTIFACT_TYPE:
        raise PreprocessedDatasetError("Not a Fast-dLLM preprocessed dataset manifest.")
    _validate_runtime_preprocessing(manifest, data_args, model_args)

    expected_tokenizer = manifest.get("tokenizer")
    if not isinstance(expected_tokenizer, Mapping):
        raise PreprocessedDatasetError("Manifest is missing tokenizer metadata.")
    current_tokenizer = _tokenizer_settings(data_args, tokenizer)
    for name in (
        "length",
        "mask_token_id",
        "vocab_sha256",
        "padding_side",
        "truncation_side",
        "model_max_length",
        "special_token_ids",
    ):
        if current_tokenizer[name] != expected_tokenizer.get(name):
            raise PreprocessedDatasetError(
                "Preprocessed dataset tokenizer mismatch for "
                f"{name}: artifact={expected_tokenizer.get(name)!r}, "
                f"runtime={current_tokenizer[name]!r}."
            )


__all__ = [
    "ARTIFACT_TYPE",
    "FORMAT_VERSION",
    "MANIFEST_FILENAME",
    "SUCCESS_FILENAME",
    "REQUIRED_COLUMNS",
    "PreprocessedDatasetError",
    "load_preprocessed_dataset",
    "save_preprocessed_dataset",
    "tokenizer_vocab_sha256",
    "validate_preprocessed_dataset_runtime",
]

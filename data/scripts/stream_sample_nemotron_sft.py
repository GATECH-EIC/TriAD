#!/usr/bin/env python3
"""Materialize a reproducible streaming sample of the Nemotron SFT dataset.

This utility intentionally writes the original ``input``/``output`` records
without converting them to LMFlow's conversation representation.  The local
JSONL can therefore be passed directly to this repository's ``run.sh``.

By default, the script uses the dataset card's official split counts at a fixed
revision and runs Algorithm R over global integer indices.  It then scans the
complete remote stream and writes records whose indices were selected.  This
is an exact uniform sample without replacement and avoids storing the complete
source dataset locally.  An explicitly selected ``fast_buffer`` mode stops
early, at the cost of approximate sampling.
"""

from __future__ import annotations

import argparse
from contextlib import suppress
from datetime import datetime, timezone
import hashlib
from importlib.metadata import PackageNotFoundError, version as package_version
import json
import os
from pathlib import Path
import random
import sys
import time
from typing import Any, Callable, Dict, Iterator, List, Mapping, Optional, Sequence, Tuple
import uuid


DEFAULT_REPOSITORY = "nvidia/Llama-Nemotron-Post-Training-Dataset"
DEFAULT_CONFIG = "SFT"
DEFAULT_REVISION = "8e1e47a67ced79723ad0735efc5a45f8bb5aabd6"
DEFAULT_SPLIT_SIZES = {
    "chat": 39_792,
    "code": 10_108_883,
    "math": 22_066_397,
    "safety": 31_426,
    "science": 708_920,
}
DEFAULT_SAMPLE_COUNT = 3_000_000
DEFAULT_SEED = 42
DEFAULT_SHUFFLE_BUFFER_SIZE = 10_000
DEFAULT_PROGRESS_EVERY = 1_000_000

StreamFactory = Callable[[str, int, int], Iterator[Mapping[str, Any]]]
RawStreamFactory = Callable[[str], Iterator[Mapping[str, Any]]]


def _positive_integer(value: str) -> int:
    parsed = int(value)
    if parsed <= 0:
        raise argparse.ArgumentTypeError("must be a positive integer")
    return parsed


def _nonnegative_integer(value: str) -> int:
    parsed = int(value)
    if parsed < 0:
        raise argparse.ArgumentTypeError("must be a non-negative integer")
    return parsed


def _parse_splits(value: str) -> List[str]:
    splits = [part.strip() for part in value.split(",") if part.strip()]
    if not splits:
        raise argparse.ArgumentTypeError("must contain at least one split name")
    if len(set(splits)) != len(splits):
        raise argparse.ArgumentTypeError("split names must be unique")
    return splits


def parse_split_size_overrides(values: Sequence[str]) -> Dict[str, int]:
    """Parse repeated ``SPLIT=COUNT`` values."""

    result: Dict[str, int] = {}
    for value in values:
        split, separator, raw_count = value.partition("=")
        split = split.strip()
        if not separator or not split:
            raise ValueError(f'invalid split size "{value}"; expected SPLIT=COUNT')
        try:
            count = int(raw_count)
        except ValueError as exc:
            raise ValueError(
                f'invalid split size "{value}"; COUNT must be an integer'
            ) from exc
        if count <= 0:
            raise ValueError(f'invalid split size "{value}"; COUNT must be positive')
        if split in result:
            raise ValueError(f'duplicate size override for split "{split}"')
        result[split] = count
    return result


def apportion_samples(split_sizes: Mapping[str, int], sample_count: int) -> Dict[str, int]:
    """Allocate an exact sample count using deterministic largest remainders."""

    if sample_count <= 0:
        raise ValueError("sample_count must be positive")
    if not split_sizes:
        raise ValueError("at least one split is required")

    ordered_sizes: List[Tuple[str, int]] = []
    for split, size in split_sizes.items():
        if not isinstance(size, int) or isinstance(size, bool) or size <= 0:
            raise ValueError(f'size for split "{split}" must be a positive integer')
        ordered_sizes.append((split, size))

    total_size = sum(size for _, size in ordered_sizes)
    if sample_count > total_size:
        raise ValueError(
            f"requested {sample_count:,} examples, but the selected splits contain "
            f"only {total_size:,} according to dataset metadata"
        )

    quotas: Dict[str, int] = {}
    remainders: List[Tuple[int, int, str]] = []
    allocated = 0
    for position, (split, size) in enumerate(ordered_sizes):
        numerator = sample_count * size
        quota, remainder = divmod(numerator, total_size)
        quotas[split] = quota
        allocated += quota
        # Sorting by the negative remainder implements descending order.  The
        # original split order deterministically breaks exact ties.
        remainders.append((-remainder, position, split))

    for _, _, split in sorted(remainders)[: sample_count - allocated]:
        quotas[split] += 1

    return quotas


def derive_split_seed(seed: int, split: str) -> int:
    """Derive a stable uint32 seed without relying on Python's salted hash."""

    digest = hashlib.sha256(f"{seed}\0{split}".encode("utf-8")).digest()
    return int.from_bytes(digest[:4], byteorder="big", signed=False)


def reservoir_sample_indices(total_count: int, sample_count: int, seed: int) -> List[int]:
    """Run the same Algorithm-R decisions as the local raw-record sampler.

    Only integer indices are retained, so a three-million-record sample needs
    memory for three million Python integers rather than three million complete
    examples.  With the same record order, total count, and seed, the selected
    subset matches ``Dataset._reservoir_sample_raw_records``.
    """

    if total_count <= 0:
        raise ValueError("total_count must be positive")
    if sample_count <= 0 or sample_count > total_count:
        raise ValueError("sample_count must be in [1, total_count]")
    reservoir = list(range(sample_count))
    rng = random.Random(seed)
    for record_index in range(sample_count, total_count):
        replace_index = rng.randrange(record_index + 1)
        if replace_index < sample_count:
            reservoir[replace_index] = record_index
    return reservoir


def _choose_split(
    remaining: Mapping[str, int],
    split_order: Sequence[str],
    rng: random.Random,
) -> str:
    total_remaining = sum(remaining[split] for split in split_order)
    if total_remaining <= 0:
        raise ValueError("cannot choose from exhausted split quotas")
    draw = rng.randrange(total_remaining)
    cumulative = 0
    for split in split_order:
        cumulative += remaining[split]
        if draw < cumulative:
            return split
    raise AssertionError("weighted split selection fell through")


def _validate_nemotron_record(record: Mapping[str, Any], split: str, split_index: int) -> None:
    if not isinstance(record, Mapping):
        raise ValueError(
            f'split "{split}" record {split_index} is not a JSON object: '
            f"{type(record).__name__}"
        )
    missing = [key for key in ("input", "output") if key not in record]
    if missing:
        raise ValueError(
            f'split "{split}" record {split_index} is missing required '
            f"field(s): {', '.join(missing)}"
        )


def _package_version(name: str) -> Optional[str]:
    try:
        return package_version(name)
    except PackageNotFoundError:
        return None


def _fsync_directory(path: Path) -> None:
    with suppress(OSError):
        descriptor = os.open(path, os.O_RDONLY)
        try:
            os.fsync(descriptor)
        finally:
            os.close(descriptor)


def _write_manifest(path: Path, manifest: Mapping[str, Any]) -> None:
    with path.open("wb") as handle:
        payload = (
            json.dumps(manifest, ensure_ascii=False, indent=2, sort_keys=True) + "\n"
        ).encode("utf-8")
        handle.write(payload)
        handle.flush()
        os.fsync(handle.fileno())


def _encode_record(
    record: Mapping[str, Any],
    *,
    split: str,
    split_index: int,
    validate_schema: bool,
) -> bytes:
    if validate_schema:
        _validate_nemotron_record(record, split, split_index)
    try:
        return (
            json.dumps(
                dict(record),
                ensure_ascii=False,
                separators=(",", ":"),
            )
            + "\n"
        ).encode("utf-8")
    except (TypeError, ValueError) as exc:
        raise ValueError(
            f'split "{split}" record {split_index} is not JSON serializable'
        ) from exc


def materialize_exact_index_sample(
    *,
    raw_stream_factory: RawStreamFactory,
    output_path: Path,
    manifest_path: Path,
    split_sizes: Mapping[str, int],
    sample_count: int,
    seed: int,
    source_manifest: Mapping[str, Any],
    overwrite: bool = False,
    validate_schema: bool = True,
    progress_every: int = DEFAULT_PROGRESS_EVERY,
) -> Dict[str, Any]:
    """Select uniform global indices and scan every source record exactly once.

    Algorithm R draws a statistically exact uniform subset without replacement
    and matches the local raw-record sampler's selection decisions.  The
    selected integers are sorted so that all remote records can be consumed
    sequentially with bounded memory.  A mismatch between a declared split
    size and the actual pinned stream aborts without publishing either output
    file.
    """

    output_path = output_path.expanduser().resolve()
    manifest_path = manifest_path.expanduser().resolve()
    if output_path == manifest_path:
        raise ValueError("output and manifest paths must be different")
    if sample_count <= 0:
        raise ValueError("sample_count must be positive")
    if progress_every < 0:
        raise ValueError("progress_every must be non-negative")
    if not split_sizes:
        raise ValueError("at least one split is required")
    for split, size in split_sizes.items():
        if not isinstance(size, int) or isinstance(size, bool) or size <= 0:
            raise ValueError(f'size for split "{split}" must be a positive integer')

    total_source_count = sum(split_sizes.values())
    if sample_count > total_source_count:
        raise ValueError(
            f"requested {sample_count:,} examples, but the selected splits contain "
            f"only {total_source_count:,} according to declared sizes"
        )
    for path in (output_path, manifest_path):
        if path.exists() and not overwrite:
            raise FileExistsError(
                f'"{path}" already exists; pass --overwrite to replace it'
            )
        path.parent.mkdir(parents=True, exist_ok=True)

    selected_indices = reservoir_sample_indices(total_source_count, sample_count, seed)
    selected_indices.sort()

    unique_suffix = f".tmp.{os.getpid()}.{uuid.uuid4().hex}"
    output_tmp = output_path.with_name(output_path.name + unique_suffix)
    manifest_tmp = manifest_path.with_name(manifest_path.name + unique_suffix)
    generation_id = uuid.uuid4().hex
    output_hash = hashlib.sha256()
    output_bytes = 0
    selected_counts = {split: 0 for split in split_sizes}
    seen_counts = {split: 0 for split in split_sizes}
    next_selected_position = 0
    global_index = 0
    started_at = time.monotonic()

    try:
        with output_tmp.open("wb") as output_handle:
            for split, expected_size in split_sizes.items():
                stream = iter(raw_stream_factory(split))
                for split_index, record in enumerate(stream):
                    if split_index >= expected_size:
                        raise RuntimeError(
                            f'split "{split}" contains more than its declared '
                            f"{expected_size:,} records; encountered at least "
                            f"{split_index + 1:,}"
                        )
                    if (
                        next_selected_position < sample_count
                        and selected_indices[next_selected_position] == global_index
                    ):
                        encoded = _encode_record(
                            record,
                            split=split,
                            split_index=split_index,
                            validate_schema=validate_schema,
                        )
                        output_handle.write(encoded)
                        output_hash.update(encoded)
                        output_bytes += len(encoded)
                        selected_counts[split] += 1
                        next_selected_position += 1

                    seen_counts[split] += 1
                    global_index += 1
                    if progress_every and (
                        global_index % progress_every == 0
                        or global_index == total_source_count
                    ):
                        elapsed = max(time.monotonic() - started_at, 1e-9)
                        print(
                            f"scanned {global_index:,}/{total_source_count:,}; "
                            f"selected {next_selected_position:,}/{sample_count:,} "
                            f"({global_index / elapsed:,.1f} records/s)",
                            file=sys.stderr,
                            flush=True,
                        )

                if seen_counts[split] != expected_size:
                    raise RuntimeError(
                        f'split "{split}" ended after {seen_counts[split]:,} records; '
                        f"declared size is {expected_size:,}"
                    )

            if global_index != total_source_count:
                raise AssertionError(
                    f"scanned {global_index} records, expected {total_source_count}"
                )
            if next_selected_position != sample_count:
                raise AssertionError(
                    f"wrote {next_selected_position} selected records, expected {sample_count}"
                )
            output_handle.flush()
            os.fsync(output_handle.fileno())

        elapsed_seconds = time.monotonic() - started_at
        manifest: Dict[str, Any] = {
            "schema_version": 1,
            "complete": True,
            "generation_id": generation_id,
            "created_at_utc": datetime.now(timezone.utc).isoformat(),
            "source": dict(source_manifest),
            "sampling": {
                "method": "exact_algorithm_r_global_indices",
                "approximate": False,
                "sample_count": sample_count,
                "seed": seed,
                "global_split_order": list(split_sizes),
                "declared_split_sizes": dict(split_sizes),
                "seen_split_counts": seen_counts,
                "selected_split_counts": selected_counts,
                "index_order_in_output": "ascending_global_source_index",
                "matches_local_record_reservoir_subset_when_order_matches": True,
            },
            "output": {
                "path": str(output_path),
                "format": "jsonl",
                "record_count": sample_count,
                "split_record_counts": selected_counts,
                "byte_count": output_bytes,
                "sha256": output_hash.hexdigest(),
            },
            "runtime": {
                "elapsed_seconds": elapsed_seconds,
                "python": sys.version.split()[0],
                "datasets": _package_version("datasets"),
                "huggingface_hub": _package_version("huggingface_hub"),
            },
        }
        _write_manifest(manifest_tmp, manifest)
        os.replace(output_tmp, output_path)
        _fsync_directory(output_path.parent)
        os.replace(manifest_tmp, manifest_path)
        _fsync_directory(manifest_path.parent)
        return manifest
    finally:
        # This is the only potentially large in-memory object.  Drop it before
        # cleanup so long-running launchers can reclaim memory immediately.
        del selected_indices
        with suppress(FileNotFoundError):
            output_tmp.unlink()
        with suppress(FileNotFoundError):
            manifest_tmp.unlink()


def materialize_streaming_sample(
    *,
    stream_factory: StreamFactory,
    output_path: Path,
    manifest_path: Path,
    split_sizes: Mapping[str, int],
    quotas: Mapping[str, int],
    seed: int,
    shuffle_buffer_size: int,
    source_manifest: Mapping[str, Any],
    overwrite: bool = False,
    validate_schema: bool = True,
    progress_every: int = DEFAULT_PROGRESS_EVERY,
) -> Dict[str, Any]:
    """Write a fixed-size sample and its completion manifest atomically.

    Each split owns an independent streaming shuffle buffer.  A deterministic
    weighted scheduler interleaves the exact split quotas in the output file.
    The manifest is committed last and acts as the completion marker.
    """

    output_path = output_path.expanduser().resolve()
    manifest_path = manifest_path.expanduser().resolve()
    if output_path == manifest_path:
        raise ValueError("output and manifest paths must be different")
    if shuffle_buffer_size <= 0:
        raise ValueError("shuffle_buffer_size must be positive")
    if progress_every < 0:
        raise ValueError("progress_every must be non-negative")
    if set(split_sizes) != set(quotas):
        raise ValueError("split_sizes and quotas must contain the same splits")
    if any(quota < 0 for quota in quotas.values()):
        raise ValueError("split quotas must be non-negative")
    if any(quotas[split] > split_sizes[split] for split in quotas):
        raise ValueError("a split quota cannot exceed its source split size")

    for path in (output_path, manifest_path):
        if path.exists() and not overwrite:
            raise FileExistsError(
                f'"{path}" already exists; pass --overwrite to replace it'
            )
        path.parent.mkdir(parents=True, exist_ok=True)

    split_order = list(split_sizes)
    split_seeds = {
        split: derive_split_seed(seed, split) for split in split_order
    }
    iterators: Dict[str, Iterator[Mapping[str, Any]]] = {}
    for split in split_order:
        if quotas[split] > 0:
            iterators[split] = iter(
                stream_factory(split, split_seeds[split], shuffle_buffer_size)
            )

    unique_suffix = f".tmp.{os.getpid()}.{uuid.uuid4().hex}"
    output_tmp = output_path.with_name(output_path.name + unique_suffix)
    manifest_tmp = manifest_path.with_name(manifest_path.name + unique_suffix)
    generation_id = uuid.uuid4().hex
    counts = {split: 0 for split in split_order}
    remaining = dict(quotas)
    target_count = sum(quotas.values())
    scheduler_rng = random.Random(seed)
    output_hash = hashlib.sha256()
    output_bytes = 0
    started_at = time.monotonic()

    try:
        with output_tmp.open("wb") as output_handle:
            for output_index in range(target_count):
                split = _choose_split(remaining, split_order, scheduler_rng)
                try:
                    record = next(iterators[split])
                except StopIteration as exc:
                    raise RuntimeError(
                        f'split "{split}" ended after {counts[split]:,} sampled '
                        f"records; its metadata-based quota is {quotas[split]:,}. "
                        "Retry with corrected --split-size values."
                    ) from exc

                split_index = counts[split]
                encoded = _encode_record(
                    record,
                    split=split,
                    split_index=split_index,
                    validate_schema=validate_schema,
                )

                output_handle.write(encoded)
                output_hash.update(encoded)
                output_bytes += len(encoded)
                counts[split] += 1
                remaining[split] -= 1

                completed = output_index + 1
                if progress_every and (
                    completed % progress_every == 0 or completed == target_count
                ):
                    elapsed = max(time.monotonic() - started_at, 1e-9)
                    print(
                        f"sampled {completed:,}/{target_count:,} records "
                        f"({completed / elapsed:,.1f} records/s)",
                        file=sys.stderr,
                        flush=True,
                    )

            output_handle.flush()
            os.fsync(output_handle.fileno())

        if counts != dict(quotas):
            raise AssertionError(f"written split counts {counts} do not match quotas {quotas}")

        elapsed_seconds = time.monotonic() - started_at
        manifest: Dict[str, Any] = {
            "schema_version": 1,
            "complete": True,
            "generation_id": generation_id,
            "created_at_utc": datetime.now(timezone.utc).isoformat(),
            "source": dict(source_manifest),
            "sampling": {
                "method": "split_proportional_streaming_buffer_shuffle",
                "approximate": True,
                "sample_count": target_count,
                "seed": seed,
                "shuffle_buffer_size_per_split": shuffle_buffer_size,
                "output_interleave": "weighted_by_remaining_quota",
                "split_sizes": dict(split_sizes),
                "split_quotas": dict(quotas),
                "split_shuffle_seeds": split_seeds,
                "seen_split_counts": counts,
                "seen_count_semantics": "records yielded by shuffled streams",
            },
            "output": {
                "path": str(output_path),
                "format": "jsonl",
                "record_count": target_count,
                "split_record_counts": counts,
                "byte_count": output_bytes,
                "sha256": output_hash.hexdigest(),
            },
            "runtime": {
                "elapsed_seconds": elapsed_seconds,
                "python": sys.version.split()[0],
                "datasets": _package_version("datasets"),
                "huggingface_hub": _package_version("huggingface_hub"),
            },
        }
        _write_manifest(manifest_tmp, manifest)

        # The manifest is the completion marker, so publish it only after the
        # fully flushed JSONL has been moved into place.
        os.replace(output_tmp, output_path)
        _fsync_directory(output_path.parent)
        os.replace(manifest_tmp, manifest_path)
        _fsync_directory(manifest_path.parent)
        return manifest
    finally:
        with suppress(FileNotFoundError):
            output_tmp.unlink()
        with suppress(FileNotFoundError):
            manifest_tmp.unlink()


def _load_huggingface_source(
    *,
    repository: str,
    config: str,
    requested_revision: str,
    token: Optional[str],
    cache_dir: Optional[str],
    load_config_info: bool,
) -> Tuple[str, Optional[Any], Callable[..., Any]]:
    try:
        from datasets import load_dataset, load_dataset_builder
        from huggingface_hub import HfApi
    except ImportError as exc:
        raise RuntimeError(
            "This command requires `datasets` and `huggingface_hub`. Install "
            "the project requirements before running it."
        ) from exc

    dataset_info = HfApi(token=token).dataset_info(
        repo_id=repository,
        revision=requested_revision,
    )
    resolved_revision = dataset_info.sha or requested_revision
    config_info = None
    if load_config_info:
        builder = load_dataset_builder(
            repository,
            name=config,
            revision=resolved_revision,
            token=token,
            cache_dir=cache_dir,
        )
        config_info = builder.info
    return resolved_revision, config_info, load_dataset


def _metadata_split_sizes(config_info: Any) -> Dict[str, int]:
    result: Dict[str, int] = {}
    splits = getattr(config_info, "splits", None)
    if not splits:
        return result
    for split, split_info in splits.items():
        count = getattr(split_info, "num_examples", None)
        if isinstance(count, int) and not isinstance(count, bool) and count > 0:
            result[str(split)] = count
    return result


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Materialize a local NVIDIA Llama-Nemotron SFT JSONL using either "
            "an exact full-stream Algorithm-R sample or an approximate early-"
            "stopping buffer-shuffle sample."
        ),
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--output", type=Path, required=True, help="output JSONL path")
    parser.add_argument(
        "--manifest",
        type=Path,
        help="manifest path (default: OUTPUT.manifest.json)",
    )
    parser.add_argument("--repository", default=DEFAULT_REPOSITORY)
    parser.add_argument("--config", default=DEFAULT_CONFIG)
    parser.add_argument(
        "--revision",
        default=DEFAULT_REVISION,
        help="branch, tag, or commit; the resolved commit is pinned and recorded",
    )
    parser.add_argument(
        "--splits",
        type=_parse_splits,
        help="comma-separated split names (default: all splits in the SFT config)",
    )
    parser.add_argument(
        "--split-size",
        action="append",
        default=[],
        metavar="SPLIT=COUNT",
        help="override missing/incorrect metadata; may be repeated",
    )
    parser.add_argument(
        "--num-samples", type=_positive_integer, default=DEFAULT_SAMPLE_COUNT
    )
    parser.add_argument(
        "--sampling-method",
        choices=("exact_index", "fast_buffer"),
        default="exact_index",
        help=(
            "exact_index scans the complete pinned stream and matches Algorithm-R "
            "reservoir selection; fast_buffer stops early but is approximate"
        ),
    )
    parser.add_argument("--seed", type=_nonnegative_integer, default=DEFAULT_SEED)
    parser.add_argument(
        "--shuffle-buffer-size",
        type=_positive_integer,
        default=DEFAULT_SHUFFLE_BUFFER_SIZE,
        help="buffer size for each concurrently streamed split in fast_buffer mode",
    )
    parser.add_argument(
        "--cache-dir",
        help="Hugging Face metadata/streaming cache directory",
    )
    parser.add_argument(
        "--token",
        help="optional Hugging Face token (prefer the HF_TOKEN environment variable)",
    )
    parser.add_argument(
        "--progress-every",
        type=_nonnegative_integer,
        default=DEFAULT_PROGRESS_EVERY,
        help="print progress every N records; 0 disables progress",
    )
    parser.add_argument(
        "--no-validate-schema",
        action="store_true",
        help="do not require input/output fields on every source record",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="resolve the revision and print split quotas without streaming records",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="replace an existing output and manifest",
    )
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

    try:
        size_overrides = parse_split_size_overrides(args.split_size)
        fixed_source_requested = (
            args.repository == DEFAULT_REPOSITORY
            and args.config == DEFAULT_CONFIG
            and args.revision == DEFAULT_REVISION
        )
        needs_config_info = not fixed_source_requested
        resolved_revision, config_info, load_dataset = _load_huggingface_source(
            repository=args.repository,
            config=args.config,
            requested_revision=args.revision,
            token=args.token,
            cache_dir=args.cache_dir,
            load_config_info=needs_config_info,
        )
        fixed_source = (
            args.repository == DEFAULT_REPOSITORY
            and args.config == DEFAULT_CONFIG
            and resolved_revision == DEFAULT_REVISION
        )
        metadata_sizes = _metadata_split_sizes(config_info)
        selected_splits = args.splits or (
            list(DEFAULT_SPLIT_SIZES) if fixed_source else list(metadata_sizes)
        )
        if not selected_splits:
            raise ValueError(
                "the dataset config did not report split sizes; pass --splits and "
                "one --split-size SPLIT=COUNT for every selected split"
            )
        unknown_overrides = sorted(set(size_overrides) - set(selected_splits))
        if unknown_overrides:
            raise ValueError(
                "--split-size specified unselected split(s): "
                + ", ".join(unknown_overrides)
            )

        split_sizes: Dict[str, int] = {}
        split_size_sources: Dict[str, str] = {}
        missing_sizes: List[str] = []
        for split in selected_splits:
            if split in size_overrides:
                size = size_overrides[split]
                size_source = "cli_override"
            elif fixed_source and split in DEFAULT_SPLIT_SIZES:
                size = DEFAULT_SPLIT_SIZES[split]
                size_source = "nvidia_dataset_card_pinned_revision"
            else:
                size = metadata_sizes.get(split)
                size_source = "huggingface_builder_metadata"
            if size is None:
                missing_sizes.append(split)
            else:
                split_sizes[split] = size
                split_size_sources[split] = size_source
        if missing_sizes:
            raise ValueError(
                "no positive num_examples metadata for split(s): "
                + ", ".join(missing_sizes)
                + "; provide --split-size SPLIT=COUNT"
            )

        source_manifest = {
            "repository": args.repository,
            "config": args.config,
            "requested_revision": args.revision,
            "resolved_revision": resolved_revision,
            "selected_splits": selected_splits,
            "split_size_sources": split_size_sources,
        }
        expected_rounded_split_counts = apportion_samples(
            split_sizes,
            args.num_samples,
        )
        print(
            json.dumps(
                {
                    "source": source_manifest,
                    "sampling_method": args.sampling_method,
                    "split_sizes": split_sizes,
                    (
                        "fast_buffer_split_quotas"
                        if args.sampling_method == "fast_buffer"
                        else "exact_index_proportional_expectation_rounded"
                    ): expected_rounded_split_counts,
                },
                ensure_ascii=False,
                indent=2,
            )
        )
        if args.dry_run:
            return 0

        def raw_stream_factory(split: str):
            stream = load_dataset(
                args.repository,
                args.config,
                split=split,
                streaming=True,
                revision=resolved_revision,
                token=args.token,
                cache_dir=args.cache_dir,
            )
            return iter(stream)

        def stream_factory(split: str, split_seed: int, buffer_size: int):
            stream = load_dataset(
                args.repository,
                args.config,
                split=split,
                streaming=True,
                revision=resolved_revision,
                token=args.token,
                cache_dir=args.cache_dir,
            )
            return iter(stream.shuffle(seed=split_seed, buffer_size=buffer_size))

        if args.sampling_method == "exact_index":
            manifest = materialize_exact_index_sample(
                raw_stream_factory=raw_stream_factory,
                output_path=output_path,
                manifest_path=manifest_path,
                split_sizes=split_sizes,
                sample_count=args.num_samples,
                seed=args.seed,
                source_manifest=source_manifest,
                overwrite=args.overwrite,
                validate_schema=not args.no_validate_schema,
                progress_every=args.progress_every,
            )
        else:
            manifest = materialize_streaming_sample(
                stream_factory=stream_factory,
                output_path=output_path,
                manifest_path=manifest_path,
                split_sizes=split_sizes,
                quotas=expected_rounded_split_counts,
                seed=args.seed,
                shuffle_buffer_size=args.shuffle_buffer_size,
                source_manifest=source_manifest,
                overwrite=args.overwrite,
                validate_schema=not args.no_validate_schema,
                progress_every=args.progress_every,
            )
        print(
            f"Wrote {manifest['output']['record_count']:,} records to {output_path}",
            file=sys.stderr,
        )
        print(f"Manifest: {manifest_path}", file=sys.stderr)
        return 0
    except (FileExistsError, RuntimeError, ValueError, OSError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())

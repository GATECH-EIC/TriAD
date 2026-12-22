#!/usr/bin/env python3
"""Download a packed training dataset from the Hub and write it in the layout the trainer loads.

    python data/scripts/fetch_packed.py data/triad_packed

The output directory (datasets.save_to_disk + fast_dllm_preprocessed_manifest.json + _SUCCESS) is passed to
training as STAGE1_DATA. Stage-2 data is built locally (docs/TRAINING.md, section 3).  The trainer re-checks the manifest against its own tokenizer and
preprocessing settings, so a mismatched base model fails at start-up instead of training on wrong token IDs.
"""
import argparse, hashlib, json
from pathlib import Path

from datasets import load_dataset

REPO = "GaTech-EIC/Qwen3-8B-TriAD-Dataset-Packed-2048"
MANIFESTS = Path(__file__).resolve().parents[1] / "manifests"


def canonical(value):
    return (json.dumps(value, ensure_ascii=False, sort_keys=True, indent=2) + "\n").encode()


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("output_dir", type=Path)
    p.add_argument("--repo", default=REPO)
    p.add_argument("--revision")
    p.add_argument("--num-proc", type=int, default=8)
    a = p.parse_args()
    if a.output_dir.exists():
        raise SystemExit(f"refusing to overwrite {a.output_dir}")
    manifest = json.loads((MANIFESTS / "packed.json").read_text())
    ds = load_dataset(a.repo, split="train", revision=a.revision, num_proc=a.num_proc)
    ds = ds.select_columns(manifest["dataset"]["columns"])
    if ds.num_rows != manifest["dataset"]["num_rows"]:
        raise SystemExit(f"row count {ds.num_rows} != {manifest['dataset']['num_rows']}")
    tmp = a.output_dir.with_name(f".{a.output_dir.name}.tmp")
    ds.save_to_disk(str(tmp))
    payload = canonical(manifest)
    (tmp / "fast_dllm_preprocessed_manifest.json").write_bytes(payload)
    (tmp / "_SUCCESS").write_bytes(canonical({"artifact_type": manifest["artifact_type"],
                                              "format_version": manifest["format_version"],
                                              "manifest_sha256": hashlib.sha256(payload).hexdigest()}))
    tmp.rename(a.output_dir)
    print(f"wrote {a.output_dir} ({ds.num_rows:,} sequences of {manifest['dataset']['sequence_length']} tokens)")


if __name__ == "__main__":
    main()

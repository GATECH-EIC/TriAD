#!/usr/bin/env python3
"""Dump evaluation questions to JSONL for the exporters' ``--decontaminate-file``.

The training prompt pools (Nemotron, AM-Qwen3-Distilled) are scraped from
public math/code corpora, so benchmark questions can leak in.  This writes one
``<task>_test.jsonl`` per requested task, each line ``{"task": ..., "question": ...}``,
using the same Hugging Face datasets lm-eval loads for those tasks.

    python train_scripts/dump_eval_questions.py --tasks gsm8k,math --output-dir /path/eval_questions

Tasks: gsm8k (test), math (EleutherAI/hendrycks_math, all 7 subjects, test),
ifeval (google/IFEval prompts), humaneval (openai_humaneval prompts),
mbpp (google-research-datasets/mbpp test).  Existing files are reused unless
``--overwrite`` is given.
"""

import argparse
import json
from pathlib import Path
import sys
from typing import Dict, List


PRESETS: Dict[str, Dict[str, object]] = {
    "gsm8k": {"path": "openai/gsm8k", "names": ["main"], "split": "test", "field": "question"},
    "math": {
        "path": "EleutherAI/hendrycks_math",
        "names": [
            "algebra",
            "counting_and_probability",
            "geometry",
            "intermediate_algebra",
            "number_theory",
            "prealgebra",
            "precalculus",
        ],
        "split": "test",
        "field": "problem",
    },
    "ifeval": {"path": "google/IFEval", "names": [None], "split": "train", "field": "prompt"},
    "humaneval": {"path": "openai/openai_humaneval", "names": [None], "split": "test", "field": "prompt"},
    "mbpp": {"path": "google-research-datasets/mbpp", "names": ["full"], "split": "test", "field": "text"},
}


def parse_tasks(value: str) -> List[str]:
    tasks = [part.strip().lower() for part in value.split(",") if part.strip()]
    unknown = sorted(set(tasks) - set(PRESETS))
    if unknown:
        raise argparse.ArgumentTypeError(
            f"unknown task(s) {', '.join(unknown)}; choose from {', '.join(sorted(PRESETS))}"
        )
    if not tasks:
        raise argparse.ArgumentTypeError("at least one task is required")
    return tasks


def dump_task(task: str, output_dir: Path, *, overwrite: bool, local_files_only: bool) -> Path:
    from datasets import load_dataset

    preset = PRESETS[task]
    output = output_dir / f"{task}_test.jsonl"
    if output.exists() and not overwrite:
        print(f"{task}: reusing {output}", file=sys.stderr)
        return output
    questions: List[str] = []
    for name in preset["names"]:  # type: ignore[index]
        kwargs = {"split": preset["split"]}
        if local_files_only:
            kwargs["download_mode"] = "reuse_dataset_if_exists"
        dataset = load_dataset(preset["path"], name, **kwargs) if name else load_dataset(preset["path"], **kwargs)
        field = preset["field"]
        for row in dataset:
            text = row.get(field)  # type: ignore[union-attr]
            if isinstance(text, str) and text.strip():
                questions.append(text)
    if not questions:
        raise RuntimeError(f"{task}: no questions were loaded")
    tmp = output.with_name(output.name + ".tmp")
    with tmp.open("w", encoding="utf-8") as handle:
        for text in questions:
            handle.write(json.dumps({"task": task, "question": text}, ensure_ascii=False) + "\n")
    tmp.replace(output)
    print(f"{task}: wrote {len(questions):,} questions to {output}", file=sys.stderr)
    return output


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--tasks", type=parse_tasks, default=parse_tasks("gsm8k,math"))
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--local-files-only", action="store_true", help="reuse the local datasets cache only")
    args = parser.parse_args(argv)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    written = []
    try:
        for task in args.tasks:
            written.append(dump_task(task, args.output_dir, overwrite=args.overwrite, local_files_only=args.local_files_only))
    except Exception as exc:  # datasets raises many exception types; report and fail
        print(f"error: {exc}", file=sys.stderr)
        return 2
    # machine-readable list for shell callers
    print(":".join(str(path) for path in written))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

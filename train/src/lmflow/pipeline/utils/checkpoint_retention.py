"""Keep old AR-history adapters while retaining two complete resume checkpoints."""
import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import re


def plan_cleanup(output_dir, keep=2, world_size=4):
    if keep < 2:
        raise ValueError("Keep at least two complete resume checkpoints")
    root = Path(output_dir).resolve(strict=True)
    setup = json.loads((root / "draft_setup.json").read_text())
    if not setup["model_config"].get("draft_kv_reuse_training"):
        raise ValueError("Only AR-history training directories are supported")
    complete = []
    all_steps = []
    for path in root.glob("checkpoint-*"):
        match = re.fullmatch(r"checkpoint-(\d+)", path.name)
        if not match:
            continue
        if path.is_symlink() or not path.is_dir():
            raise ValueError(f"Refusing non-directory/symlink checkpoint: {path}")
        step = int(match[1])
        all_steps.append(step)
        if (path / ".dflash_in_progress").exists():
            continue
        required = [path / n for n in (
            "adapter_model.safetensors", "adapter_config.json",
            "trainer_state.json", "draft_training_config.json")]
        if any(p.is_symlink() for p in required):
            raise ValueError(f"Refusing linked checkpoint metadata: {path}")
        if not all(p.is_file() and p.stat().st_size for p in required):
            continue
        state = json.loads((path / "trainer_state.json").read_text())
        metadata = json.loads((path / "draft_training_config.json").read_text())
        if state.get("global_step") != step or not metadata.get("draft_kv_reuse_training"):
            raise ValueError(f"Unexpected checkpoint metadata: {path}")
        complete.append((step, path))
    complete.sort()
    protected = [step for step, _ in complete[-keep:]]
    report = {"root": str(root), "protected_steps": protected,
              "all_directory_steps": sorted(all_steps), "checkpoints": [], "bytes": 0}
    if len(complete) <= keep:
        return report
    # Do not discard any state unless both fallback checkpoints have every
    # DeepSpeed optimizer shard, model state, scheduler, and per-rank RNG state.
    for step, path in complete[-keep:]:
        states = path / f"global_step{step}"
        expected = [states / "mp_rank_00_model_states.pt", path / "scheduler.pt"]
        expected += [states / f"bf16_zero_pp_rank_{rank}_mp_rank_00_optim_states.pt"
                     for rank in range(world_size)]
        expected += [path / f"rng_state_{rank}.pth" for rank in range(world_size)]
        if states.is_symlink() or any(p.is_symlink() or not p.is_file() or not p.stat().st_size for p in expected):
            raise ValueError(f"Protected checkpoint is not fully resumable: {path}")
    for step, path in complete[:-keep]:
        candidates = []
        states = path / f"global_step{step}"
        if states.exists() or states.is_symlink():
            if states.is_symlink() or not states.is_dir():
                raise ValueError(f"Refusing unexpected DeepSpeed state path: {states}")
            for p in states.iterdir():
                if p.is_symlink() or not p.is_file() or not re.fullmatch(
                        r"(?:bf16_zero_pp_rank_\d+_mp_rank_\d+_optim_states|mp_rank_\d+_model_states)\.pt", p.name):
                    raise ValueError(f"Refusing unexpected state file: {p}")
                candidates.append(p)
        for p in path.iterdir():
            if p.name in {"optimizer.pt", "scheduler.pt", "scaler.pt", "latest", "zero_to_fp32.py"} or re.fullmatch(r"rng_state(?:_\d+)?\.pth", p.name):
                if p.is_symlink() or not p.is_file():
                    raise ValueError(f"Refusing unexpected auxiliary state: {p}")
                candidates.append(p)
        if candidates:
            files = [{"path": str(p.relative_to(root)), "bytes": p.stat().st_size}
                     for p in sorted(candidates)]
            size = sum(p["bytes"] for p in files)
            report["checkpoints"].append({"step": step, "files": files, "bytes": size})
            report["bytes"] += size
    return report


def prune_resume_states(output_dir, keep=2, world_size=4, apply=False):
    report = plan_cleanup(output_dir, keep, world_size)
    if not apply:
        return report
    root = Path(report["root"])
    # Check every target before unlinking anything. Never follow symlinks.
    for entry in report["checkpoints"]:
        for item in entry["files"]:
            p = root / item["path"]
            if p.is_symlink() or any(q.is_symlink() for q in p.parents if q != root and root in q.parents):
                raise ValueError(f"State path changed to a symlink: {p}")
            if p.stat().st_size != item["bytes"]:
                raise ValueError(f"State file changed after planning: {p}")
    for entry in report["checkpoints"]:
        for item in entry["files"]:
            (root / item["path"]).unlink()
        path = root / f"checkpoint-{entry['step']}"
        states = path / f"global_step{entry['step']}"
        if states.exists():
            states.rmdir()
        marker = {"inference_only": True, "pruned_utc": datetime.now(timezone.utc).isoformat(),
                  "removed_bytes": entry["bytes"], "removed_files": [p["path"] for p in entry["files"]],
                  "note": "Adapter, tokenizer, draft config and trainer metadata retained; full-state resume is unavailable."}
        (path / "inference_only.json").write_text(json.dumps(marker, indent=2) + "\n")
    if report["checkpoints"]:
        with (root / "checkpoint_retention.jsonl").open("a") as handle:
            handle.write(json.dumps({"utc": datetime.now(timezone.utc).isoformat(), **report}) + "\n")
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output_dir")
    parser.add_argument("--keep", type=int, default=2)
    parser.add_argument("--world-size", type=int, default=4)
    parser.add_argument("--apply", action="store_true")
    args = parser.parse_args()
    print(json.dumps(prune_resume_states(args.output_dir, args.keep, args.world_size, args.apply), indent=2))

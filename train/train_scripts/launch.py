"""Prepare and train the TriAD draft (stage 1: CE, stage 2: NLD) on top of run.sh.

This launcher writes the draft recipe into a runtime copy of the base model config. Preparation
only copies small runtime/tokenizer files and symlinks frozen weight shards.
By default a fresh LoRA adapter is initialized on the pretrained AR base;
loading a trained adapter requires explicit warm_start mode.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile


ROOT = Path(__file__).resolve().parents[1]
CODE = ROOT / "train_scripts/Fast_dLLM_v2_QwenDense"
_OFF = ("", "0")
REMOVED_SETTINGS = {
    "CORRUPT_AR": _OFF, "DRAFT_BONUS_DEEP_AR": _OFF, "DRAFT_BONUS_LORA_PATH": _OFF,
    "DRAFT_BONUS_LORA_ROWS": ("", "1"), "DRAFT_BONUS_PREV_INJECT": _OFF,
    "DRAFT_BONUS_PREV_GATE_SCALE": ("", "1"), "DRAFT_BONUS_REJECT_INJECT": _OFF,
    "DRAFT_PROGRESSIVE_DROP_STEPS": _OFF, "DRAFT_GAP_LINEAR": _OFF,
    "DRAFT_GAP_ATTENTION": _OFF, "DRAFT_GAP_PARALLEL_LAYER": _OFF,
}


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def write_json(path, value):
    path = Path(path)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    temporary.replace(path)


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def require_setting(env, name, value):
    if name in env and env[name] != value:
        raise ValueError(f"This recipe requires {name}={value}; got {env[name]!r}")
    env[name] = value


def adapter_exists(path):
    return (path / "adapter_config.json").is_file() and any(
        (path / name).is_file() for name in ("adapter_model.safetensors", "adapter_model.bin")
    )


def completed_steps(output):
    """Read progress only from saved adapters with a completed Trainer state."""
    if os.environ.get("DFLASH_MANAGED") == "1":
        # The supervisor validates every ZeRO/RNG shard. An incomplete newer
        # checkpoint or a stale final adapter must not override that selection.
        checkpoint = os.environ["RESUME_FROM_CHECKPOINT"]
        return 0 if checkpoint == "none" else int(read_json(Path(checkpoint) / "trainer_state.json")["global_step"])
    steps = []
    for directory in [Path(output), *Path(output).glob("checkpoint-*")]:
        state = directory / "trainer_state.json"
        if adapter_exists(directory) and state.is_file() and (directory / "draft_training_config.json").is_file():
            steps.append(int(read_json(state).get("global_step", 0)))
    return max(steps, default=0)


def training_environment(environment):
    env = dict(environment)
    if not env.get("MODEL_NAME_OR_PATH"):
        raise ValueError("Set MODEL_NAME_OR_PATH to the base model skeleton (see scripts/prepare_base.sh)")
    source = Path(env["MODEL_NAME_OR_PATH"]).resolve()
    config = read_json(source / "config.json")
    if config.get("model_type") != "Fast_dLLM_Qwen":
        raise ValueError("MODEL_NAME_OR_PATH must be the AR-initialized Fast_dLLM_Qwen skeleton")
    depths = sorted({int(x.strip()) for x in env.get("DRAFT_DEPTH_SET", "32").split(",") if x.strip()})
    layers = int(config["num_hidden_layers"])
    if not depths or any(d < 1 or d > layers for d in depths):
        raise ValueError(f"DRAFT_DEPTH_SET must contain retained depths in [1, {layers}]")
    policy = env.setdefault("DRAFT_LAYER_POLICY", "uniform")
    if policy not in ("uniform", "prefix", "uniform18_plus34", "first_tail", "first_midfront", "first_midfront_last", "first_tail_stride2", "tail_pairs", "first_tail_pairs", "first_pairs21_last"):
        raise ValueError("DRAFT_LAYER_POLICY must be uniform, prefix, uniform18_plus34, first_tail, first_midfront, first_midfront_last, first_tail_stride2, tail_pairs or first_tail_pairs")
    if policy == "uniform18_plus34" and (layers != 36 or depths != [19]):
        raise ValueError("uniform18_plus34 requires DRAFT_DEPTH_SET=19 and 36 model layers")
    env["DRAFT_DEPTH_SET"] = ",".join(map(str, depths))
    pattern = env.setdefault("DRAFT_MASK_PATTERN", "random_token")
    if pattern not in ("random_token", "dflash_anchor"):
        raise ValueError("DRAFT_MASK_PATTERN must be random_token or dflash_anchor")
    for key, value in (("DRAFT_ANCHOR_WIDTH", "16"), ("DRAFT_NUM_ANCHORS", "64")):
        if int(env.setdefault(key, value)) < 1:
            raise ValueError(f"{key} must be positive")
    # Research variants that are not part of this release; refuse them instead of ignoring them.
    for name, allowed in REMOVED_SETTINGS.items():
        if env.get(name, "") not in allowed:
            raise ValueError(f"{name} is not supported by this release; unset it")
    for name, value in {
        "MDM": "1", "USE_LORA": "1", "TRUST_REMOTE_CODE": "1",
        "DRAFT_KV_REUSE": "1", "DRAFT_WINDOW_BLOCKS": "1",
        "DRAFT_DISTILL_ALPHA": "1", "DRAFT_DISTILL_BETA": "0",
        "DRAFT_DEPTH_GRAD_DUMMY": "1", "GRADIENT_CHECKPOINTING": "1",
    }.items():
        require_setting(env, name, value)
    env.setdefault("DENSE_MODEL_FAMILY", "qwen3_8b")
    env.setdefault("BD_SIZE", str(config["bd_size"]))
    if int(env["BD_SIZE"]) != int(config["bd_size"]):
        raise ValueError("BD_SIZE must match the AR skeleton and packed dataset")
    env.setdefault("BLOCK_SIZE", "2048")
    if int(env["BLOCK_SIZE"]) % int(env["BD_SIZE"]):
        raise ValueError("BLOCK_SIZE must be divisible by BD_SIZE")
    init_mode = env.setdefault("DRAFT_INIT_MODE", "fresh")
    adapter_name = env.get("LORA_MODEL_PATH", "").strip()
    adapter = None
    if init_mode == "fresh":
        if adapter_name:
            raise ValueError("DRAFT_INIT_MODE=fresh requires an empty LORA_MODEL_PATH; unset it to initialize a new adapter")
        env["LORA_MODEL_PATH"] = ""
    elif init_mode == "warm_start":
        if not adapter_name:
            raise ValueError("DRAFT_INIT_MODE=warm_start requires an explicit LORA_MODEL_PATH")
        adapter = Path(adapter_name).resolve()
        if not adapter_exists(adapter):
            raise ValueError(f"LORA_MODEL_PATH is not a complete PEFT adapter: {adapter}")
        env["LORA_MODEL_PATH"] = str(adapter)
    else:
        raise ValueError("DRAFT_INIT_MODE must be fresh or warm_start")
    if not env.get("PREPROCESSED_DATASET_PATH"):
        raise ValueError("Set PREPROCESSED_DATASET_PATH to a packed dataset (see data/README.md)")
    dataset = Path(env["PREPROCESSED_DATASET_PATH"]).resolve()
    if not (dataset / "_SUCCESS").is_file():
        raise ValueError(f"Packed dataset is missing its _SUCCESS marker: {dataset}")
    manifest_path = dataset / "fast_dllm_preprocessed_manifest.json"
    if manifest_path.is_file():
        manifest = read_json(manifest_path)
        for key, expected in (("bd_size", int(env["BD_SIZE"])), ("block_size", int(env["BLOCK_SIZE"]))):
            if manifest["preprocessing"][key] != expected:
                raise ValueError(f"Packed dataset {key} does not match this training recipe")
        if manifest["tokenizer"]["mask_token_id"] != config["mask_token_id"]:
            raise ValueError("Packed dataset mask_token_id differs from the AR skeleton")
    env["PREPROCESSED_DATASET_PATH"] = str(dataset)
    tag = "-".join(map(str, depths)) + "_" + policy
    run_tag = f"ar_history_skip{tag}_{init_mode}"
    output = Path(env.get("OUTPUT_DIR", str(ROOT / "training_runs" / run_tag))).resolve()
    if (output == source or output in source.parents
            or (adapter is not None and (output == adapter or output in adapter.parents))):
        raise ValueError("OUTPUT_DIR must be a separate new run directory")
    env["OUTPUT_DIR"] = str(output)
    defaults = {
        "NUM_GPUS": "4", "PER_DEVICE_TRAIN_BATCH_SIZE": "4", "GRADIENT_ACCUMULATION_STEPS": "16",
        "LEARNING_RATE": "1e-4", "MAX_STEPS": "500", "WARMUP_STEPS": "50",
        "LR_SCHEDULER_TYPE": "constant_with_warmup", "SAVE_STEPS": "50",
        "SAVE_TOTAL_LIMIT": "5",
        "DEEPSPEED_CONFIG": str(ROOT / "configs/ds_config_zero2_no_offload.json"),
        "RUN_NAME": run_tag,
    }
    for key, value in defaults.items():
        env.setdefault(key, value)
    # This recipe relies on zero dummy gradients for skipped parameters.
    ds = Path(env["DEEPSPEED_CONFIG"])
    if not ds.is_absolute():
        ds = ROOT / ds
    if int(read_json(ds).get("zero_optimization", {}).get("stage", 0)) == 3:
        raise ValueError("This fixed-depth recipe supports ZeRO 0/1/2; use the supplied ZeRO-2 config")
    env["DEEPSPEED_CONFIG"] = str(ds)
    return env, source, config, depths


def prepare(environment):
    env, source, config, depths = training_environment(environment)
    output = Path(env["OUTPUT_DIR"])
    runtime = output / "base_model"
    code_hashes = {name: sha256(CODE / name) for name in ("modeling.py", "configuration.py")}
    digest = hashlib.sha256(json.dumps(code_hashes, sort_keys=True).encode()).hexdigest()
    config.update(
        draft_kv_reuse_training=True,
        draft_depth_set=depths, draft_layer_policy=env["DRAFT_LAYER_POLICY"],
        draft_mask_pattern=env["DRAFT_MASK_PATTERN"],
        draft_anchor_width=int(env["DRAFT_ANCHOR_WIDTH"]),
        draft_num_anchors=int(env["DRAFT_NUM_ANCHORS"]),
        draft_window_blocks=1, draft_distill_alpha=1.0, draft_distill_beta=0.0,
        draft_depth_grad_dummy=True, draft_runtime_digest=digest,
        draft_init_mode=env["DRAFT_INIT_MODE"],
        draft_initial_adapter=env["LORA_MODEL_PATH"] or None,
        draft_position_stats=bool(env.get("DRAFT_POSITION_LOSS_LOG", "")),
        draft_gap_parallel_attention=env.get("DRAFT_GAP_PARALLEL_ATTENTION", "0") == "1",
        draft_gap_parallel_ffn_sum=env.get("DRAFT_GAP_PARALLEL_FFN_SUM", "0") == "1",
        draft_position_loss_gamma=float(env.get("DRAFT_POSITION_LOSS_GAMMA", "0") or 0),
        # Stage-two NLD distillation (2026-10-29): LK + CE against the frozen AR teacher's argmax,
        # on the accepted prefix + first rejection; replaces the dataset-label CE.
        draft_nld_distill=env.get("DRAFT_NLD_DISTILL", "0") == "1",
        draft_nld_temperature=float(env.get("DRAFT_NLD_TEMPERATURE", "3")),
        draft_nld_top_k=int(env.get("DRAFT_NLD_TOP_K", "200")),
        draft_nld_eta=float(env.get("DRAFT_NLD_ETA", "0.5")),
        # Paper-style rollout (2026-11-08): the AR re-scores the student's own (90% sampled) drafts.
        draft_nld_rollout=env.get("DRAFT_NLD_ROLLOUT", "0") == "1",
        draft_nld_sample_prob=float(env.get("DRAFT_NLD_SAMPLE_PROB", "0.9")),
        draft_nld_draft_temperature=float(env.get("DRAFT_NLD_DRAFT_TEMPERATURE", "1")),
        draft_nld_rollout_selftest=env.get("DRAFT_NLD_ROLLOUT_SELFTEST", "0") == "1",
    )
    if config["draft_nld_rollout"] and not config["draft_nld_distill"]:
        raise ValueError("DRAFT_NLD_ROLLOUT requires DRAFT_NLD_DISTILL=1")
    if config["draft_nld_distill"] and env["DRAFT_MASK_PATTERN"] != "dflash_anchor":
        raise ValueError("DRAFT_NLD_DISTILL requires DRAFT_MASK_PATTERN=dflash_anchor")
    if config["draft_position_loss_gamma"] < 0:
        raise ValueError("DRAFT_POSITION_LOSS_GAMMA must be >= 0")
    if config["draft_position_loss_gamma"] > 0 and env["DRAFT_MASK_PATTERN"] != "dflash_anchor":
        raise ValueError("DRAFT_POSITION_LOSS_GAMMA requires DRAFT_MASK_PATTERN=dflash_anchor")
    if config["draft_gap_parallel_ffn_sum"] and not config["draft_gap_parallel_attention"]:
        raise ValueError("DRAFT_GAP_PARALLEL_FFN_SUM requires DRAFT_GAP_PARALLEL_ATTENTION=1")
    if config["draft_gap_parallel_attention"]:
        if env["DRAFT_MASK_PATTERN"] != "dflash_anchor" or len(depths) != 1:
            raise ValueError("DRAFT_GAP_PARALLEL_ATTENTION requires DRAFT_MASK_PATTERN=dflash_anchor and one draft depth")
    # Explicit registration prevents stale AutoModel mappings in old skeletons.
    config["auto_map"] = {
        "AutoConfig": "configuration.Fast_dLLM_QwenConfig",
        "AutoModel": "modeling.Fast_dLLM_QwenModel",
        "AutoModelForCausalLM": "modeling.Fast_dLLM_QwenForCausalLM",
    }
    weight_files = []
    for index_name in ("model.safetensors.index.json", "pytorch_model.bin.index.json"):
        if (source / index_name).is_file():
            weight_files = sorted(set(read_json(source / index_name)["weight_map"].values()))
            break
    if not weight_files:
        weight_files = [name for name in ("model.safetensors", "pytorch_model.bin") if (source / name).is_file()]
    if not weight_files or any(not (source / name).is_file() for name in weight_files):
        raise ValueError("AR skeleton is missing frozen base weights or indexed shards")
    if any(Path(name).name != name for name in weight_files):
        raise ValueError("Base weight shards must be files directly inside the skeleton")
    assets = {
        p.name: {"size": p.stat().st_size, "mtime_ns": p.stat().st_mtime_ns}
        for p in source.iterdir() if p.is_file()
    }
    manifest = {
        "format_version": 1, "source_model": str(source), "source_assets": assets,
        "initial_adapter": env["LORA_MODEL_PATH"], "dataset": env["PREPROCESSED_DATASET_PATH"],
        "block_size": int(env["BLOCK_SIZE"]), "model_config": config, "code_sha256": code_hashes,
    }
    setup = output / "draft_setup.json"
    if setup.exists():
        if read_json(setup) != manifest:
            raise ValueError("Run recipe/source code changed. Choose a new OUTPUT_DIR; existing run is untouched.")
        if read_json(runtime / "config.json") != config or any(
            sha256(runtime / name) != expected for name, expected in code_hashes.items()
        ):
            raise ValueError("Prepared runtime was modified; choose a new OUTPUT_DIR")
        if any((runtime / name).resolve() != (source / name).resolve() for name in weight_files):
            raise ValueError("Prepared runtime weight links no longer match the AR base")
    else:
        if runtime.exists() or adapter_exists(output) or list(output.glob("checkpoint-*")):
            raise ValueError("OUTPUT_DIR contains another model/run without matching draft_setup.json")
        output.mkdir(parents=True, exist_ok=True)
        temporary = Path(tempfile.mkdtemp(prefix=".draft-base-", dir=output))
        try:
            for path in source.iterdir():
                if not path.is_file() or path.name in ("config.json", "modeling.py", "configuration.py"):
                    continue
                if path.name in weight_files:
                    (temporary / path.name).symlink_to(path.resolve())
                else:
                    shutil.copy2(path, temporary / path.name)
            for name in code_hashes:
                shutil.copy2(CODE / name, temporary / name)
            write_json(temporary / "config.json", config)
            temporary.rename(runtime)
            write_json(setup, manifest)
        finally:
            if temporary.exists():
                shutil.rmtree(temporary)
    env["MODEL_NAME_OR_PATH"] = str(runtime)
    # Keep dynamic-module writes local to this run, without clearing shared HF caches.
    env.setdefault("HF_MODULES_CACHE", str(output / "hf_modules"))
    resume = env.get("RESUME_FROM_CHECKPOINT", "")
    if resume and resume.lower() not in ("none", "0"):
        candidates = [Path(resume)]
    elif not resume:
        candidates = sorted(
            (p for p in output.glob("checkpoint-*") if p.name[11:].isdigit()
             and adapter_exists(p) and (p / "trainer_state.json").is_file()),
            key=lambda p: int(p.name[11:]),
        )[-1:]
    else:
        candidates = []
    for checkpoint in candidates:
        metadata_file = checkpoint / "draft_training_config.json"
        if not metadata_file.is_file():
            raise ValueError("Resume checkpoint lacks draft metadata. Use LORA_MODEL_PATH with DRAFT_INIT_MODE=warm_start for warm start.")
        metadata = read_json(metadata_file)
        for key in ("num_hidden_layers", "bd_size", "draft_depth_set", "draft_layer_policy",
                    "draft_window_blocks", "draft_distill_alpha", "draft_distill_beta", "draft_runtime_digest",
                    "draft_init_mode", "draft_initial_adapter",
                    "draft_mask_pattern", "draft_anchor_width", "draft_num_anchors",
                    "draft_position_stats", "draft_gap_parallel_attention", "draft_gap_parallel_ffn_sum",
                    "draft_position_loss_gamma"):
            if metadata.get(key) != config.get(key):
                raise ValueError(f"Resume checkpoint differs from the requested recipe: {key}")
    # Runtime/code metadata and Slurm logs make this directory non-empty
    # before its first training step. We have validated its provenance above;
    # permit Trainer to write here. This flag does not delete files, and run.sh
    # still explicitly passes the latest compatible checkpoint when resuming.
    env["OVERWRITE_OUTPUT_DIR"] = "1"
    return env




def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("prepare", "train"))
    parser.add_argument("--dry-run", action="store_true", help="prepare and print the command; do not launch training/evaluation")
    args = parser.parse_args(argv)
    try:
        env = prepare(os.environ)
        # Use the same environment for deepspeed and its python3 compatibility
        # check even when this launcher was selected via an absolute PYTHON.
        env["PATH"] = str(Path(sys.executable).parent) + os.pathsep + env.get("PATH", "")
        script = ROOT / "run.sh"
        displayed = {k: v for k, v in env.items() if k != "PATH" and (k not in os.environ or os.environ[k] != v)}
        for key in ("DRAFT_DEPTH_SET", "DRAFT_LAYER_POLICY", "OUTPUT_DIR", "ADAPTER_PATH",
                    "MAX_STEPS", "LEARNING_RATE", "NUM_GPUS", "PREPROCESSED_DATASET_PATH",
                    "DRAFT_INIT_MODE", "LORA_MODEL_PATH",
                    "DRAFT_MASK_PATTERN", "DRAFT_ANCHOR_WIDTH", "DRAFT_NUM_ANCHORS"):
            if key in env:
                displayed[key] = env[key]
        print(json.dumps({"action": args.action, "python": sys.executable,
                          "command": ["bash", str(script)], "settings": displayed},
                         indent=2, sort_keys=True), flush=True)
        if args.action == "prepare" or args.dry_run:
            return 0
        if args.action == "train" and completed_steps(env["OUTPUT_DIR"]) >= int(env["MAX_STEPS"]):
            print("Requested optimizer steps are already complete; no training process launched.", flush=True)
            return 0
        return subprocess.run(["bash", str(script)], env=env, cwd=script.parent, check=False).returncode
    except (ValueError, OSError, KeyError) as error:
        parser.exit(2, f"launch: {error}\n")


if __name__ == "__main__":
    sys.exit(main())

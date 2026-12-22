#!/usr/bin/env python
# coding=utf-8
"""Verify that a saved LoRA adapter really fits (and would warm-start) a base model.

``run.sh`` forwards ``LORA_MODEL_PATH`` as ``--lora_model_path`` and the model
mixin loads it with ``PeftModel.from_pretrained(..., is_trainable=True)``.
PEFT loads adapter weights with ``strict=False``: a key namespace that does not
match the freshly injected adapter is skipped with at most a warning, and the
run silently continues from PEFT's default initialisation (``lora_B = 0``), i.e.
from scratch.  The first logged loss then looks like a cold start (~11 on the
MDM objective for Qwen3-8B) instead of the previous run's final loss.

This tool answers three questions without touching a GPU or loading the 8B
weights (the base model is built on the ``meta`` device):

1. KEYS    -- does the adapter file carry exactly the tensors PEFT expects for
              this base model + this adapter config (missing / unexpected /
              shape mismatches)?
2. WEIGHTS -- do the tensors look trained (non-zero ``lora_B``, norm copies
              that differ from the frozen base) or like a zero-init save?
3. SETUP   -- do tokenizer/mask token/bd_size agree between the adapter's
              run and the base model?

Optionally it also scans a training log for the PEFT/run.sh lines that show
whether the warm start was attempted and whether keys were reported missing.

Example (cluster):

    python train_scripts/check_lora_adapter_compat.py \
        --base_model_path /path/to/qwen3_8b_ar_fast_skeleton \
        --adapter_path /path/to/adapter \
        --train_log am_train_4gpu.log

Exit status 0 means "keys match exactly and the weights look trained"; 1 means
at least one check failed (details are printed); 2 means bad arguments.
"""

import argparse
import json
import os
import re
import sys
from typing import Any, Dict, List, Optional, Tuple


ADAPTER_CONFIG = "adapter_config.json"
ADAPTER_WEIGHTS = ("adapter_model.safetensors", "adapter_model.bin")
MASK_TOKEN = "|<MASK>|"
LOG_PATTERNS = (
    r"missing adapter keys",
    r"unexpected",
    r"mismatch",
    r"Initializing LoRA from",
    r"lora_model_path",
    r"trainable params",
    r"resuming from|Resuming from|resume_from_checkpoint",
    r"training from scratch",
)


# ---------------------------------------------------------------------------
# small torch-free helpers (unit-testable without torch)
# ---------------------------------------------------------------------------
def resolve_adapter_dir(path: str) -> Tuple[str, str]:
    """Return ``(adapter_dir, weights_file)`` or raise ``FileNotFoundError``."""

    adapter_dir = path.rstrip("/") or path
    if not os.path.isdir(adapter_dir):
        raise FileNotFoundError(f"adapter path is not a directory: {adapter_dir}")
    if not os.path.isfile(os.path.join(adapter_dir, ADAPTER_CONFIG)):
        raise FileNotFoundError(
            f"{adapter_dir} has no {ADAPTER_CONFIG}; pass the adapter root or a checkpoint-* directory"
        )
    for name in ADAPTER_WEIGHTS:
        candidate = os.path.join(adapter_dir, name)
        if os.path.isfile(candidate):
            return adapter_dir, candidate
    raise FileNotFoundError(
        f"{adapter_dir} has no adapter weights ({' or '.join(ADAPTER_WEIGHTS)})"
    )


def scan_training_log(path: str, max_lines: int = 40) -> List[str]:
    """Return log lines that reveal whether the warm start was attempted/loaded."""

    pattern = re.compile("|".join(f"(?:{p})" for p in LOG_PATTERNS), re.IGNORECASE)
    hits: List[str] = []
    with open(path, "r", encoding="utf-8", errors="replace") as handle:
        for line_no, line in enumerate(handle, 1):
            if pattern.search(line):
                hits.append(f"{line_no}: {line.rstrip()[:400]}")
                if len(hits) >= max_lines:
                    hits.append("... (more matches truncated)")
                    break
    return hits


def classify_adapter_key(key: str) -> str:
    """Bucket a saved adapter key: lora_A / lora_B / modules_to_save / other."""

    if ".lora_A." in key or key.endswith(".lora_embedding_A"):
        return "lora_A"
    if ".lora_B." in key or key.endswith(".lora_embedding_B"):
        return "lora_B"
    if ".lora_" in key:
        return "other_lora"
    return "modules_to_save"


def is_zero_init_marker(key: str) -> bool:
    """Tensors PEFT initialises to exactly zero, so they stay zero until trained.

    ``nn.Linear`` LoRA zero-initialises ``lora_B``; the ``nn.Embedding`` variant
    zero-initialises ``lora_embedding_A`` instead (``lora_embedding_B`` is drawn
    from a normal distribution).  A never-trained adapter has *all* of these at
    zero; a trained one has none of them at zero.
    """

    return ".lora_B." in key or key.endswith(".lora_embedding_A")


def base_key_for_saved_module_copy(key: str) -> Optional[str]:
    """Map ``base_model.model.<module>.weight`` (a modules_to_save copy) to the base key."""

    prefix = "base_model.model."
    if not key.startswith(prefix):
        return None
    return key[len(prefix):]


def compare_key_sets(expected: Dict[str, Tuple[int, ...]], actual: Dict[str, Tuple[int, ...]]) -> Dict[str, Any]:
    missing = sorted(k for k in expected if k not in actual)
    unexpected = sorted(k for k in actual if k not in expected)
    mismatched = sorted(
        (k, tuple(expected[k]), tuple(actual[k]))
        for k in expected
        if k in actual and tuple(expected[k]) != tuple(actual[k])
    )
    return {
        "expected": len(expected),
        "actual": len(actual),
        "missing": missing,
        "unexpected": unexpected,
        "shape_mismatch": mismatched,
        "exact": not missing and not unexpected and not mismatched,
    }


def summarize_missing(keys: List[str], limit: int = 8) -> str:
    if not keys:
        return "none"
    shown = ", ".join(keys[:limit])
    if len(keys) > limit:
        shown += f", ... (+{len(keys) - limit} more)"
    return shown


# ---------------------------------------------------------------------------
# torch / transformers / peft part
# ---------------------------------------------------------------------------
def _import_stack():
    import torch  # noqa: F401
    from accelerate import init_empty_weights
    from peft import PeftConfig, get_peft_model
    from peft.utils import get_peft_model_state_dict
    from safetensors import safe_open
    from transformers import AutoConfig, AutoModelForCausalLM

    return {
        "torch": torch,
        "init_empty_weights": init_empty_weights,
        "PeftConfig": PeftConfig,
        "get_peft_model": get_peft_model,
        "get_peft_model_state_dict": get_peft_model_state_dict,
        "safe_open": safe_open,
        "AutoConfig": AutoConfig,
        "AutoModelForCausalLM": AutoModelForCausalLM,
    }


def expected_adapter_state(base_model_path: str, adapter_dir: str, trust_remote_code: bool):
    """Build base (meta device) + adapter from the saved config; return PEFT's save-namespace state."""

    stack = _import_stack()
    config = stack["AutoConfig"].from_pretrained(base_model_path, trust_remote_code=trust_remote_code)
    with stack["init_empty_weights"]():
        base = stack["AutoModelForCausalLM"].from_config(config, trust_remote_code=trust_remote_code)
    peft_config = stack["PeftConfig"].from_pretrained(adapter_dir)
    peft_config.inference_mode = False
    try:
        model = stack["get_peft_model"](base, peft_config, low_cpu_mem_usage=True)
    except TypeError:  # older peft without low_cpu_mem_usage
        model = stack["get_peft_model"](base, peft_config)
    # The trainer saves with save_embedding_layers=False (embed_tokens/lm_head are LoRA targets).
    state = stack["get_peft_model_state_dict"](model, save_embedding_layers=False)
    return config, peft_config, model, state


def load_adapter_tensors(weights_file: str):
    stack = _import_stack()
    torch = stack["torch"]
    tensors = {}
    if weights_file.endswith(".safetensors"):
        with stack["safe_open"](weights_file, framework="pt", device="cpu") as handle:
            for key in handle.keys():
                tensors[key] = handle.get_tensor(key)
    else:
        payload = torch.load(weights_file, map_location="cpu", weights_only=True)
        tensors = dict(payload)
    return tensors


def base_weight_reader(base_model_path: str):
    """Return ``get(key) -> tensor | None`` reading straight from the base shards."""

    stack = _import_stack()
    index_path = os.path.join(base_model_path, "model.safetensors.index.json")
    single = os.path.join(base_model_path, "model.safetensors")
    weight_map: Dict[str, str] = {}
    if os.path.isfile(index_path):
        with open(index_path, "r", encoding="utf-8") as handle:
            weight_map = json.load(handle).get("weight_map", {})
    elif os.path.isfile(single):
        with stack["safe_open"](single, framework="pt", device="cpu") as handle:
            weight_map = {key: "model.safetensors" for key in handle.keys()}
    else:
        return None

    def get(key: str):
        shard = weight_map.get(key)
        if shard is None:
            return None
        with stack["safe_open"](os.path.join(base_model_path, shard), framework="pt", device="cpu") as handle:
            return handle.get_tensor(key)

    return get


def weight_statistics(tensors, base_get) -> Dict[str, Any]:
    """Decide whether the adapter looks trained or freshly initialised."""

    stats: Dict[str, Any] = {
        "zero_marker_total": 0,
        "zero_marker_zero": 0,
        "zero_marker_rms_max": 0.0,
        "lora_A_total": 0,
        "lora_B_total": 0,
        "norm_total": 0,
        "norm_identical_to_base": 0,
        "norm_unmatched_base": 0,
        "norm_max_abs_delta": 0.0,
        "other": 0,
        "dtypes": {},
    }
    for key, tensor in tensors.items():
        stats["dtypes"][str(tensor.dtype)] = stats["dtypes"].get(str(tensor.dtype), 0) + 1
        bucket = classify_adapter_key(key)
        values = tensor.detach().float()
        if is_zero_init_marker(key):
            stats["zero_marker_total"] += 1
            if values.numel() == 0 or float(values.abs().max()) == 0.0:
                stats["zero_marker_zero"] += 1
            else:
                stats["zero_marker_rms_max"] = max(
                    stats["zero_marker_rms_max"], float(values.pow(2).mean().sqrt())
                )
        if bucket == "lora_B":
            stats["lora_B_total"] += 1
        elif bucket == "lora_A":
            stats["lora_A_total"] += 1
        elif bucket == "modules_to_save":
            stats["norm_total"] += 1
            base_key = base_key_for_saved_module_copy(key)
            base_tensor = base_get(base_key) if (base_get is not None and base_key) else None
            if base_tensor is None or tuple(base_tensor.shape) != tuple(tensor.shape):
                stats["norm_unmatched_base"] += 1
                continue
            delta = float((base_tensor.float() - values).abs().max())
            stats["norm_max_abs_delta"] = max(stats["norm_max_abs_delta"], delta)
            if delta == 0.0:
                stats["norm_identical_to_base"] += 1
        else:
            stats["other"] += 1

    total, zero = stats["zero_marker_total"], stats["zero_marker_zero"]
    stats["looks_trained"] = total > 0 and zero == 0
    stats["looks_zero_init"] = total > 0 and zero == total
    compared = stats["norm_total"] - stats["norm_unmatched_base"]
    stats["norms_compared"] = compared
    stats["norms_all_identical"] = compared > 0 and stats["norm_identical_to_base"] == compared
    return stats


def setup_checks(base_model_path: str, adapter_dir: str, base_config, trust_remote_code: bool) -> Dict[str, Any]:
    """Tokenizer / mask token / bd_size agreement between adapter run and base."""

    result: Dict[str, Any] = {
        "base_mask_token_id": getattr(base_config, "mask_token_id", None),
        "base_bd_size": getattr(base_config, "bd_size", None),
        "base_vocab_size": getattr(base_config, "vocab_size", None),
    }
    try:
        from transformers import AutoTokenizer

        base_tok = AutoTokenizer.from_pretrained(base_model_path, trust_remote_code=trust_remote_code)
        if MASK_TOKEN not in base_tok.get_vocab():
            base_tok.add_special_tokens({"additional_special_tokens": [MASK_TOKEN]})
        result["base_tokenizer_len"] = len(base_tok)
        result["base_tokenizer_mask_id"] = base_tok.convert_tokens_to_ids(MASK_TOKEN)
    except Exception as exc:  # pragma: no cover - depends on files present
        result["base_tokenizer_error"] = f"{type(exc).__name__}: {exc}"

    has_adapter_tokenizer = any(
        os.path.isfile(os.path.join(adapter_dir, name))
        for name in ("tokenizer.json", "tokenizer_config.json", "vocab.json")
    )
    if has_adapter_tokenizer:
        try:
            from transformers import AutoTokenizer

            adapter_tok = AutoTokenizer.from_pretrained(adapter_dir, trust_remote_code=trust_remote_code)
            result["adapter_tokenizer_len"] = len(adapter_tok)
            result["adapter_tokenizer_mask_id"] = (
                adapter_tok.convert_tokens_to_ids(MASK_TOKEN)
                if MASK_TOKEN in adapter_tok.get_vocab()
                else None
            )
        except Exception as exc:  # pragma: no cover
            result["adapter_tokenizer_error"] = f"{type(exc).__name__}: {exc}"
    else:
        result["adapter_tokenizer_len"] = None

    a = result.get("adapter_tokenizer_mask_id")
    b = result.get("base_tokenizer_mask_id")
    result["mask_id_agree"] = (a is None) or (b is None) or (a == b)
    if result["base_mask_token_id"] is not None and b is not None:
        result["config_mask_id_agree"] = result["base_mask_token_id"] == b
    return result


def _base_shards(base_model_path: str) -> List[str]:
    index_path = os.path.join(base_model_path, "model.safetensors.index.json")
    if os.path.isfile(index_path):
        with open(index_path, "r", encoding="utf-8") as handle:
            names = sorted(set(json.load(handle).get("weight_map", {}).values()))
        return [os.path.join(base_model_path, name) for name in names]
    single = os.path.join(base_model_path, "model.safetensors")
    return [single] if os.path.isfile(single) else []


def base_provenance(
    base_model_path: str,
    weights_file: str,
    recorded_base: Optional[str],
    mask_id: Optional[int],
) -> Dict[str, Any]:
    """Was the base rebuilt after the adapter was trained, or trained on another base?

    LoRA factors and norm copies are deltas *relative to specific base weights*.
    The adapter config records the base it was trained on; if that directory
    still exists and differs from the current one, a handful of tensors is
    compared bit-for-bit (the ``|<MASK>|`` embedding/lm_head rows matter most:
    every masked position is fed that embedding).  Independently, base shards
    newer than the adapter file mean the skeleton was regenerated since the
    adapter was trained.
    """

    result: Dict[str, Any] = {
        "recorded_base": recorded_base,
        "recorded_base_exists": False,
        "same_directory": None,
        "base_newer_than_adapter": None,
        "compared": [],
        "weights_differ": None,
        "max_abs_delta": None,
        "shape_mismatch": [],
    }
    shards = _base_shards(base_model_path)
    if shards and os.path.isfile(weights_file):
        result["base_mtime"] = max(os.path.getmtime(shard) for shard in shards)
        result["adapter_mtime"] = os.path.getmtime(weights_file)
        result["base_newer_than_adapter"] = result["base_mtime"] > result["adapter_mtime"]

    if not recorded_base or not os.path.isdir(recorded_base):
        return result
    result["recorded_base_exists"] = True
    result["same_directory"] = os.path.realpath(recorded_base) == os.path.realpath(base_model_path)
    if result["same_directory"]:
        return result

    current_get = base_weight_reader(base_model_path)
    recorded_get = base_weight_reader(recorded_base)
    if current_get is None or recorded_get is None:
        return result

    probes = [
        ("model.embed_tokens.weight", mask_id),
        ("lm_head.weight", mask_id),
        ("model.norm.weight", None),
        ("model.layers.0.input_layernorm.weight", None),
        ("model.layers.0.self_attn.q_norm.weight", None),
        ("model.layers.0.self_attn.q_proj.weight", None),
    ]
    max_delta = 0.0
    differ = False
    for key, row in probes:
        current = current_get(key)
        recorded = recorded_get(key)
        if current is None or recorded is None:
            continue
        if tuple(current.shape) != tuple(recorded.shape):
            result["shape_mismatch"].append((key, tuple(recorded.shape), tuple(current.shape)))
            differ = True
            continue
        if row is not None and 0 <= row < current.shape[0]:
            current, recorded = current[row], recorded[row]
            label = f"{key}[{row}]"
        else:
            label = key
        delta = float((current.float() - recorded.float()).abs().max())
        max_delta = max(max_delta, delta)
        differ = differ or delta > 0.0
        result["compared"].append((label, delta))
    result["weights_differ"] = differ
    result["max_abs_delta"] = max_delta
    return result


def run_check(
    base_model_path: str,
    adapter_path: str,
    trust_remote_code: bool = True,
    train_log: Optional[str] = None,
) -> Dict[str, Any]:
    adapter_dir, weights_file = resolve_adapter_dir(adapter_path)
    # Read the recorded base from the raw JSON: get_peft_model() overwrites
    # peft_config.base_model_name_or_path with the model it is applied to.
    with open(os.path.join(adapter_dir, ADAPTER_CONFIG), "r", encoding="utf-8") as handle:
        recorded_base = json.load(handle).get("base_model_name_or_path")
    base_config, peft_config, _model, expected_state = expected_adapter_state(
        base_model_path, adapter_dir, trust_remote_code
    )
    expected_shapes = {k: tuple(v.shape) for k, v in expected_state.items()}
    tensors = load_adapter_tensors(weights_file)
    actual_shapes = {k: tuple(v.shape) for k, v in tensors.items()}

    keys = compare_key_sets(expected_shapes, actual_shapes)
    stats = weight_statistics(tensors, base_weight_reader(base_model_path))
    setup = setup_checks(base_model_path, adapter_dir, base_config, trust_remote_code)
    provenance = base_provenance(
        base_model_path,
        weights_file,
        recorded_base,
        setup.get("base_tokenizer_mask_id"),
    )

    target_modules = peft_config.target_modules
    if isinstance(target_modules, (set, list, tuple)):
        targets_repr = sorted(target_modules)
    else:
        targets_repr = [str(target_modules)]
    modules_to_save = list(peft_config.modules_to_save or [])
    report = {
        "adapter_dir": adapter_dir,
        "weights_file": weights_file,
        "adapter_config": {
            "peft_type": str(getattr(peft_config, "peft_type", "")),
            "r": getattr(peft_config, "r", None),
            "lora_alpha": getattr(peft_config, "lora_alpha", None),
            "base_model_name_or_path": recorded_base,
            "target_modules": targets_repr,
            "num_modules_to_save": len(modules_to_save),
        },
        "keys": keys,
        "weights": stats,
        "setup": setup,
        "base": provenance,
        "log_hits": scan_training_log(train_log) if train_log else None,
    }
    report["ok"] = bool(
        keys["exact"]
        and stats["looks_trained"]
        and setup.get("mask_id_agree", True)
        and not provenance.get("weights_differ")
    )
    return report


def print_report(report: Dict[str, Any]) -> None:
    cfg = report["adapter_config"]
    print(f"adapter:  {report['adapter_dir']}")
    print(f"weights:  {report['weights_file']}")
    print(
        f"config:   {cfg['peft_type']} r={cfg['r']} alpha={cfg['lora_alpha']} "
        f"targets={len(cfg['target_modules'])} modules_to_save={cfg['num_modules_to_save']}"
    )
    print(f"          base_model_name_or_path recorded in adapter: {cfg['base_model_name_or_path']}")
    special = [t for t in cfg["target_modules"] if "embed" in t or "lm_head" in t]
    print(f"          embedding/lm_head LoRA targets: {special or 'NONE'}")

    keys = report["keys"]
    print()
    print(f"[KEYS]    expected {keys['expected']} tensors, file has {keys['actual']}")
    print(f"          missing (expected, not in file):    {len(keys['missing'])} -> {summarize_missing(keys['missing'])}")
    print(f"          unexpected (in file, not expected): {len(keys['unexpected'])} -> {summarize_missing(keys['unexpected'])}")
    if keys["shape_mismatch"]:
        shown = "; ".join(f"{k}: expected {e} got {a}" for k, e, a in keys["shape_mismatch"][:5])
        print(f"          shape mismatches: {len(keys['shape_mismatch'])} -> {shown}")
    else:
        print("          shape mismatches: 0")
    print(f"          verdict: {'EXACT MATCH' if keys['exact'] else 'MISMATCH -- PeftModel.from_pretrained would skip these silently'}")

    w = report["weights"]
    print()
    print(f"[WEIGHTS] dtypes: {w['dtypes']}")
    print(f"          lora_A tensors: {w['lora_A_total']}, lora_B tensors: {w['lora_B_total']}")
    print(
        f"          zero-init markers (lora_B, lora_embedding_A): {w['zero_marker_total']}, "
        f"still all-zero: {w['zero_marker_zero']}, max RMS: {w['zero_marker_rms_max']:.3e}"
    )
    if w["norms_compared"]:
        print(
            f"          norm copies compared with base: {w['norms_compared']}, identical to base: "
            f"{w['norm_identical_to_base']}, max |delta|: {w['norm_max_abs_delta']:.3e}"
        )
    elif w["norm_total"]:
        print(f"          norm copies: {w['norm_total']} (base weights not found for comparison)")
    if w["looks_zero_init"]:
        verdict = "ZERO-INIT (every zero-init marker is still zero) -- this adapter never trained or was saved at step 0"
    elif w["looks_trained"]:
        verdict = "TRAINED (no zero-init marker left at zero)"
    else:
        verdict = "PARTIAL (some zero-init markers still zero) -- check missing keys above"
    print(f"          verdict: {verdict}")

    s = report["setup"]
    print()
    print(f"[SETUP]   base config: mask_token_id={s.get('base_mask_token_id')} bd_size={s.get('base_bd_size')} vocab_size={s.get('base_vocab_size')}")
    print(f"          base tokenizer: len={s.get('base_tokenizer_len')} {MASK_TOKEN} id={s.get('base_tokenizer_mask_id')}")
    if s.get("adapter_tokenizer_len") is not None:
        print(f"          adapter tokenizer: len={s.get('adapter_tokenizer_len')} {MASK_TOKEN} id={s.get('adapter_tokenizer_mask_id')}")
    else:
        print("          adapter tokenizer: not saved alongside the adapter (skipped)")
    for key in ("base_tokenizer_error", "adapter_tokenizer_error"):
        if s.get(key):
            print(f"          {key}: {s[key]}")
    print(f"          mask id agreement: {'OK' if s.get('mask_id_agree', True) else 'DIFFERENT -- trained mask embedding is at another id'}")
    if "config_mask_id_agree" in s:
        print(f"          config.mask_token_id matches tokenizer: {'OK' if s['config_mask_id_agree'] else 'NO'}")

    b = report["base"]
    print()
    print(f"[BASE]    adapter trained on (recorded): {b.get('recorded_base')}")
    if b.get("base_newer_than_adapter") is not None:
        newer = b["base_newer_than_adapter"]
        print(
            "          base shards are "
            + ("NEWER than the adapter file -- the skeleton was regenerated after this adapter was trained; "
               "deltas may no longer match" if newer else "older than the adapter file (not regenerated since)")
        )
    if not b.get("recorded_base_exists"):
        print("          recorded base directory not found on this machine; cannot compare weights")
    elif b.get("same_directory"):
        print("          recorded base is the same directory as --base_model_path")
    elif b.get("weights_differ") is None:
        print("          recorded base exists but has no safetensors to compare")
    else:
        compared = ", ".join(f"{label}: {delta:.2e}" for label, delta in b["compared"][:6])
        if b["shape_mismatch"]:
            compared += "; shape mismatches: " + ", ".join(k for k, _r, _c in b["shape_mismatch"])
        print(f"          compared with current base -> {compared}")
        print(
            "          verdict: "
            + ("DIFFERENT BASE WEIGHTS -- the adapter's deltas were learned against other weights"
               if b["weights_differ"] else "same weights on the probed tensors")
        )

    if report.get("log_hits") is not None:
        print()
        print("[LOG]     relevant lines from the training log:")
        if report["log_hits"]:
            for line in report["log_hits"]:
                print(f"          {line}")
        else:
            print("          (no warm-start / PEFT loading lines found)")

    print()
    print("RESULT:", "OK -- this adapter would warm-start cleanly" if report["ok"] else "PROBLEM -- see the failing section above")


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--base_model_path", required=True, help="AR skeleton directory passed as --model_name_or_path")
    parser.add_argument("--adapter_path", required=True, help="PEFT adapter directory (run root or checkpoint-*)")
    parser.add_argument("--trust_remote_code", type=int, default=1)
    parser.add_argument("--train_log", default=None, help="optional training log to scan for warm-start lines")
    parser.add_argument("--json_out", default=None, help="optional path to write the full report as JSON")
    args = parser.parse_args(argv)

    try:
        report = run_check(
            args.base_model_path,
            args.adapter_path,
            trust_remote_code=bool(args.trust_remote_code),
            train_log=args.train_log,
        )
    except FileNotFoundError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    except ImportError as exc:
        print(
            "error: missing dependency -- run this inside the training environment "
            f"(torch, transformers, peft, accelerate, safetensors): {exc}",
            file=sys.stderr,
        )
        return 2
    print_report(report)
    if args.json_out:
        with open(args.json_out, "w", encoding="utf-8") as handle:
            json.dump(report, handle, indent=2, default=str)
        print(f"json report: {args.json_out}")
    return 0 if report["ok"] else 1


if __name__ == "__main__":
    sys.exit(main())

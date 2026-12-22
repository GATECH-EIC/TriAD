#!/usr/bin/env python3
"""Initialize a Fast-dLLM v2 diffusion model from Qwen3 dense weights.

This script keeps the Fast-dLLM v2 custom code path while rebuilding the model
configuration from a Qwen3 dense checkpoint so the initialized Fast-dLLM model
matches the Qwen3 architecture exactly. Compared with the older Qwen2.5-style
initialization script, this version additionally:

- Copies core Qwen3 architecture fields into the Fast-dLLM config template.
- Preserves Qwen3 tokenizer assets and adds the Fast-dLLM mask token if needed.
- Detects whether the Qwen3 checkpoint uses QK-norm and validates that the
  selected Fast-dLLM custom backend can represent those parameters.
- Verifies that attention bias / QK-norm expectations did not silently drift
  during weight transplant.

The script still relies on a Fast-dLLM source repo/model for custom code and
config class definitions. That source must already implement a Qwen3-compatible
Fast-dLLM backend; otherwise the validation checks will fail with a clear error.
"""

import argparse
import gc
import json
import shutil
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import torch
from huggingface_hub import snapshot_download
from safetensors.torch import load_file as safe_load_file
from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer, GenerationConfig


# Default to the patched code copy next to this script (generation_mode
# switching + immutable-prefix cache support), matching
# init_fast_dllm_v2_from_qwen.py.  The historical default pointed at a
# model_templates/ directory that does not exist in this repository.
DEFAULT_FAST_DLLM_SOURCE = (
    Path(__file__).resolve().parent / "Fast_dLLM_v2_QwenDense"
)


FAST_DLLM_CODE_ALLOW_PATTERNS = [
    "*.py",
    "config.json",
    "generation_config.json",
]

QWEN_SOURCE_ALLOW_PATTERNS = [
    "config.json",
    "generation_config.json",
    "model*.safetensors",
    "model.safetensors.index.json",
    "pytorch_model*.bin",
    "pytorch_model.bin.index.json",
    "tokenizer*.json",
    "tokenizer.model",
    "tokenizer_config.json",
    "special_tokens_map.json",
    "added_tokens.json",
    "chat_template.jinja",
    "merges.txt",
    "vocab.json",
]

CUSTOM_CODE_FILENAMES = [
    "configuration.py",
    "modeling.py",
    "__init__.py",
]

ARCHITECTURE_FIELDS = [
    "vocab_size",
    "hidden_size",
    "intermediate_size",
    "num_hidden_layers",
    "num_attention_heads",
    "num_key_value_heads",
    "head_dim",
    "hidden_act",
    "max_position_embeddings",
    "initializer_range",
    "rms_norm_eps",
    "use_cache",
    "tie_word_embeddings",
    "attention_bias",
    "use_sliding_window",
    "sliding_window",
    "max_window_layers",
    "layer_types",
    "attention_dropout",
    "pad_token_id",
    "bos_token_id",
    "eos_token_id",
]


def get_language_config(config):
    text_config = getattr(config, "text_config", None)
    if text_config is not None and hasattr(text_config, "hidden_size"):
        return text_config
    return config


def validate_supported_qwen_source(model_name_or_path: str, qwen_config) -> None:
    language_config = get_language_config(qwen_config)
    architectures = [str(name) for name in getattr(language_config, "architectures", [])]
    architecture_blob = " ".join(architectures).lower()
    hybrid_attention_fields = (
        "linear_conv_kernel_dim",
        "linear_key_head_dim",
        "linear_value_head_dim",
        "linear_num_key_heads",
        "linear_num_value_heads",
    )
    uses_hybrid_attention = any(
        getattr(language_config, field, None) not in (None, 0)
        for field in hybrid_attention_fields
    )
    if "deltanet" in architecture_blob or uses_hybrid_attention:
        raise NotImplementedError(
            "The current Fast-dLLM v2 Qwen backend does not support official Qwen3.5-style "
            "hybrid backbones. Please use a Qwen2/Qwen3-style dense source model, or add a "
            f"dedicated Qwen3.5 backend first. Offending model: {model_name_or_path}"
        )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Initialize a Qwen3-compatible Fast-dLLM v2 diffusion model from Qwen3 dense weights."
        )
    )
    parser.add_argument(
        "--fast_dllm_source",
        default=str(DEFAULT_FAST_DLLM_SOURCE),
        help=(
            "Fast-dLLM source directory or Hugging Face repo id used for custom "
            "configuration/modeling code."
        ),
    )
    parser.add_argument(
        "--fast_dllm_revision",
        default="main",
        help="Revision for the Fast-dLLM source when a repo id is used.",
    )
    parser.add_argument(
        "--qwen_model_name_or_path",
        default="Qwen/Qwen3-4B-Base",
        help="Qwen3 dense checkpoint directory or Hugging Face repo id used for initialization.",
    )
    parser.add_argument(
        "--qwen_revision",
        default="main",
        help="Revision for the Qwen3 source when a repo id is used.",
    )
    parser.add_argument(
        "--output_dir",
        required=True,
        help="Where to save the initialized Fast-dLLM v2 model.",
    )
    parser.add_argument(
        "--cache_dir",
        default=None,
        help="Optional Hugging Face cache directory.",
    )
    parser.add_argument(
        "--token",
        default=None,
        help="Optional Hugging Face token for private/gated repos.",
    )
    parser.add_argument(
        "--torch_dtype",
        default="bfloat16",
        choices=["auto", "bfloat16", "float16", "float32"],
        help="dtype used for the initialized model before saving.",
    )
    parser.add_argument(
        "--mask_token",
        default="|<MASK>|",
        help="Mask token used by Fast-dLLM v2.",
    )
    parser.add_argument(
        "--local_files_only",
        action="store_true",
        help="Only read local files / cache and do not attempt network downloads.",
    )
    parser.add_argument(
        "--overwrite_output_dir",
        action="store_true",
        help="Overwrite output_dir if it already exists.",
    )
    return parser.parse_args()


def resolve_snapshot(
    source: str,
    revision: str,
    allow_patterns: Optional[Sequence[str]],
    cache_dir: Optional[str],
    token: Optional[str],
    local_files_only: bool,
) -> Path:
    source_path = Path(source)
    if source_path.exists():
        return source_path.resolve()

    return Path(
        snapshot_download(
            repo_id=source,
            repo_type="model",
            revision=revision,
            allow_patterns=list(allow_patterns) if allow_patterns is not None else None,
            cache_dir=cache_dir,
            token=token,
            local_files_only=local_files_only,
        )
    ).resolve()


def resolve_torch_dtype(dtype_name: str) -> Optional[torch.dtype]:
    if dtype_name == "auto":
        return None
    return getattr(torch, dtype_name)


def discover_checkpoint_files(model_dir: Path) -> List[Path]:
    index_candidates = [
        model_dir / "model.safetensors.index.json",
        model_dir / "pytorch_model.bin.index.json",
    ]
    for index_file in index_candidates:
        if index_file.exists():
            with index_file.open("r", encoding="utf-8") as f:
                index_data = json.load(f)
            weight_map = index_data.get("weight_map", {})
            shard_filenames = sorted(set(weight_map.values()))
            return [model_dir / shard_filename for shard_filename in shard_filenames]

    single_candidates = [
        model_dir / "model.safetensors",
        model_dir / "pytorch_model.bin",
    ]
    for weight_file in single_candidates:
        if weight_file.exists():
            return [weight_file]

    raise FileNotFoundError(
        f"Could not find model checkpoint files under {model_dir}. "
        "Expected safetensors or pytorch_model shards."
    )


def load_checkpoint_file(checkpoint_file: Path) -> Dict[str, torch.Tensor]:
    if checkpoint_file.suffix == ".safetensors":
        return safe_load_file(str(checkpoint_file), device="cpu")
    return torch.load(checkpoint_file, map_location="cpu")


def scan_checkpoint_for_qk_norm(checkpoint_files: Sequence[Path]) -> bool:
    has_q_norm = False
    has_k_norm = False
    for checkpoint_file in checkpoint_files:
        shard_state = load_checkpoint_file(checkpoint_file)
        for key in shard_state.keys():
            if key.endswith(".self_attn.q_norm.weight"):
                has_q_norm = True
            elif key.endswith(".self_attn.k_norm.weight"):
                has_k_norm = True
            if has_q_norm and has_k_norm:
                break
        del shard_state
        gc.collect()
        if has_q_norm and has_k_norm:
            return True
    return has_q_norm or has_k_norm


def copy_matching_weights(
    model: torch.nn.Module,
    checkpoint_files: Sequence[Path],
) -> Dict[str, List[object]]:
    model_state = model.state_dict()
    missing_keys = set(model_state.keys())
    loaded_keys: List[str] = []
    unexpected_keys: List[str] = []
    mismatched_keys: List[Dict[str, object]] = []

    for checkpoint_file in checkpoint_files:
        shard_state = load_checkpoint_file(checkpoint_file)
        for key, tensor in shard_state.items():
            if key not in model_state:
                unexpected_keys.append(key)
                continue
            if model_state[key].shape != tensor.shape:
                mismatched_keys.append(
                    {
                        "key": key,
                        "source_shape": list(tensor.shape),
                        "target_shape": list(model_state[key].shape),
                    }
                )
                continue

            model_state[key].copy_(tensor.to(dtype=model_state[key].dtype))
            missing_keys.discard(key)
            loaded_keys.append(key)

        del shard_state
        gc.collect()

    return {
        "loaded_keys": loaded_keys,
        "missing_keys": sorted(missing_keys),
        "unexpected_keys": sorted(set(unexpected_keys)),
        "mismatched_keys": mismatched_keys,
    }


def initialize_new_token_rows(
    model: torch.nn.Module,
    old_vocab_size: int,
) -> None:
    input_embeddings = model.get_input_embeddings().weight.data
    if input_embeddings.shape[0] > old_vocab_size:
        input_mean = input_embeddings[:old_vocab_size].mean(dim=0, keepdim=True)
        input_embeddings[old_vocab_size:] = input_mean

    output_embeddings = model.get_output_embeddings()
    if output_embeddings is not None:
        output_weight = output_embeddings.weight.data
        if output_weight.shape[0] > old_vocab_size:
            output_mean = output_weight[:old_vocab_size].mean(dim=0, keepdim=True)
            output_weight[old_vocab_size:] = output_mean

    if hasattr(model, "tie_weights"):
        model.tie_weights()


def copy_custom_code_files(source_dir: Path, output_dir: Path) -> None:
    for filename in CUSTOM_CODE_FILENAMES:
        src = source_dir / filename
        if src.exists():
            shutil.copy2(src, output_dir / filename)


def ensure_output_dir(path: Path, overwrite: bool) -> None:
    if path.exists():
        if any(path.iterdir()) and not overwrite:
            raise FileExistsError(
                f"Output directory {path} already exists and is not empty. "
                "Pass --overwrite_output_dir to replace it."
            )
        if overwrite:
            shutil.rmtree(path)
    path.mkdir(parents=True, exist_ok=True)


def extract_rope_kwargs(qwen_text_config) -> Tuple[float, Optional[dict]]:
    rope_theta = getattr(qwen_text_config, "rope_theta", None)
    rope_scaling = getattr(qwen_text_config, "rope_scaling", None)
    rope_parameters = getattr(qwen_text_config, "rope_parameters", None)

    if rope_scaling is None and isinstance(rope_parameters, dict):
        rope_scaling = dict(rope_parameters)
        rope_theta = rope_scaling.pop("rope_theta", rope_theta)
        if not rope_scaling:
            rope_scaling = None

    if rope_theta is None:
        rope_theta = 10000.0
    return rope_theta, rope_scaling


def copy_qwen3_architecture_into_fast_dllm_config(fast_dllm_config, qwen_text_config, qk_norm_detected: bool) -> None:
    for field in ARCHITECTURE_FIELDS:
        if hasattr(qwen_text_config, field):
            setattr(fast_dllm_config, field, getattr(qwen_text_config, field))

    rope_theta, rope_scaling = extract_rope_kwargs(qwen_text_config)
    fast_dllm_config.rope_theta = rope_theta
    fast_dllm_config.rope_scaling = rope_scaling

    fast_dllm_config.qk_norm = qk_norm_detected
    fast_dllm_config.qk_norm_eps = getattr(
        qwen_text_config,
        "qk_norm_eps",
        getattr(qwen_text_config, "rms_norm_eps", getattr(fast_dllm_config, "qk_norm_eps", 1e-6)),
    )


def validate_target_supports_qwen3_attention(model: torch.nn.Module, qk_norm_detected: bool) -> None:
    model_keys = set(model.state_dict().keys())
    if not qk_norm_detected:
        return

    has_target_q_norm = any(key.endswith(".self_attn.q_norm.weight") for key in model_keys)
    has_target_k_norm = any(key.endswith(".self_attn.k_norm.weight") for key in model_keys)
    if not (has_target_q_norm and has_target_k_norm):
        raise NotImplementedError(
            "The selected Fast-dLLM source does not expose q_norm/k_norm parameters, "
            "so it cannot faithfully initialize a Qwen3 attention stack. Please point "
            "this script at a Qwen3-compatible Fast-dLLM backend."
        )


def validate_copy_report(copy_report: Dict[str, List[object]], qwen_text_config, qk_norm_detected: bool) -> None:
    if qk_norm_detected:
        qk_related = (
            ".self_attn.q_norm.",
            ".self_attn.k_norm.",
        )
        missing_or_unexpected = [
            key
            for key in copy_report["missing_keys"] + copy_report["unexpected_keys"]
            if any(fragment in key for fragment in qk_related)
        ]
        mismatched = [
            item["key"]
            for item in copy_report["mismatched_keys"]
            if any(fragment in item["key"] for fragment in qk_related)
        ]
        if missing_or_unexpected or mismatched:
            raise ValueError(
                "Qwen3 QK-norm weights were not transplanted cleanly. "
                f"missing/unexpected={missing_or_unexpected}, mismatched={mismatched}"
            )

    if not getattr(qwen_text_config, "attention_bias", True):
        bias_suffixes = (
            ".self_attn.q_proj.bias",
            ".self_attn.k_proj.bias",
            ".self_attn.v_proj.bias",
            ".self_attn.o_proj.bias",
        )
        missing_attention_biases = [
            key for key in copy_report["missing_keys"] if key.endswith(bias_suffixes)
        ]
        if missing_attention_biases:
            raise ValueError(
                "The Fast-dLLM target instantiated attention projection biases, but the "
                "Qwen3 source checkpoint is bias-free. This indicates the selected "
                "Fast-dLLM backend is not aligned with Qwen3 attention definitions. "
                f"Missing bias keys: {missing_attention_biases[:8]}"
            )


def save_generation_config_if_available(model_dir: Path, output_dir: Path) -> None:
    try:
        generation_config = GenerationConfig.from_pretrained(model_dir)
        generation_config.save_pretrained(output_dir)
    except Exception:
        pass


def main() -> None:
    args = parse_args()
    output_dir = Path(args.output_dir).resolve()
    ensure_output_dir(output_dir, args.overwrite_output_dir)

    fast_dllm_dir = resolve_snapshot(
        source=args.fast_dllm_source,
        revision=args.fast_dllm_revision,
        allow_patterns=FAST_DLLM_CODE_ALLOW_PATTERNS,
        cache_dir=args.cache_dir,
        token=args.token,
        local_files_only=args.local_files_only,
    )
    qwen_dir = resolve_snapshot(
        source=args.qwen_model_name_or_path,
        revision=args.qwen_revision,
        allow_patterns=QWEN_SOURCE_ALLOW_PATTERNS,
        cache_dir=args.cache_dir,
        token=args.token,
        local_files_only=args.local_files_only,
    )

    dtype = resolve_torch_dtype(args.torch_dtype)
    qwen_config = AutoConfig.from_pretrained(qwen_dir, trust_remote_code=True)
    validate_supported_qwen_source(args.qwen_model_name_or_path, qwen_config)
    qwen_text_config = get_language_config(qwen_config)
    checkpoint_files = discover_checkpoint_files(qwen_dir)
    qk_norm_detected = scan_checkpoint_for_qk_norm(checkpoint_files)

    fast_dllm_config = AutoConfig.from_pretrained(fast_dllm_dir, trust_remote_code=True)
    copy_qwen3_architecture_into_fast_dllm_config(fast_dllm_config, qwen_text_config, qk_norm_detected)

    qwen_tokenizer = AutoTokenizer.from_pretrained(qwen_dir, trust_remote_code=True)
    if args.mask_token not in qwen_tokenizer.get_vocab():
        qwen_tokenizer.add_special_tokens({"additional_special_tokens": [args.mask_token]})
    mask_token_id = qwen_tokenizer.convert_tokens_to_ids(args.mask_token)
    fast_dllm_config.mask_token_id = mask_token_id

    model = AutoModelForCausalLM.from_config(
        fast_dllm_config,
        trust_remote_code=True,
    )
    validate_target_supports_qwen3_attention(model, qk_norm_detected)

    if dtype is not None:
        model.to(dtype=dtype)
        model.config.torch_dtype = str(dtype).replace("torch.", "")

    copy_report = copy_matching_weights(model, checkpoint_files)
    validate_copy_report(copy_report, qwen_text_config, qk_norm_detected)

    old_vocab_size = model.get_input_embeddings().weight.shape[0]
    tokenizer_vocab_size = len(qwen_tokenizer)
    if tokenizer_vocab_size > old_vocab_size:
        model.resize_token_embeddings(tokenizer_vocab_size)
        initialize_new_token_rows(model, old_vocab_size)

    model.save_pretrained(output_dir)
    qwen_tokenizer.save_pretrained(output_dir)
    save_generation_config_if_available(qwen_dir, output_dir)
    copy_custom_code_files(fast_dllm_dir, output_dir)

    summary = {
        "fast_dllm_source": str(args.fast_dllm_source),
        "fast_dllm_resolved_dir": str(fast_dllm_dir),
        "qwen_model_name_or_path": str(args.qwen_model_name_or_path),
        "qwen_resolved_dir": str(qwen_dir),
        "output_dir": str(output_dir),
        "model_vocab_size": model.get_input_embeddings().weight.shape[0],
        "tokenizer_vocab_size": tokenizer_vocab_size,
        "mask_token": args.mask_token,
        "mask_token_id": mask_token_id,
        "bd_size": getattr(fast_dllm_config, "bd_size", None),
        "hidden_size": getattr(fast_dllm_config, "hidden_size", None),
        "intermediate_size": getattr(fast_dllm_config, "intermediate_size", None),
        "num_hidden_layers": getattr(fast_dllm_config, "num_hidden_layers", None),
        "num_attention_heads": getattr(fast_dllm_config, "num_attention_heads", None),
        "num_key_value_heads": getattr(fast_dllm_config, "num_key_value_heads", None),
        "head_dim": getattr(fast_dllm_config, "head_dim", None),
        "attention_bias": getattr(fast_dllm_config, "attention_bias", None),
        "qk_norm_detected": qk_norm_detected,
        "qk_norm_enabled": getattr(fast_dllm_config, "qk_norm", None),
        "qk_norm_eps": getattr(fast_dllm_config, "qk_norm_eps", None),
        "rope_theta": getattr(fast_dllm_config, "rope_theta", None),
        "rope_scaling": getattr(fast_dllm_config, "rope_scaling", None),
        "copy_report": {
            "num_loaded_keys": len(copy_report["loaded_keys"]),
            "num_missing_keys": len(copy_report["missing_keys"]),
            "num_unexpected_keys": len(copy_report["unexpected_keys"]),
            "num_mismatched_keys": len(copy_report["mismatched_keys"]),
            "missing_keys": copy_report["missing_keys"],
            "unexpected_keys": copy_report["unexpected_keys"],
            "mismatched_keys": copy_report["mismatched_keys"],
        },
    }
    with (output_dir / "init_from_qwen3_report.json").open("w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=True)

    print(json.dumps(summary, indent=2, ensure_ascii=True))


if __name__ == "__main__":
    main()

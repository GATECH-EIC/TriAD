#!/usr/bin/env python
# coding=utf-8
# Copyright 2023 Statistics and Machine Learning Research Group at HKUST. All rights reserved.
"""A one-line summary of the module or program, terminated by a period.

Leave one blank line.  The rest of this docstring should contain an
overall description of the module or program.  Optionally, it may also
contain a brief description of exported classes and functions and/or usage
examples.

Typical usage example:

  foo = ClassFoo()
  bar = foo.FunctionBar()
"""

import gc
import sys
import os

# There are multiple LMFlow source trees in the Fast-dLLM repository.  Direct
# DeepSpeed invocation otherwise follows whichever editable installation was
# registered last, which can silently select the parent v2/src implementation
# and drop the full-coverage LoRA arguments.  Pin imports to this checkout.
_LOCAL_SRC_DIR = os.path.abspath(
    os.path.join(os.path.dirname(__file__), os.pardir, "src")
)
while _LOCAL_SRC_DIR in sys.path:
    sys.path.remove(_LOCAL_SRC_DIR)
sys.path.insert(0, _LOCAL_SRC_DIR)

from transformers import HfArgumentParser
try:
    from transformers.integrations import HfTrainerDeepSpeedConfig
except ImportError:
    from transformers.deepspeed import HfTrainerDeepSpeedConfig

import lmflow.args as _lmflow_args_module

_loaded_lmflow_args = os.path.realpath(_lmflow_args_module.__file__)
_expected_lmflow_root = os.path.realpath(_LOCAL_SRC_DIR) + os.sep
if not _loaded_lmflow_args.startswith(_expected_lmflow_root):
    raise RuntimeError(
        "Loaded lmflow.args from the wrong source tree: "
        f"{_loaded_lmflow_args}; expected it under {_expected_lmflow_root}"
    )

from lmflow.args import (
    ModelArguments,
    DatasetArguments,
    AutoArguments,
)

from lmflow.datasets.dataset import Dataset
from lmflow.models.auto_model import AutoModel
from lmflow.pipeline.auto_pipeline import AutoPipeline
try:
    # Direct invocation used by run.sh: ``python train_scripts/finetune.py``.
    from training_guards import validate_fast_dllm_mdm_backend
except ModuleNotFoundError:
    # Also support module/import-based launchers from the repository root.
    from train_scripts.training_guards import validate_fast_dllm_mdm_backend


def main():
	# Run-local workaround for the PyTorch 2.7.0 elapsed_times[future] race.
    # Skip optional threaded precompilation; kernel autotuning still runs.
    if os.environ.get("FAST_DLLM_SERIAL_AUTOTUNE_PRECOMPILE") == "1":
        import torch
        from torch._inductor import select_algorithm

        if torch.__version__.split("+")[0] != "2.7.0":
            raise RuntimeError("Revalidate the serial autotune workaround for this PyTorch version")
        select_algorithm.get_num_workers = lambda: 0
        print("Inductor workaround: optional parallel autotune precompilation disabled", flush=True)

	# Parses arguments
    pipeline_name = "finetuner"
    PipelineArguments = AutoArguments.get_pipeline_args_class(pipeline_name)

    parser = HfArgumentParser((ModelArguments, DatasetArguments, PipelineArguments))
    if len(sys.argv) == 2 and sys.argv[1].endswith(".json"):
        # If we pass only one argument to the script and it's the path to a json file,
        # let's parse it to get our arguments.
        model_args, data_args, pipeline_args = parser.parse_json_file(json_file=os.path.abspath(sys.argv[1]))
    else:
        model_args, data_args, pipeline_args = parser.parse_args_into_dataclasses()

    # Initialization
    finetuner = AutoPipeline.get_pipeline(
        pipeline_name=pipeline_name,
        model_args=model_args,
        data_args=data_args,
        pipeline_args=pipeline_args,
    )

    # Raw dataset loading can trigger expensive one-time conversion and cache writes.
    # Let the main process finish it first so other ranks can reuse the cache.
    with finetuner.finetuner_args.main_process_first(desc="dataset loading"):
        dataset = Dataset(data_args)
    gc.collect()

    ds_config = finetuner.finetuner_args.deepspeed
    if ds_config is not None:
        ds_config = HfTrainerDeepSpeedConfig(ds_config)
        ds_config.trainer_config_process(finetuner.finetuner_args)

    model = AutoModel.get_model(
        model_args,
        ds_config=ds_config,
    )

    # ``mdm`` changes tokenizer setup in LMFlow, but only the custom Fast-dLLM
    # model implements the diffusion corruption, block attention, and masked
    # loss.  Fail closed instead of silently running ordinary Qwen AR LoRA.
    validate_fast_dllm_mdm_backend(
        mdm_enabled=bool(model_args.mdm),
        backend_model=model.backend_model,
    )
    
    data_args.bd_size = getattr(model.backend_model.config, "bd_size", model_args.bd_size)
    if not hasattr(model.backend_model.config, "bd_size"):
        model.backend_model.config.bd_size = data_args.bd_size

    if "|<MASK>|" not in model.tokenizer.get_vocab():
        model.tokenizer.add_special_tokens({"additional_special_tokens": ["|<MASK>|"]})
        model.backend_model.resize_token_embeddings(len(model.tokenizer))
    data_args.mask_id = model.tokenizer.convert_tokens_to_ids("|<MASK>|")
    if model_args.mdm:
        # Fast_dLLM_QwenForCausalLM.forward reads this value directly from its
        # config; DatasetArguments.mask_id alone is not forwarded by Trainer.
        model.backend_model.config.mask_token_id = data_args.mask_id

    if model_args.draft_mask_pattern != "random_token" and not model_args.draft_kv_reuse:
        raise ValueError("--draft_mask_pattern=dflash_anchor requires --draft_kv_reuse=1")

    if getattr(model_args, "draft_kv_reuse", False):
        # Draft-KV-reuse objective: shallow LoRA drafter over the frozen
        # verifier's causal cache (modeling._kv_reuse_training_forward).
        if not model_args.mdm:
            raise ValueError(
                "--draft_kv_reuse 1 requires --mdm 1: it reuses the Fast-dLLM "
                "backend and the |<MASK>| token."
            )
        if not model_args.use_lora:
            raise ValueError(
                "--draft_kv_reuse 1 requires --use_lora: the context pass "
                "disables adapters to expose the frozen base, so a "
                "full-parameter run would train nothing the objective can use."
            )
        # The training forward comes from the CHECKPOINT's own modeling.py
        # (trust_remote_code), NOT this repository's copy.  Setting the config
        # flag below succeeds either way, so a stale checkpoint copy silently
        # falls through to the MDM objective while still printing an
        # "enabled" line -- identical loss, identical FLOPs, no error.  Fail
        # closed on the method the objective actually needs.
        if not any(
            hasattr(module, "_kv_reuse_training_forward")
            for module in model.backend_model.modules()
        ):
            raise RuntimeError(
                "--draft_kv_reuse 1 was requested, but the loaded model code has "
                "no _kv_reuse_training_forward. trust_remote_code loads "
                "modeling.py from the CHECKPOINT directory. Use "
                "run_draft_ar_history.sh prepare/train to stage the updated "
                "implementation in an independent runtime directory."
            )
        config = model.backend_model.config
        num_hidden_layers = int(config.num_hidden_layers)
        depth_set = None
        if getattr(model_args, "draft_depth_set", None):
            depth_set = sorted(
                {int(v) for v in str(model_args.draft_depth_set).split(",") if v.strip()}
            )
            bad = [d for d in depth_set if not 1 <= d <= num_hidden_layers]
            if bad:
                raise ValueError(
                    f"--draft_depth_set entries must be in [1, {num_hidden_layers}]; got {bad}"
                )
        beta = float(getattr(model_args, "draft_distill_beta", 0.0))
        alpha = float(getattr(model_args, "draft_distill_alpha", 1.0))
        topk = int(getattr(model_args, "draft_distill_topk", 64))
        if beta < 0.0 or alpha < 0.0:
            raise ValueError("--draft_distill_alpha/beta must be non-negative")
        if alpha == 0.0 and beta == 0.0:
            raise ValueError("draft_distill_alpha and beta cannot both be zero")
        if topk < 0:
            raise ValueError("--draft_distill_topk must be >= 0")
        config.draft_kv_reuse_training = True
        policy = str(getattr(model_args, "draft_layer_policy", "uniform"))
        if policy not in ("uniform", "prefix", "uniform18_plus34", "first_tail", "first_midfront", "first_midfront_last", "first_tail_stride2", "tail_pairs", "first_tail_pairs", "first_pairs21_last"):
            raise ValueError(
                "--draft_layer_policy must be 'uniform', 'prefix', 'uniform18_plus34', 'first_tail' or "
                f"'first_midfront', 'first_midfront_last', 'first_tail_stride2', 'tail_pairs' or 'first_tail_pairs'; got {policy!r}"
            )
        config.draft_depth_set = depth_set
        config.draft_layer_policy = policy
        window = int(getattr(model_args, "draft_window_blocks", 1))
        if window < 1:
            raise ValueError(f"--draft_window_blocks must be >= 1; got {window}")
        config.draft_window_blocks = window
        config.draft_distill_alpha = alpha
        config.draft_distill_beta = beta
        config.draft_distill_topk = topk
        config.draft_depth_grad_dummy = bool(
            getattr(model_args, "draft_depth_grad_dummy", True)
        )
        pattern = model_args.draft_mask_pattern
        if pattern not in ("random_token", "dflash_anchor"):
            raise ValueError("--draft_mask_pattern must be random_token or dflash_anchor")
        if model_args.draft_anchor_width < 1 or model_args.draft_num_anchors < 1:
            raise ValueError("draft anchor width and count must be positive")
        if pattern == "dflash_anchor" and (window != 1 or beta != 0.0):
            raise ValueError("dflash_anchor requires window=1 and distill_beta=0")
        config.draft_mask_pattern = pattern
        config.draft_anchor_width = model_args.draft_anchor_width
        config.draft_num_anchors = model_args.draft_num_anchors
        base_backend = model.backend_model.get_base_model()
        if pattern == "dflash_anchor" and not hasattr(base_backend, "_dflash_anchor_training_forward"):
            raise ValueError("Runtime does not implement dflash_anchor; prepare a new runtime")
        # A warm-start adapter still records its OLD runtime directory. Save
        # the runtime actually used here so inference does not reload stale
        # code or reject the new base path when checking adapter provenance.
        for adapter_config in getattr(model.backend_model, "peft_config", {}).values():
            adapter_config.base_model_name_or_path = model_args.model_name_or_path
        print(
            "Draft-KV-reuse training enabled: "
            f"depth_set={depth_set or [num_hidden_layers]}, policy={policy}, "
            f"window={window}, "
            f"alpha={alpha}, "
            f"beta={beta}, topk={topk}, "
            f"grad_dummy={config.draft_depth_grad_dummy}, mask_pattern={pattern}, "
            f"anchor_width={config.draft_anchor_width}, anchors={config.draft_num_anchors}",
            flush=True,
        )

    # Finetuning
    tuned_model = finetuner.tune(model=model, dataset=dataset)


if __name__ == '__main__':
    main()

#!/usr/bin/env python
# coding=utf-8
"""Trainer and saving callback for PEFT models."""

from __future__ import absolute_import
from transformers import Trainer
from transformers.trainer_callback import (
    TrainerCallback,
    TrainerControl,
    TrainerState,
)
from transformers.training_args import TrainingArguments
import os
import json


def save_draft_training_config(model, folder):
    """Keep the draft/cache contract beside every adapter, including final saves.

    PEFT does not save the base model's config, where these training settings
    live. Evaluation needs them to choose the same subset of original layers.
    """
    config = getattr(model, "config", None)
    if not getattr(config, "draft_kv_reuse_training", False):
        return
    fields = (
        "num_hidden_layers", "bd_size", "mask_token_id",
        "draft_kv_reuse_training", "draft_depth_set", "draft_layer_policy",
        "draft_window_blocks", "draft_distill_alpha", "draft_distill_beta",
        "draft_depth_grad_dummy", "draft_runtime_digest",
        "draft_init_mode", "draft_initial_adapter",
        "draft_mask_pattern", "draft_anchor_width", "draft_num_anchors",
        "draft_position_stats", "draft_gap_parallel_attention", "draft_gap_parallel_ffn_sum",
        "draft_position_loss_gamma",
    )
    payload = {name: getattr(config, name, None) for name in fields}
    payload.update(
        format_version=1, cache_strategy=("shared_ar" if getattr(config, "draft_mask_pattern", "random_token") == "dflash_anchor" else "ar_history"), history_full_depth=True,
        history_adapter_enabled=False,
        # fixed in this release (no gap-parallel layers, no progressive layer dropping); the evaluator checks them
        draft_gap_parallel_layer=False, draft_progressive_drop_steps=0,
        base_model_name_or_path=getattr(config, "_name_or_path", ""),
        draft_depth_cursor=int(getattr(model, "_kv_reuse_depth_cursor", 0)),
    )
    path = os.path.join(folder, "draft_training_config.json")
    with open(path + ".tmp", "w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2, sort_keys=True)
        handle.write("\n")
    os.replace(path + ".tmp", path)


class PeftTrainer(Trainer):
    def _inner_training_loop(self, batch_size=None, args=None, resume_from_checkpoint=None,
                             trial=None, ignore_keys_for_eval=None):
        # DeepSpeed restores weights through its own loader, bypassing
        # Trainer._load_from_checkpoint. Restore the depth schedule here so
        # both plain Trainer and DeepSpeed continue at the saved micro-batch.
        path = os.path.join(resume_from_checkpoint, "draft_training_config.json") if resume_from_checkpoint else None
        target = self.model
        if path and os.path.isfile(path) and getattr(target.config, "draft_kv_reuse_training", False):
            with open(path, encoding="utf-8") as handle:
                metadata = json.load(handle)
            get_base_model = getattr(target, "get_base_model", None)
            owner = get_base_model() if callable(get_base_model) else target
            owner._kv_reuse_depth_cursor = int(metadata.get("draft_depth_cursor", 0))
        return super()._inner_training_loop(
            batch_size=batch_size, args=args, resume_from_checkpoint=resume_from_checkpoint,
            trial=trial, ignore_keys_for_eval=ignore_keys_for_eval,
        )

    def _save(self, output_dir=None, state_dict=None):
        """Save only adapter payload, including special modules, at checkpoints.

        PEFT's ``save_embedding_layers='auto'`` treats ``lm_head`` as a signal
        to serialize complete input/output embedding matrices.  Here those
        modules are already LoRA targets, so full copies would silently turn a
        lightweight checkpoint into a multi-gigabyte one.
        """

        output_dir = output_dir if output_dir is not None else self.args.output_dir
        os.makedirs(output_dir, exist_ok=True)
        model = self.model
        if not callable(getattr(model, "save_pretrained", None)):
            try:
                model = self.accelerator.unwrap_model(model, keep_torch_compile=False)
            except TypeError:
                model = self.accelerator.unwrap_model(model)
        if not callable(getattr(model, "save_pretrained", None)):
            return super()._save(output_dir, state_dict=state_dict)

        model.save_pretrained(
            output_dir,
            state_dict=state_dict,
            safe_serialization=self.args.save_safetensors,
            save_embedding_layers=False,
        )
        save_draft_training_config(model, output_dir)
        if self.processing_class is not None:
            self.processing_class.save_pretrained(output_dir)
        elif (
            self.data_collator is not None
            and hasattr(self.data_collator, "tokenizer")
            and self.data_collator.tokenizer is not None
        ):
            self.data_collator.tokenizer.save_pretrained(output_dir)

        from transformers.trainer import TRAINING_ARGS_NAME
        import torch

        torch.save(self.args, os.path.join(output_dir, TRAINING_ARGS_NAME))

    def _save_checkpoint(self, model, trial):
        """Save a fully resumable Trainer checkpoint containing a PEFT adapter.

        Transformers 4.53 recognizes ``PeftModel`` and ``save_pretrained``
        writes adapter weights rather than the frozen base model.  Delegating
        to Trainer therefore remains lightweight while also preserving the
        optimizer, scheduler, scaler, RNG, and Trainer state required by
        ``resume_from_checkpoint``.
        """

        managed = os.environ.get("DFLASH_MANAGED") == "1"
        if managed:
            from pathlib import Path
            folder = Path(self.args.output_dir) / f"checkpoint-{self.state.global_step}"
            marker = folder / ".dflash_in_progress"
            if self.is_world_process_zero():
                folder.mkdir(parents=True, exist_ok=True)
                marker.touch()
            self.accelerator.wait_for_everyone()
        result = super()._save_checkpoint(model, trial)
        if managed:
            self.accelerator.wait_for_everyone()
            if self.is_world_process_zero():
                marker.unlink(missing_ok=True)
            self.accelerator.wait_for_everyone()
        keep = int(os.environ.get("KEEP_RESUMABLE_CHECKPOINTS", "0"))
        if keep:
            # Every rank must finish its state shards before pruning old ones.
            self.accelerator.wait_for_everyone()
            if self.args.should_save:
                try:
                    from .checkpoint_retention import prune_resume_states
                    report = prune_resume_states(
                        self._get_output_dir(trial=trial), keep=keep,
                        world_size=self.args.world_size, apply=True,
                    )
                    if report["bytes"]:
                        print(f"Checkpoint retention: released {report['bytes'] / 2**30:.3f} GiB; "
                              f"resume states retained at {report['protected_steps']}", flush=True)
                except Exception as error:
                    # Retention failure must not strand other ranks at a barrier.
                    print(f"Checkpoint retention skipped: {error}", flush=True)
        return result


class PeftSavingCallback(TrainerCallback):
    """Save PEFT adapters in the standard checkpoint/root layout."""

    def _save(self, model, folder):
        if folder is None:
            raise ValueError("folder must be set when saving a PEFT adapter")
        os.makedirs(folder, exist_ok=True)
        model.save_pretrained(folder, save_embedding_layers=False)
        save_draft_training_config(model, folder)

    def on_train_end(self, args: TrainingArguments, state: TrainerState,
            control: TrainerControl, **kwargs):
        """Save the final adapter without mutating an earlier checkpoint."""
        if not getattr(args, "should_save", True):
            return
        self._save(kwargs['model'], args.output_dir)

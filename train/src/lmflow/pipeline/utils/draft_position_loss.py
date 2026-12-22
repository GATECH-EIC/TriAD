"""Per-draft-position CE logging for the anchor objective (logging only).

The model accumulates [sum, count] per position in ``_position_stats`` during
each micro-batch forward; at every optimizer step end this callback sums them
over ranks, appends one JSON line on rank 0 and resets them.  A resumed run
re-logs steps after its checkpoint; readers keep the last line per step.
"""
import json
import os
from pathlib import Path
import time

from transformers import TrainerCallback


class DraftPositionLossCallback(TrainerCallback):
    def __init__(self):
        self._holder = None

    def _find(self, model):
        if self._holder is None:
            # Match on the class, not hasattr: PEFT wrappers forward attribute
            # reads to the inner model, but writes would land on the wrapper.
            for module in model.modules():
                if callable(getattr(type(module), "_accumulate_position_stats", None)):
                    self._holder = module
                    break
        return self._holder

    def on_step_end(self, args, state, control, model=None, **kwargs):
        import torch
        import torch.distributed as dist

        holder = self._find(model)
        if holder is None:
            raise RuntimeError("DraftPositionLossCallback: model has no position statistics")
        stats = getattr(holder, "_position_stats", None)
        if stats is None:
            # Every rank must join the reduction; width is fixed by the recipe.
            width = int(getattr(holder.config, "draft_anchor_width", 16))
            stats = torch.zeros(2, width + 1, dtype=torch.float64, device=args.device)
        stats = stats.to(args.device)
        if dist.is_initialized():
            dist.all_reduce(stats, op=dist.ReduceOp.SUM)
        nld = None
        if getattr(holder.config, "draft_nld_distill", False):
            # NLD distillation: [blocks, sum of accepted prefix m, supervised positions]
            nld = getattr(holder, "_nld_stats", None)
            nld = (nld if nld is not None else torch.zeros(3, dtype=torch.float64)).to(args.device)
            if dist.is_initialized():
                dist.all_reduce(nld, op=dist.ReduceOp.SUM)
        if state.is_world_process_zero:
            path = Path(os.environ["DRAFT_POSITION_LOSS_LOG"])
            path.parent.mkdir(parents=True, exist_ok=True)
            row = dict(
                step=state.global_step, time=time.time(),
                ce_sum=stats[0, 1:].tolist(), count=stats[1, 1:].tolist(),
            )
            if nld is not None:
                blocks = max(float(nld[0]), 1.0)
                row.update(nld_blocks=float(nld[0]), nld_mean_accepted=float(nld[1]) / blocks,
                           nld_active_per_block=float(nld[2]) / blocks)
            with path.open("a") as handle:
                handle.write(json.dumps(row) + "\n")
        holder._position_stats = None
        holder._nld_stats = None
        return control

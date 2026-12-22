"""Opt-in cooperative checkpoint/stop support for the four-GPU Slurm launcher."""
import json
import os
from pathlib import Path
import time

from transformers import TrainerCallback


class DFlashLifecycleCallback(TrainerCallback):
    def on_step_end(self, args, state, control, **kwargs):
        import torch
        import torch.distributed as dist

        requested = (Path(os.environ["DFLASH_STOP_FILE"]).exists() or
                     time.time() >= float(os.environ["DFLASH_STOP_AT"]))
        # All ranks must enter save/stop together, including near the time boundary.
        if dist.is_initialized():
            flag = torch.tensor([int(requested)], device=args.device, dtype=torch.int32)
            dist.all_reduce(flag, op=dist.ReduceOp.MAX)
            requested = bool(flag.item())
        if requested:
            control.should_save = True
            control.should_training_stop = True
        if state.is_world_process_zero:
            path = Path(os.environ["DFLASH_PROGRESS_FILE"])
            temp = path.with_suffix(".tmp")
            temp.write_text(json.dumps(dict(step=state.global_step, time=time.time(), stopping=requested)))
            temp.replace(path)
        return control

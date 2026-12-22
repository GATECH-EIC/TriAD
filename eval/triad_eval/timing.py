"""Optional captured-cycle CUDA timing; importing this helper does not import Torch.

Four external CUDA events bracket the existing whole-cycle graph. Read timings
only after the runtime's existing blocking status readback, before another replay
can overwrite the events. No extra stream/device synchronization is performed.
"""

from __future__ import annotations

import math


class GraphStageEvents:
    """Persistent event nodes for one (method, bucket) captured graph."""

    def __init__(self, event_factory, *, ar=False):
        self.ar = ar
        self.cycle_start = event_factory(enable_timing=True, external=True)
        # AR has no draft stage: share the boundary, avoiding an extra node.
        self.after_draft = (
            self.cycle_start if ar else event_factory(enable_timing=True, external=True)
        )
        self.after_verification = event_factory(enable_timing=True, external=True)
        self.after_postprocess = event_factory(enable_timing=True, external=True)

    def collect(self, bucket):
        """Caller guarantees the final event is complete; elapsed_time never syncs."""
        row = {
            "bucket": int(bucket),
            "draft_gpu_ms": (0.0 if self.ar else self.cycle_start.elapsed_time(self.after_draft)),
            "verification_gpu_ms": self.after_draft.elapsed_time(self.after_verification),
            "postprocess_gpu_ms": self.after_verification.elapsed_time(self.after_postprocess),
            "cycle_gpu_ms": self.cycle_start.elapsed_time(self.after_postprocess),
        }
        validate_cycle(row)
        return row


TIMING_KEYS = ("draft_gpu_ms", "verification_gpu_ms", "postprocess_gpu_ms", "cycle_gpu_ms")


def validate_cycle(row):
    if any(not math.isfinite(row[key]) or row[key] < 0 for key in TIMING_KEYS):
        raise RuntimeError(f"Invalid CUDA event timing: {row}")
    stage_sum = sum(row[key] for key in TIMING_KEYS[:3])
    if not math.isclose(stage_sum, row["cycle_gpu_ms"], rel_tol=1e-4, abs_tol=1e-3):
        raise RuntimeError(f"CUDA stage timings do not sum to cycle: {row}")


def stage_profile(cycles):
    """JSON-ready per-request profile; GPU durations are milliseconds.

    Host collection overhead is included in the separately labelled profiling
    run's decode_seconds, but not in GPU event durations. Request KV import and
    seed initialization are not part of the captured cycle stage totals.
    """
    for row in cycles:
        validate_cycle(row)
    return {
        "units": "milliseconds",
        "scope": "captured_decode_cycles_only",
        "collection": "external_cuda_events_after_existing_status_readback_no_extra_sync",
        "num_cycles": len(cycles),
        "cycles": cycles,
        "totals": {key: sum(row[key] for row in cycles) for key in TIMING_KEYS},
    }

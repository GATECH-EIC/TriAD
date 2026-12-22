"""Use the plain replay for throughput, separate event-instrumented replay for stages."""

from collections import defaultdict
from statistics import fmean


def request_metrics(plain, profiled, *, greedy):
    def lengths(result):
        values = result.acceptance_lengths
        if any(x < 1 for x in values) or sum(values) != result.num_output_tokens - 1:
            raise ValueError(
                "Invalid committed-token counts (the prefill anchor is not a decode step)"
            )
        return values

    emitted = lengths(plain)
    profile = profiled.stage_profile
    if profile["num_cycles"] != len(lengths(profiled)):
        raise ValueError("Missing verification cycles in the stage profile")
    parity = (
        plain.output_ids.equal(profiled.output_ids)
        and emitted == profiled.acceptance_lengths
        and plain.raw_acceptance_lengths == profiled.raw_acceptance_lengths
    )
    if greedy and not parity:
        raise RuntimeError("Greedy plain/profile replays disagree on tokens or acceptance")
    return dict(
        output_tokens=plain.num_output_tokens,
        decode_seconds=plain.decode_seconds,
        committed=emitted,
        raw_committed=list(plain.raw_acceptance_lengths),
        profile_steps=profile["num_cycles"],
        profile_ms=profile["totals"],
        plain_profile_match=parity,
        finish_reason=plain.finish_reason,
    )


def summarize(rows):
    """Inverse mean time/token, request-mean and step-weighted commitment, pooled GPU ms/step."""
    groups = defaultdict(list)
    for row in rows:
        groups[row["dataset"]].append(row)
    results = {}
    for task, group in groups.items():
        counts = [r["committed"] for r in group if r["committed"]]
        steps = sum(r["profile_steps"] for r in group)
        ms = {
            k: sum(r["profile_ms"][k] for r in group) / steps if steps else None
            for k in ("draft_gpu_ms", "verification_gpu_ms", "postprocess_gpu_ms", "cycle_gpu_ms")
        }
        results[task] = dict(
            requests=len(group),
            tok_s=1 / fmean(r["decode_seconds"] / r["output_tokens"] for r in group),
            committed_per_step=fmean(map(fmean, counts)) if counts else None,
            pooled_committed_per_step=sum(map(sum, counts)) / sum(map(len, counts))
            if counts
            else None,
            plain_profile_matches=sum(r["plain_profile_match"] for r in group),
            **first_rejection([x for r in group for x in r.get("raw_committed", [])]),
            **ms,
        )
    return results


def first_rejection(raw, width=16):
    """Share of verification rounds whose first rejected draft is at position k (1..width-1), and
    the share with every draft accepted. raw = matched drafts + 1 per round (anchor + proposals
    = width query slots). Empty for AR (no drafts)."""
    if not raw or all(x == 1 for x in raw):  # AR: one token per step, no drafts
        return {}
    n = len(raw)
    hist = [0] * width
    for x in raw:
        hist[min(x, width) - 1] += 1
    return dict(first_rejection_position=[h / n for h in hist[:-1]], full_accept=hist[-1] / n)

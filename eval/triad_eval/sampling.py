"""Unfiltered target sampling for fixed-shape speculative CUDA graphs.

Proposals remain deterministic. Sampling one target token at each predictor
and following matching proposals implements rejection for a point-mass draft;
there is no stochastic draft distribution or p/q correction to materialize.
"""

from __future__ import annotations

import math

import torch


def validate_temperature(temperature):
    value = float(temperature)
    if not math.isfinite(value) or value < 0:
        raise ValueError("temperature must be finite and non-negative")
    return value


def sample_target(logits, temperature=0.0):
    """Return unfiltered categorical IDs, or exactly the old greedy path.

    Temperature is a validated Python specialization constant. The default
    device generator is intentional: CUDA Graph capture/replay tracks its RNG
    offsets, unlike a random tensor computed once outside capture.
    """
    if temperature == 0:
        return logits.argmax(dim=-1)
    probabilities = torch.softmax(logits.float() / temperature, dim=-1)
    return torch.multinomial(probabilities.reshape(-1, probabilities.shape[-1]), 1).reshape(
        logits.shape[:-1]
    )


def seed_sampling(device, sampling_seed=None):
    """Reset only the request's device generator, before prefill/timing."""
    if sampling_seed is None:
        return
    if (
        isinstance(sampling_seed, bool)
        or not isinstance(sampling_seed, int)
        or not 0 <= sampling_seed < 2**63
    ):
        raise ValueError("sampling_seed must be an integer in [0, 2**63)")
    if device.type == "cuda":
        with torch.cuda.device(device):
            torch.cuda.manual_seed(sampling_seed)
    else:
        torch.random.default_generator.manual_seed(sampling_seed)

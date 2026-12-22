"""A dense batch-one KV cache; all captured graph views share one allocation."""

from copy import copy
from types import SimpleNamespace

import torch
from transformers import DynamicCache


def make_cache(config):
    cache = DynamicCache(config=config)
    cache.activate_past_recording()
    return cache


class PackedKVCache:
    def __init__(self, config, capacity, *, device, dtype, padding=16):
        self.capacity, self.padding, self.length = capacity, padding, 0
        dim = getattr(config, "head_dim", None) or config.hidden_size // config.num_attention_heads
        self.storage = torch.zeros(
            config.num_hidden_layers,
            2,
            1,
            config.num_key_value_heads,
            capacity + padding,
            dim,
            device=device,
            dtype=dtype,
        )
        self.layers = [SimpleNamespace(keys=k, values=v) for k, v in self.storage]
        self.positions = None

    def get_seq_length(self, layer_idx=0):
        return self.length

    def update(self, keys, values, layer_idx, *args, **kwargs):
        layer = self.layers[layer_idx]
        layer.keys.index_copy_(2, self.positions, keys)
        layer.values.index_copy_(2, self.positions, values)
        return layer.keys[:, :, : self.capacity], layer.values[:, :, : self.capacity]

    def adopt(self, other):
        length = other.get_seq_length()
        if not 0 <= length <= self.capacity or len(other.layers) != len(self.layers):
            raise ValueError("Prefill KV is incompatible with this cache")
        for dst, src in zip(self.layers, other.layers):
            dst.keys[:, :, :length].copy_(src.keys[:, :, :length])
            dst.values[:, :, :length].copy_(src.values[:, :, :length])
        self.length = length


def cache_view(owner, positions):
    view = copy(owner)
    view.positions = positions
    return view

"""GPU-resident EAGLE3 tree construction and greedy path selection.

The loops have static trip counts; neither function reads device scalars on the
host. Callers own cache capacity validation, graph preparation and stop handling.
"""

from dataclasses import dataclass
from types import SimpleNamespace

import torch


@dataclass(frozen=True)
class TensorTree:
    token_ids: torch.Tensor
    parents: torch.Tensor
    depths: torch.Tensor
    ancestors: torch.Tensor

    @property
    def ancestor(self):
        return self.ancestors


@dataclass(frozen=True)
class TensorAcceptance:
    # Only entries before raw_advance are valid. The path includes the anchor;
    # emitted contains each path node's target prediction, including the bonus.
    path: torch.Tensor
    raw_advance: torch.Tensor
    emitted: torch.Tensor


def propose_tensor(
    head, cache, stable_length, rawlast, logitslast, anchor, attention_capacity, beam_forward=None
):
    """Construct the same top10/depth7/tree16 proposal as the eager runtime.

    ``stable_length`` and ``anchor`` are scalar int64 device tensors. KV backing
    must cover ``attention_capacity`` and ``stable_length + 70``. The optional
    callback receives features, IDs, RoPE positions, physical write positions,
    and the attention mask, and returns recurrent features and draft logits.
    Native logit dtype and stable global pool-index tie breaking are preserved.
    """
    device = rawlast.device
    rows = torch.arange(10, device=device)
    scratch = torch.arange(70, device=device)
    keys = torch.arange(attention_capacity, device=device)
    initial = torch.topk(torch.log_softmax(logitslast[0, -1], -1), 10)
    beam_scores = initial.values
    beam_tokens = head.draft_to_target_ids(initial.indices)
    beam_nodes = rows + 1
    hidden = rawlast[:, -1:].expand(1, 10, -1)
    beam_path = torch.zeros(10, 70, dtype=torch.bool, device=device)
    scores = [beam_scores]
    tokens = [beam_tokens]
    parents = [torch.zeros(10, dtype=torch.long, device=device)]
    depths = [torch.ones(10, dtype=torch.long, device=device)]
    for iteration in range(7):
        # Each scratch slot is written once. Selected beams carry their parent
        # paths forward; the current beam's own slot becomes visible here.
        beam_path = beam_path | (scratch[None] == (iteration * 10 + rows[:, None]))
        relative = keys - stable_length
        scratch_mask = beam_path.index_select(1, relative.clamp(0, 69))
        mask = (keys[None] < stable_length) | (
            (relative[None] >= 0) & (relative[None] < 70) & scratch_mask
        )
        positions = (stable_length + iteration).expand(1, 10)
        writes = stable_length + iteration * 10 + rows
        if beam_forward is None:
            view = SimpleNamespace(
                key=cache.key,
                value=cache.value,
                length=0,
                write_positions=writes,
                read_capacity=attention_capacity,
            )
            raw, logits = head(
                recurrent_features=hidden,
                next_token_ids=beam_tokens[None],
                position_ids=positions,
                ancestry_mask=mask[None],
                cache=view,
            )
        else:
            raw, logits = beam_forward(hidden, beam_tokens[None], positions, writes, mask[None])
        top = torch.topk(torch.log_softmax(logits[0], -1), 10, dim=-1)
        cumulative = top.values + beam_scores[:, None]
        mapped = head.draft_to_target_ids(top.indices).flatten()
        scores.append(cumulative.flatten())
        tokens.append(mapped)
        parents.append(beam_nodes[:, None].expand(10, 10).flatten())
        depths.append(torch.full((100,), iteration + 2, dtype=torch.long, device=device))
        chosen = torch.topk(cumulative.flatten(), 10)
        parent_rows = chosen.indices // 10
        hidden = raw.index_select(1, parent_rows)
        beam_tokens = mapped.index_select(0, chosen.indices)
        beam_scores = chosen.values
        beam_path = beam_path.index_select(0, parent_rows)
        # Pool nodes: root0, initial1..10, then seven blocks of100.
        beam_nodes = chosen.indices + 11 + iteration * 100

    selected = torch.argsort(torch.cat(scores), descending=True, stable=True)[:15]
    selected = torch.cat(
        (torch.zeros(1, dtype=torch.long, device=device), selected.sort().values + 1)
    )
    pool_tokens = torch.cat((anchor.reshape(1), *tokens))
    pool_parents = torch.cat((torch.full((1,), -1, dtype=torch.long, device=device), *parents))
    pool_depths = torch.cat((torch.zeros(1, dtype=torch.long, device=device), *depths))
    selected_parents = pool_parents.index_select(0, selected)
    remapped = (selected_parents[:, None] == selected[None]).long().argmax(-1)
    tree_parents = torch.where(selected == 0, -1, remapped)
    ancestors = torch.eye(16, dtype=torch.bool, device=device)
    for row in range(1, 16):
        ancestors[row].copy_(
            ancestors[row] | ancestors.index_select(0, tree_parents[row : row + 1])[0]
        )
    return TensorTree(
        pool_tokens.index_select(0, selected)[None],
        tree_parents,
        pool_depths.index_select(0, selected),
        ancestors,
    )


def accept_tensor(tree, posterior_ids):
    """Follow matching children, retaining a fixed-shape path and bonus token.

    EOS/output-budget clipping belongs to the caller. This computes the raw
    tree advance before that clipping, matching the eager greedy traversal.
    """
    # Valid proposal trees have ancestor-first node order and unique tokens
    # among siblings (topk samples distinct vocabulary indices). Thus every
    # reachable edge belongs to a single greedy path, with no tie traversal.
    predictions = posterior_ids.reshape(16)
    nodes = torch.arange(16, device=predictions.device)
    parent_predictions = predictions.index_select(0, tree.parents.clamp_min(0))
    edge_ok = (nodes == 0) | (tree.token_ids[0] == parent_predictions)
    reachable = ((~tree.ancestors) | edge_ok[None]).all(-1)
    leaf = torch.where(reachable, tree.depths, -1).argmax().reshape(1)
    path_mask = tree.ancestors.index_select(0, leaf)[0]
    path = torch.where(path_mask, nodes, 16).sort().values.clamp_max(15)
    advance = tree.depths.index_select(0, leaf)[0] + 1
    return TensorAcceptance(path, advance, predictions.index_select(0, path))


__all__ = ["TensorTree", "TensorAcceptance", "propose_tensor", "accept_tensor"]

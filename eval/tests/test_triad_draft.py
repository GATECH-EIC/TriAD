"""TriAD draft: tail_pairs (20,21)..(34,35), two sequential attentions and ONE FFN per pair.

Exercises the checkpoint reader, the speculative accept/commit loop, the untimed preflight
(triad_eval.draft_check) and the optimized draft attention primitive.
"""

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import torch
from safetensors.torch import save_file
from torch.nn import functional as F
from transformers import Qwen3Config, Qwen3ForCausalLM

from triad_eval.draft_check import _verify_weights, verify_draft
from triad_eval.triad import (
    SecondFfnStage,
    TriADDraft,
    _rms,
    build_triad,
    checkpoint_layout,
)
from triad_eval.triad_attention import overlay_attention

DEPTH = 8


def tiny_checkpoint(path):
    """A tiny 36-layer Qwen3 target plus a TriAD draft adapter with the released (seq) layout."""
    config = Qwen3Config(
        num_hidden_layers=36,
        hidden_size=32,
        intermediate_size=48,
        num_attention_heads=1,
        num_key_value_heads=1,
        head_dim=32,
        vocab_size=50,
        tie_word_embeddings=False,
        attn_implementation="sdpa",
    )
    target = Qwen3ForCausalLM(config).eval()
    training = dict(
        format_version=1,
        num_hidden_layers=36,
        draft_depth_set=[DEPTH],
        draft_layer_policy="tail_pairs",
        draft_pair_mode="seq",
        draft_anchor_width=16,
        mask_token_id=49,
        cache_strategy="shared_ar",
        draft_kv_reuse_training=True,
        draft_gap_parallel_layer=False,
        draft_gap_parallel_attention=True,
        draft_gap_parallel_ffn_sum=True,
        draft_mask_pattern="dflash_anchor",
        draft_window_blocks=1,
        draft_progressive_drop_steps=0,
    )
    peft = dict(peft_type="LORA", bias="none", r=2, lora_alpha=1)
    stages, _ = checkpoint_layout(training, peft, config)
    used = {i for pair in stages for i in pair}
    state = target.state_dict()
    adapter = {}
    for name, w in state.items():
        if name.startswith("model.layers.") and int(name.split(".")[2]) not in used:
            continue
        if ".mlp." in name:
            continue  # per-layer FFNs are replaced by one merged_mlp per pair
        key = "base_model.model." + name.removesuffix(".weight")
        if w.ndim == 1:
            adapter[key + ".weight"] = w.clone() + torch.rand_like(w)
        elif name == "model.embed_tokens.weight":
            adapter[key + ".lora_embedding_A"] = torch.rand(2, w.shape[0])
            adapter[key + ".lora_embedding_B"] = torch.rand(w.shape[1], 2)
        else:
            adapter[key + ".lora_A.weight"] = torch.rand(2, w.shape[1])
            adapter[key + ".lora_B.weight"] = torch.rand(w.shape[0], 2)
    hidden, inter = config.hidden_size, config.intermediate_size
    for first, _ in stages:
        for proj, (rows, cols) in dict(
            gate_proj=(inter, hidden), up_proj=(inter, hidden), down_proj=(hidden, inter)
        ).items():
            key = f"base_model.model.model.layers.{first}.merged_mlp.{proj}"
            adapter[key + ".lora_A.weight"] = torch.rand(2, cols)
            adapter[key + ".lora_B.weight"] = torch.rand(rows, 2)
        ref = state[f"model.layers.{first + 1}.post_attention_layernorm.weight"]
        adapter[f"base_model.model.model.layers.{first}.merged_norm.weight"] = (
            ref.clone() + torch.rand_like(ref)
        )
    (path / "adapter_config.json").write_text(json.dumps(peft))
    (path / "draft_training_config.json").write_text(json.dumps(training))
    save_file(adapter, path / "adapter_model.safetensors")
    return target, training, peft, adapter


def cpu_attention(q, k, v, cache, layer, start, valid, bucket):
    """CPU stand-in for the Triton overlay kernel (production never substitutes SDPA)."""
    slots = cache[layer : layer + q.size(0), :, 0]
    keys = torch.cat((slots[:, 0, :, : int(start)], k[:, :, : int(valid)]), dim=2)
    values = torch.cat((slots[:, 1, :, : int(start)], v[:, :, : int(valid)]), dim=2)
    return F.scaled_dot_product_attention(q, keys, values, enable_gqa=True)


def small_lora(path, adapter):
    for key, weight in adapter.items():
        if ".lora_" in key:
            weight.mul_(0.1)
    save_file(adapter, path / "adapter_model.safetensors")


class TriADDraftTests(unittest.TestCase):
    def test_layout_weights_and_rejections(self):
        with tempfile.TemporaryDirectory() as temp:
            target, training, peft, adapter = tiny_checkpoint(Path(temp))
            stages, _ = checkpoint_layout(training, peft, target.config)
            self.assertEqual(stages, [(i, i + 1) for i in range(20, 36, 2)])
            base_q = target.model.layers[21].self_attn.q_proj.weight.detach().clone()
            draft = TriADDraft(target, temp)
            self.assertTrue(all(isinstance(s, SecondFfnStage) for s in draft.stages))
            self.assertEqual([tuple(range(s.first, s.first + s.count)) for s in draft.stages], stages)
            # attention weights are premerged; the target is not modified
            key = "base_model.model.model.layers.21.self_attn.q_proj"
            expected = base_q + 0.5 * (
                adapter[key + ".lora_B.weight"] @ adapter[key + ".lora_A.weight"]
            )
            torch.testing.assert_close(draft.stages[0].qkv[1, :, :32].T, expected)
            self.assertTrue(torch.equal(base_q, target.model.layers[21].self_attn.q_proj.weight))
            # gate = W_21 (layer L+1's FFN, no norm folding) + LoRA; layer 20's FFN is not used
            base = target.state_dict()
            key = "base_model.model.model.layers.20.merged_mlp.gate_proj"
            expected = (
                base["model.layers.21.mlp.gate_proj.weight"]
                + 0.5 * adapter[key + ".lora_B.weight"] @ adapter[key + ".lora_A.weight"]
            )
            torch.testing.assert_close(draft.stages[0].gu[:, :48].T, expected)
            torch.testing.assert_close(
                draft.stages[0].ln2, adapter["base_model.model.model.layers.20.merged_norm.weight"]
            )
            # unsupported layouts and configurations
            for change in (
                dict(draft_depth_set=[19]),
                dict(draft_gap_parallel_layer=True),
                dict(draft_layer_policy="first_layers"),
                dict(draft_gap_parallel_ffn_sum=False),
            ):
                with self.subTest(change=change), self.assertRaisesRegex(ValueError, "Unsupported"):
                    checkpoint_layout(dict(training, **change), peft, target.config)
            with self.assertRaisesRegex(ValueError, "outside"):
                checkpoint_layout(dict(training, mask_token_id=-1), peft, target.config)
            # a recorded pair mode other than seq is rejected
            (Path(temp) / "draft_training_config.json").write_text(
                json.dumps(dict(training, draft_pair_mode="sec"))
            )
            with self.assertRaisesRegex(ValueError, "draft_pair_mode"):
                TriADDraft(target, temp)
            # an unrecorded mode is accepted (seq is the only layout)
            unrecorded = {k: v for k, v in training.items() if k != "draft_pair_mode"}
            (Path(temp) / "draft_training_config.json").write_text(json.dumps(unrecorded))
            TriADDraft(target, temp)
            # adapters without the trained merged_norm are rejected
            save_file(
                {k: v for k, v in adapter.items() if not k.endswith(".merged_norm.weight")},
                Path(temp) / "adapter_model.safetensors",
            )
            with self.assertRaisesRegex(ValueError, "merged_norm"):
                TriADDraft(target, temp)

    def test_speculative_commits_match_stock_greedy(self):
        with tempfile.TemporaryDirectory() as temp, torch.inference_mode():
            torch.manual_seed(17)
            target, *_ = tiny_checkpoint(Path(temp))
            runtime = build_triad(
                target, temp, capacity=128, buckets=[128], compile_forward=False,
                use_cuda_graph=False,
            )
            prefix = torch.tensor([[1, 2, 3]])
            with patch("triad_eval.triad.overlay_attention", side_effect=cpu_attention):
                result = runtime.generate("triad", prefix, max_new_tokens=8, eos_token_id=-1)
            expected = prefix
            for _ in range(8):
                token = target(expected, use_cache=False, logits_to_keep=1).logits.argmax(-1)
                expected = torch.cat((expected, token), dim=1)
            self.assertTrue(torch.equal(result.output_ids, expected))
            self.assertEqual(sum(result.acceptance_lengths), 7)  # first token comes from prefill

    def test_preflight_accepts_draft_and_rejects_wrong_math(self):
        def parallel_forward(self, hidden, cos, sin, cache, start, bucket, valid_width):
            # both attentions read the same residual: must fail the sequential reference
            x = _rms(hidden, self.ln[:, None], self.eps)
            attn = self._attend(x, 0, self.count, cos, sin, cache, start, bucket, valid_width)
            mid = hidden + attn.sum(0, keepdim=True)
            gate, up = (_rms(mid, self.ln2, self.eps) @ self.gu).chunk(2, dim=-1)
            return mid + F.linear(F.silu(gate) * up, self.down)

        with tempfile.TemporaryDirectory() as tmp, torch.inference_mode():
            torch.manual_seed(7)
            path = Path(tmp)
            target, _, _, adapter = tiny_checkpoint(path)
            small_lora(path, adapter)
            target.to(torch.bfloat16)
            draft = TriADDraft(target, path).eval()
            with patch("triad_eval.triad.overlay_attention", side_effect=cpu_attention):
                report = verify_draft(target, draft, path, [1, 2, 3])
                self.assertEqual(report["raw_ffn"]["projections"], 24)
                self.assertEqual(set(report["logits"]), {"16", "7"})
                self.assertTrue(report["cache_unchanged"])
                with (
                    patch.object(SecondFfnStage, "forward", parallel_forward),
                    self.assertRaisesRegex(ValueError, "unpacked logit check failed"),
                ):
                    verify_draft(target, draft, path, [1, 2, 3])
            saved = draft.stages[-1].ln2.clone()
            draft.stages[-1].ln2[0] += 1
            with self.assertRaisesRegex(ValueError, "merged_norm check failed: pair 34"):
                _verify_weights(target, draft, path)
            draft.stages[-1].ln2.copy_(saved)
            draft.stages[-1].down[0, 0] += 1
            with self.assertRaisesRegex(ValueError, "pair 34, down_proj"):
                _verify_weights(target, draft, path)

    @unittest.skipUnless(
        torch.cuda.is_available() and torch.cuda.is_bf16_supported(), "requires BF16 CUDA"
    )
    def test_triton_matches_unpacked_on_cuda(self):
        with tempfile.TemporaryDirectory() as tmp, torch.inference_mode():
            torch.manual_seed(7)
            path = Path(tmp)
            target, _, _, adapter = tiny_checkpoint(path)
            small_lora(path, adapter)
            target.to(device="cuda", dtype=torch.bfloat16)
            draft = TriADDraft(target, path).eval()
            proof = verify_draft(target, draft, path, [1, 2, 3])
            self.assertEqual(proof["raw_ffn"]["projections"], 24)
            self.assertTrue(proof["cache_unchanged"])

    @unittest.skipUnless(
        torch.cuda.is_available() and torch.cuda.is_bf16_supported(), "requires BF16 CUDA"
    )
    def test_overlay_matches_explicit_prefix_and_does_not_write_cache(self):
        opts = dict(device="cuda", dtype=torch.bfloat16)
        q = torch.randn(2, 4, 16, 32, **opts)
        k, v = (torch.randn(2, 2, 16, 32, **opts) for _ in range(2))
        cache = torch.randn(4, 2, 1, 2, 512, 32, **opts)
        before = cache.clone()
        start, width = 260, 7  # crosses the split-K boundary; masked tail must not participate
        actual = overlay_attention(
            q,
            k,
            v,
            cache,
            1,
            torch.tensor(start, device="cuda"),
            torch.tensor(width, device="cuda"),
            512,
        )
        keys = torch.cat([cache[1:3, 0, 0, :, :start], k[:, :, :width]], dim=2)
        values = torch.cat([cache[1:3, 1, 0, :, :start], v[:, :, :width]], dim=2)
        expected = torch.nn.functional.scaled_dot_product_attention(
            q, keys, values, enable_gqa=True
        )
        torch.testing.assert_close(actual, expected, atol=0.01, rtol=0.025)
        self.assertTrue(torch.equal(cache, before))


if __name__ == "__main__":
    unittest.main()

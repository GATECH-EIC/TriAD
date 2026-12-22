"""CPU correctness: replay the fixed-shape cycles without CUDA capture."""

import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import torch
from safetensors.torch import save_file
from transformers import Qwen3Config, Qwen3ForCausalLM

from triad_eval.baselines import BaselineRuntime, build_baseline
from triad_eval.dflash import DFlashDraftModel
from triad_eval.eagle3 import Eagle3Config, Eagle3Drafter


class BaselinesTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.manual_seed(1981)
        torch.set_num_threads(1)
        dims = dict(
            vocab_size=48,
            hidden_size=16,
            intermediate_size=32,
            num_attention_heads=4,
            num_key_value_heads=2,
            head_dim=4,
            max_position_embeddings=512,
        )
        cfg = Qwen3Config(**dims, num_hidden_layers=3)
        cfg._attn_implementation = "sdpa"
        cls.target = Qwen3ForCausalLM(cfg).eval()
        cfg = Qwen3Config(**dims, num_hidden_layers=1)
        cfg.num_target_layers = 3
        cfg.dflash_config = dict(block_size=16, mask_token_id=47, target_layer_ids=[0, 1, 2])
        cfg._attn_implementation = "sdpa"
        cls.dflash = DFlashDraftModel(cfg).eval()
        cls.eagle = Eagle3Drafter(
            Eagle3Config(16, 32, 4, 2, 48, 32, max_position_embeddings=512),
            cls.target.get_input_embeddings().weight,
        ).eval()
        cls.eagle.t2d[:32] = True

    def test_local_loaders_and_unsupported_configs(self):
        with tempfile.TemporaryDirectory() as root:
            path = Path(root)
            target = Qwen3ForCausalLM(self.target.config).eval().to(dtype=torch.bfloat16)
            self.dflash.save_pretrained(path)
            rt = build_baseline(
                "dflash", target, path, capacity=128, buckets=[128], compile_forward=False
            )
            self.assertIsInstance(rt.draft, DFlashDraftModel)
            (path / "config.json").write_text(
                json.dumps(dict(self.eagle.config.__dict__, num_hidden_layers=1))
            )
            with self.assertRaisesRegex(ValueError, "DFlash-b16"):
                build_baseline("dflash", target, path, capacity=128, buckets=[128])
            # Tiny 36-layer Qwen3 exercises the actual EAGLE-3 loader.
            config = Qwen3Config.from_dict(target.config.to_dict())
            config.num_hidden_layers = 36
            config.layer_types = ["full_attention"] * 36
            config._attn_implementation = "sdpa"
            target = Qwen3ForCausalLM(config).eval().to(dtype=torch.bfloat16)
            weights = {
                k: (v.to(torch.bfloat16) if v.is_floating_point() else v)
                for k, v in self.eagle.state_dict().items()
            }
            save_file(weights, str(path / "model.safetensors"))
            rt = build_baseline(
                "eagle3", target, path, capacity=128, buckets=[128], compile_forward=False
            )
            self.assertIsInstance(rt.draft, Eagle3Drafter)

    @torch.inference_mode()
    def test_greedy_matches_ar_and_sampling_is_repeatable(self):
        prompt = torch.tensor([[2, 7, 11, 13]])
        expected = prompt
        for _ in range(17):
            next_id = self.target(expected, use_cache=False).logits[:, -1].argmax(-1, keepdim=True)
            expected = torch.cat((expected, next_id), dim=1)
        for method, draft in [("dflash", self.dflash), ("eagle3", self.eagle)]:
            for temp in [0.0, 1.0]:
                with self.subTest(method=method, temperature=temp):
                    rt = BaselineRuntime(
                        method,
                        self.target,
                        draft,
                        (0, 1, 2),
                        128,
                        [128],
                        compile_forward=False,
                        temperature=temp,
                    )
                    rt.graphs[128, False] = SimpleNamespace(replay=lambda: rt.functions[128](False))
                    args = dict(max_new_tokens=17, eos_token_id=-1, sampling_seed=1234)
                    a = rt.generate(method, prompt, **args)
                    b = rt.generate(method, prompt, **args)
                    self.assertEqual(sum(a.acceptance_lengths), 16)
                    self.assertTrue(torch.equal(a.output_ids, b.output_ids))
                    if temp == 0:
                        self.assertTrue(torch.equal(a.output_ids, expected))

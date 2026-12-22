"""AR-only decoding must match the base Qwen model without loading a draft."""

import unittest
from copy import deepcopy
from functools import partial
from types import SimpleNamespace

import torch
from transformers import Qwen3Config, Qwen3ForCausalLM

from triad_eval.baselines import build_baseline


class AutoregressiveTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(8)
            cfg = Qwen3Config(
                vocab_size=48,
                hidden_size=16,
                intermediate_size=32,
                num_hidden_layers=2,
                num_attention_heads=4,
                num_key_value_heads=2,
                head_dim=4,
                tie_word_embeddings=False,
            )
            cfg._attn_implementation = "sdpa"
            cls.target = Qwen3ForCausalLM(cfg).eval().to(torch.bfloat16)

    def runtime(self, temp):
        rt = build_baseline(
            "ar",
            self.target,
            None,
            capacity=256,
            buckets=[128, 256],
            compile_forward=False,
            temperature=temp,
        )
        # Exercise the actual fixed-KV step on CPU without graph capture.
        for bucket, fn in rt.functions.items():
            rt.graphs[bucket, False] = SimpleNamespace(replay=partial(fn, False))
        return rt

    @torch.inference_mode()
    def greedy_reference(self, prompt, steps):
        ids = prompt
        for _ in range(steps):
            token = self.target(ids, use_cache=False).logits[:, -1].argmax(-1, keepdim=True)
            ids = torch.cat((ids, token), dim=1)
        return ids

    def test_greedy_output_across_bucket_boundary(self):
        # Q16 headroom moves this prompt from the 128- to the 256-token graph during decode.
        prompt = (torch.arange(111) % 48)[None]
        result = self.runtime(0).generate("ar", prompt, max_new_tokens=8, eos_token_id=-1)
        torch.testing.assert_close(result.output_ids, self.greedy_reference(prompt, 8))
        self.assertEqual(result.acceptance_lengths, [1] * 7)
        self.assertEqual(result.raw_acceptance_lengths, [1] * 7)
        self.assertEqual(result.finish_reason, "length")

    def test_eos_from_prefill_has_zero_decode_steps(self):
        prompt = torch.tensor([[2, 7, 11]])
        expected = self.greedy_reference(prompt, 1)
        result = self.runtime(0).generate(
            "ar", prompt, max_new_tokens=8, eos_token_id=expected[0, -1].item()
        )
        torch.testing.assert_close(result.output_ids, expected)
        self.assertEqual(result.acceptance_lengths, [])
        self.assertEqual(result.finish_reason, "eos")

    def test_decode_eos_is_committed_once(self):
        prompt = torch.tensor([[2, 7, 11]])
        expected = self.greedy_reference(prompt, 2)
        eos = expected[0, -1].item()
        self.assertNotEqual(expected[0, -2].item(), eos, "fixture needs distinct anchor and EOS")
        result = self.runtime(0).generate("ar", prompt, max_new_tokens=8, eos_token_id=eos)
        torch.testing.assert_close(result.output_ids, expected)
        self.assertEqual(result.acceptance_lengths, [1])
        self.assertEqual(result.finish_reason, "eos")

    def test_temperature_one_is_seeded_per_request(self):
        rt = self.runtime(1)
        prompt = torch.tensor([[4, 9]])

        def run(seed):
            return rt.generate(
                "ar", prompt, max_new_tokens=8, eos_token_id=-1, sampling_seed=seed
            ).output_ids

        first = run(123)
        self.assertFalse(torch.equal(first, run(321)))
        torch.testing.assert_close(first, run(123))

    @unittest.skipUnless(
        torch.cuda.is_available() and torch.cuda.get_device_capability()[0] >= 8,
        "requires a CUDA GPU with native BF16",
    )
    @torch.inference_mode()
    def test_profiled_cuda_graph_has_target_time_and_no_draft(self):
        target = deepcopy(self.target).cuda()
        rt = build_baseline("ar", target, None, capacity=128, buckets=[128], temperature=0)
        rt.prepare()
        prompt = torch.tensor([[2, 7, 11]], device="cuda")
        opts = dict(max_new_tokens=5, eos_token_id=-1)
        plain = rt.generate("ar", prompt, profile_stages=False, **opts)
        profiled = rt.generate("ar", prompt, profile_stages=True, **opts)
        torch.testing.assert_close(plain.output_ids, profiled.output_ids)
        self.assertEqual(plain.acceptance_lengths, [1] * 4)
        self.assertEqual(profiled.acceptance_lengths, plain.acceptance_lengths)
        profile = profiled.stage_profile
        self.assertEqual(profile["num_cycles"], 4)
        self.assertEqual(profile["totals"]["draft_gpu_ms"], 0.0)
        self.assertGreater(profile["totals"]["verification_gpu_ms"], 0.0)

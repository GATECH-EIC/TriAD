import hashlib
import json
import sys
import tempfile
import unittest
from contextlib import redirect_stderr
from io import StringIO
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

from triad_eval.assets import MODELS, resolve_model
from triad_eval.metrics import summarize


class PublicInterfaceTest(unittest.TestCase):
    def test_ar_rejects_draft_options_before_resolving_models(self):
        from triad_eval.__main__ import main

        for option in ["--draft-model", "--draft-revision"]:
            with self.subTest(option=option), redirect_stderr(StringIO()) as output:
                with self.assertRaises(SystemExit) as err:
                    main(["--method", "ar", "--prompt", "test", option, "not-needed"])
                self.assertEqual(err.exception.code, 2)
                self.assertIn("--method ar uses only --base-model", output.getvalue())

    def test_verify_draft_requires_explicit_triad_draft(self):
        from triad_eval.__main__ import main

        for options in (["--method", "triad"], ["--method", "dflash", "--draft-model", "local"]):
            with self.subTest(options=options), redirect_stderr(StringIO()) as output:
                with self.assertRaises(SystemExit):
                    main(["--verify-draft", "--prompt", "test", *options])
                self.assertIn("explicit --draft-model", output.getvalue())

    def test_verify_draft_rejects_nonmatching_stage_layout_before_hashing(self):
        from triad_eval.__main__ import _draft_identity
        from triad_eval.triad import SecondFfnStage

        stages = []
        for i in range(20, 36, 2):
            stage = SecondFfnStage.__new__(SecondFfnStage)
            stage.first, stage.count = i, 2
            stages.append(stage)
        fake_last = stages[:-1] + [SimpleNamespace(first=34, count=2)]
        for wrong in (stages[:-1], stages[::-1], fake_last):
            with self.assertRaisesRegex(ValueError, "eight TriAD draft pairs"):
                _draft_identity(SimpleNamespace(stages=wrong), None)
        stages[-1].count = 1
        with self.assertRaisesRegex(ValueError, "eight TriAD draft pairs"):
            _draft_identity(SimpleNamespace(stages=stages), None)

    def test_draft_proof_and_identity_on_disk_before_prepare(self):
        from triad_eval.__main__ import main
        from triad_eval.triad import SecondFfnStage

        runtime = MagicMock()
        pairs = [[i, i + 1] for i in range(20, 36, 2)]
        stages = [SecondFfnStage.__new__(SecondFfnStage) for _ in pairs]
        for (first, _), stage in zip(pairs, stages):
            stage.first, stage.count = first, 2
        runtime.drafter.stages = stages
        torch, models = MagicMock(), MagicMock()
        torch.cuda.get_device_capability.return_value = (9, 0)
        torch.cuda.get_device_name.return_value = "NVIDIA H200"
        torch.cuda.get_device_properties.return_value.uuid = "GPU-test"
        torch.__version__, torch.version.cuda = "test", "test"
        torch.get_num_threads.return_value = 8
        models.AutoConfig.from_pretrained.return_value = SimpleNamespace(
            model_type="qwen3",
            layer_types=["full_attention"],
            vocab_size=10,
        )
        models.AutoTokenizer.from_pretrained.return_value.eos_token_id = 1
        proof = {"checked": True}
        checker = MagicMock(return_value=proof)
        mods = {
            "torch": torch,
            "transformers": models,
            "triad_eval.draft_check": SimpleNamespace(verify_draft=checker),
        }
        with tempfile.TemporaryDirectory() as folder:
            draft, out = Path(folder), Path(folder) / "result"
            files = (
                "adapter_model.safetensors",
                "adapter_config.json",
                "draft_training_config.json",
            )
            for name in files:
                (draft / name).write_bytes(name.encode())

            def prepare():
                self.assertEqual(json.loads((out / "draft-check.json").read_text()), proof)
                cfg = json.loads((out / "run.json").read_text())
                self.assertEqual(
                    cfg["draft_sha256"], {n: hashlib.sha256(n.encode()).hexdigest() for n in files}
                )
                self.assertEqual(cfg["draft_architecture"], "triad_tail_pairs_seq")
                self.assertEqual(cfg["layer_pairs"], pairs)
                self.assertEqual(cfg["norm_policy"], "merged_norm_trained")
                self.assertEqual(cfg["gpu_uuid"], "GPU-test")
                self.assertEqual(cfg["verifier"], "Qwen3ForCausalLM/sdpa")
                self.assertEqual(cfg["draft_policy"], "paired_packed_triton_overlay")
                raise RuntimeError("fixture stops before GPU preparation")

            runtime.prepare.side_effect = prepare
            with (
                patch.dict(sys.modules, mods),
                patch("triad_eval.__main__.resolve_model", return_value=draft),
                patch("triad_eval.__main__.version", return_value="test"),
                patch(
                    "triad_eval.workload.load_requests",
                    return_value=[{"input_token_ids": [1, 2], "request_key": "tiny:0"}],
                ),
                patch("triad_eval.triad.build_triad", return_value=runtime),
                self.assertRaisesRegex(RuntimeError, "fixture stops"),
            ):
                main(
                    [
                        "--method",
                        "triad",
                        "--draft-model",
                        folder,
                        "--verify-draft",
                        "--prompt",
                        "test",
                        "--output-dir",
                        str(out),
                    ]
                )
            target = models.AutoModelForCausalLM.from_pretrained().cuda().eval().requires_grad_()
            checker.assert_called_once_with(target, runtime.drafter, draft, [1, 2])

    def test_historical_prompt_digest(self):
        from triad_eval.workload import prompt_sha256

        self.assertEqual(
            prompt_sha256([1, 2, 3]),
            "a36b1f2c3f84522dd1005145646617d7054c0851e97c72a039c0bdfac9fa07f3",
        )

    def test_local_or_pinned_hub(self):
        with tempfile.TemporaryDirectory() as folder:
            self.assertEqual(resolve_model(folder, offline=True), Path(folder).resolve())
            with self.assertRaises(ValueError):
                resolve_model(folder, revision="not-used")
            with self.assertRaises(ValueError):
                resolve_model(Path(folder) / "absent")
            model, rev = MODELS["triad"]
            with patch("huggingface_hub.snapshot_download", return_value=folder) as download:
                self.assertEqual(resolve_model(model, offline=True), Path(folder))
                self.assertEqual(download.call_args.kwargs["revision"], rev)
                self.assertTrue(download.call_args.kwargs["local_files_only"])
                resolve_model(model, revision="custom-revision")
                self.assertEqual(download.call_args.kwargs["revision"], "custom-revision")

    def test_weights_for_speed_commitment_and_gpu_stages(self):
        def row(tokens, seconds, commits, verify):
            return dict(
                dataset="gsm8k",
                output_tokens=tokens,
                decode_seconds=seconds,
                committed=commits,
                profile_steps=len(commits),
                plain_profile_match=True,
                profile_ms=dict(
                    draft_gpu_ms=0.0,
                    verification_gpu_ms=verify,
                    postprocess_gpu_ms=0.0,
                    cycle_gpu_ms=verify,
                ),
            )

        r = summarize([row(5, 0.5, [4], 6.0), row(3, 1.2, [1, 1], 14.0)])["gsm8k"]
        self.assertAlmostEqual(r["tok_s"], 4.0)
        self.assertEqual(r["committed_per_step"], 2.5)
        self.assertEqual(r["pooled_committed_per_step"], 2.0)
        self.assertAlmostEqual(r["verification_gpu_ms"], 20 / 3)

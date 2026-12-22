import hashlib
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from triad_eval.workload import TASKS, _fixture, load_requests, sampling_seed


class Tokenizer:
    def apply_chat_template(self, messages, **options):
        assert options == dict(tokenize=False, add_generation_prompt=True, enable_thinking=False)
        return "|".join(m["content"] for m in messages)

    def encode(self, text, add_special_tokens=False):
        assert not add_special_tokens
        return list(text.encode())


class WorkloadTests(unittest.TestCase):
    def test_prompt_and_seed(self):
        (r,) = load_requests(Tokenizer(), prompt="hello")
        self.assertEqual(r["input_token_ids"], list(b"hello"))
        self.assertEqual(r["request_key"], "custom:0:0")
        self.assertEqual(sampling_seed("gsm8k:2:0"), 8140706407004563810)
        self.assertNotEqual(sampling_seed("a:0:0"), sampling_seed("a:0:1"))

    def test_offline_files(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "data"
            path.write_text('{"messages":[{"role":"user","content":"hi"}]}\n{"prompt":"bye"}\n')
            rows = load_requests(Tokenizer(), jsonl=path)
            self.assertEqual([r["input_token_ids"] for r in rows], [list(b"hi"), list(b"bye")])
            for r in rows:
                r["dataset"] = "gsm8k"
                r["prompt_sha256"] = hashlib.sha256(
                    json.dumps(r["input_token_ids"]).encode()
                ).hexdigest()
            path.write_text(json.dumps({"requests": rows}))
            self.assertEqual(
                load_requests(None, bundle=path, task="gsm8k", limit=1)[0]["request_key"],
                "custom:0:0",
            )
            rows[0]["input_token_ids"][0] += 1
            path.write_text(json.dumps({"requests": rows}))
            with self.assertRaisesRegex(ValueError, "fingerprint"):
                load_requests(None, bundle=path)

    def test_named_turns_use_same_history(self):
        raw = {"prompt_id": "test", "prompt": ["first", "second"]}
        ids = [list(b"first"), list(b"first|frozen answer|second")]
        keys = [f"mt-bench:test:{i}" for i in range(2)]
        hashes = {k: hashlib.sha256(json.dumps(a).encode()).hexdigest() for k, a in zip(keys, ids)}
        fixtures = {
            "prompt_hashes.json": hashes,
            "mt_bench_history.json": {keys[0]: "frozen answer"},
        }
        with (
            patch("triad_eval.workload._fixture", fixtures.__getitem__),
            patch("triad_eval.workload._source_rows", return_value=iter([raw])),
        ):
            rows = load_requests(Tokenizer(), task="mt-bench", limit=2)
        self.assertEqual([r["input_token_ids"] for r in rows], ids)

    def test_release_fingerprints(self):
        counts = dict(zip(TASKS, (100, 100, 30, 100, 100, 100, 160)))
        hashes = _fixture("prompt_hashes.json")
        self.assertEqual({t: sum(k.startswith(t + ":") for k in hashes) for t in TASKS}, counts)
        self.assertEqual(
            set(_fixture("mt_bench_history.json")),
            {k for k in hashes if k.startswith("mt-bench:") and k.endswith(":0")},
        )

    def test_bad_inputs(self):
        with self.assertRaisesRegex(ValueError, "choose one"):
            load_requests(Tokenizer(), prompt="test", task="gsm8k")
        with self.assertRaisesRegex(ValueError, "positive"):
            load_requests(Tokenizer(), prompt="test", limit=0)
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "bad.jsonl"
            p.write_text('{"input_token_ids":[true]}')
            with self.assertRaisesRegex(ValueError, "nonnegative"):
                load_requests(None, jsonl=p)
            p.write_text('{"request_key":"a","prompt":"x"}\n' * 2)
            with self.assertRaisesRegex(ValueError, "duplicate"):
                load_requests(Tokenizer(), jsonl=p)

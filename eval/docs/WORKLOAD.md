# What gets timed?

`--task all` uses **610 questions / 690 requests**. Each method and temperature sees the same prompts in the same order. Prefill is separate; this is a **generation-speed** benchmark, not an accuracy grader. No dataset-provided test code or dataset loading scripts are executed.

| Task | Pinned dataset (split) | Questions / requests |
|---|---|---:|
| gsm8k | [openai/gsm8k](https://huggingface.co/datasets/openai/gsm8k/tree/cc7b047b6e5bb11b4f1af84efc572db110a51b3c) (main/test) | 100 / 100 |
| math500 | [HuggingFaceH4/MATH-500](https://huggingface.co/datasets/HuggingFaceH4/MATH-500/tree/6e4ed1a2a79af7d8630a6b768ec859cb5af4d3be) (test) | 100 / 100 |
| aime25 | [MathArena/aime_2025](https://huggingface.co/datasets/MathArena/aime_2025/tree/87387eacfd8461d7b3bf33319653eaa6d3e3eba2) (train) | 30 / 30 |
| humaneval | [openai/openai_humaneval](https://huggingface.co/datasets/openai/openai_humaneval/tree/7dce6050a7d6d172f3cc5c32aa97f52fa1a2e544) (test) | 100 / 100 |
| mbpp | [google-research-datasets/mbpp](https://huggingface.co/datasets/google-research-datasets/mbpp/tree/4bb6404fdc6cacfda99d4ac4205087b89d32030c) (sanitized/test) | 100 / 100 |
| livecodebench | [livecodebench/code_generation_lite](https://huggingface.co/datasets/livecodebench/code_generation_lite/tree/0fe84c3912ea0c4d4a78037083943e8f0c4dd505) (release v6, six JSONL shards) | 100 / 100 |
| mt-bench | [HuggingFaceH4/mt_bench_prompts](https://huggingface.co/datasets/HuggingFaceH4/mt_bench_prompts/tree/e3a795c5e9a82ee40611c416b8a7786c73198991) (train) | 80 / 160 |

**Selection.** For each source independently, sort the indices from `random.Random(0).sample(range(N), min(100, N))`. Format the selected rows, apply the Qwen3 chat template with thinking disabled, then verify each token sequence against its historical SHA-256. `--limit` truncates the resulting **requests per task**, not the population before sampling. Named tasks fail rather than report historical timings with the wrong tokenizer. For different prompt templates or tokenizers, use custom input instead. These inputs reproduce this benchmark, not necessarily an upstream paper’s test set.

**MT-Bench.** Both turns are separate prefilled requests. Turn two contains the **same original Qwen3-8B autoregressive first reply** for every method; it never uses the current draft's output. Only those 80 benchmark-generated first replies and 690 prompt hashes ship here; questions, solutions, upstream tests and model weights do not. The reply fixture is context, not a set of endorsed or correct answers. Refer to the linked upstream cards and original sources for dataset terms; this project's software license does not relicense the datasets.

**Fetch once.** The loader reads ordinary Parquet/JSONL files pinned by commit, using the Hugging Face cache. Set `HF_HOME` before running to choose a large disk. The six LiveCodeBench files alone total about **4.5 GB**; they include test data which this benchmark ignores. With the files cached, named tasks can be used offline.

**Custom / already-frozen input.** A JSONL file takes one object per request. Supply `prompt`, `messages` (chat format) or `input_token_ids` (already includes chat template and generation prompt). Explicit, unique `request_key` values keep sampling seeds stable if the file is reordered. For example:

```jsonl
{"request_key":"demo:0:0","prompt":"Explain why ice floats."}
{"request_key":"demo:1:0","messages":[{"role":"user","content":"What is a prime number?"}]}
```

`--bundle PATH` reads the historical offline `bundle.json` format: an object with a `requests` array of `{dataset, request_key, input_token_ids}` objects. Stored `prompt_sha256` values, when present, are checked against SHA-256 of Python’s default JSON representation of the token list. No question download or tokenization is needed. Treat pretokenized input as specific to its tokenizer. Never load untrusted pickle or model code to prepare tasks.

**Release fixtures (SHA-256, exact file bytes):**

```text
f282be27281b2daf48424188810e08178928d3e42ec0c8a2d8e959cd60161bdb  triad_eval/data/prompt_hashes.json
fa306d4102f2cb2db9b2dd597fc00a92db1c7c515be60ca7756fd0f10b998e18  triad_eval/data/mt_bench_history.json
```

Validation of this release compared all 690 reconstructed request keys and token arrays, in order, with the measured Qwen3-8B bundle. Six tasks were read from the cached pinned Hub data files; LiveCodeBench used the question-only copy of the six pinned JSONL shards retained by the original run.

To prepare a minimal transferable input once, write just the public loader's three output fields on the machine with the data and then pass the resulting `--bundle` on offline machines. Keep locally prepared inputs subject to the underlying datasets' terms rather than publishing bundles by default:

```python
import json
from pathlib import Path
from transformers import AutoTokenizer
from triad_eval.workload import load_requests

tok = AutoTokenizer.from_pretrained(
    "Qwen/Qwen3-8B", revision="b968826d9c46dd6066d109eabc6255188de91218"
)
rows = load_requests(tok, task="all")
Path("bundle.json").write_text(json.dumps({"requests": rows}))
```

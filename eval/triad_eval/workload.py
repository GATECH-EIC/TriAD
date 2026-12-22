"""Load public benchmark inputs. Data and tests in benchmark datasets are never executed."""

import hashlib
import itertools
import json
import random
from collections import Counter
from importlib.resources import files
from pathlib import Path

# Hub repo, immutable revision, data file(s), full population before sampling.
SOURCES = {
    "gsm8k": (
        "openai/gsm8k",
        "cc7b047b6e5bb11b4f1af84efc572db110a51b3c",
        ["main/test-00000-of-00001.parquet"],
        1319,
    ),
    "math500": (
        "HuggingFaceH4/MATH-500",
        "6e4ed1a2a79af7d8630a6b768ec859cb5af4d3be",
        ["test.jsonl"],
        500,
    ),
    "aime25": (
        "MathArena/aime_2025",
        "87387eacfd8461d7b3bf33319653eaa6d3e3eba2",
        ["data/train-00000-of-00001.parquet"],
        30,
    ),
    "humaneval": (
        "openai/openai_humaneval",
        "7dce6050a7d6d172f3cc5c32aa97f52fa1a2e544",
        ["openai_humaneval/test-00000-of-00001.parquet"],
        164,
    ),
    "mbpp": (
        "google-research-datasets/mbpp",
        "4bb6404fdc6cacfda99d4ac4205087b89d32030c",
        ["sanitized/test-00000-of-00001.parquet"],
        257,
    ),
    "livecodebench": (
        "livecodebench/code_generation_lite",
        "0fe84c3912ea0c4d4a78037083943e8f0c4dd505",
        ["test.jsonl", *(f"test{i}.jsonl" for i in range(2, 7))],
        1055,
    ),
    "mt-bench": (
        "HuggingFaceH4/mt_bench_prompts",
        "e3a795c5e9a82ee40611c416b8a7786c73198991",
        ["data/train-00000-of-00001-67c6c9fef07685a3.parquet"],
        80,
    ),
}
TASKS = tuple(SOURCES)


def sampling_seed(request_key):
    raw = hashlib.sha256(("0:" + request_key).encode()).digest()
    return int.from_bytes(raw[:8], "big") % (2**63 - 1)


def _fixture(name):
    return json.loads(files("triad_eval").joinpath("data", name).read_text(encoding="utf-8"))


def _jsonl(path):
    with Path(path).open(encoding="utf-8") as stream:
        for n, line in enumerate(stream, 1):
            if line.strip():
                try:
                    yield json.loads(line)
                except ValueError as exc:
                    raise ValueError(f"{path}:{n}: invalid JSON") from exc


def _source_rows(task, offline):
    from huggingface_hub import hf_hub_download

    repo, revision, names, _ = SOURCES[task]
    for name in names:
        path = hf_hub_download(
            repo, name, repo_type="dataset", revision=revision, local_files_only=offline
        )
        if name.endswith(".parquet"):
            import pyarrow.parquet as pq

            yield from pq.read_table(path).to_pylist()
        else:
            yield from _jsonl(path)


def _turns(task, row):
    if task in ("gsm8k", "math500", "aime25"):
        problem = row["question" if task == "gsm8k" else "problem"]
        return [
            problem + "\nPlease reason step by step, and put your final answer within \\boxed{}."
        ]
    if task == "humaneval":
        return [
            "Write a solution to the following problem and make sure that it passes the tests:\n```python\n"
            + row["prompt"]
            + "\n```"
        ]
    if task == "mbpp":
        return [row["prompt"]]
    if task == "mt-bench":
        return row["prompt"]
    header = (
        "You are an expert Python programmer. You will be given a question (problem specification) "
        "and will generate a correct Python program that matches the specification and passes all tests. "
        "You will NOT return anything except for the program"
    )
    starter = row.get("starter_code")
    style = (
        "Use the following code structure:"
        if starter
        else "Write your code in the following format:"
    )
    return [
        f"{header}\n\n### Question:\n{row['question_content']}\n\n### Format: {style}\n"
        f"```python\n{starter or '# YOUR CODE HERE'}\n```\n\n### Answer: (use the provided format with backticks)"
    ]


def _encode(tokenizer, messages):
    if (
        not isinstance(messages, list)
        or not messages
        or any(
            not isinstance(m, dict)
            or m.get("role") not in ("user", "assistant", "system")
            or not isinstance(m.get("content"), str)
            or not m["content"].strip()
            for m in messages
        )
    ):
        raise ValueError("messages must be a nonempty list of {role, content} objects")
    text = tokenizer.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True, enable_thinking=False
    )
    return tokenizer.encode(text, add_special_tokens=False)


def prompt_sha256(ids):
    """Use the original bundle's JSON encoding (including the default separators)."""
    return hashlib.sha256(json.dumps(ids).encode()).hexdigest()


def _request(dataset, key, ids, expected=None):
    if not isinstance(dataset, str) or not dataset or not isinstance(key, str) or not key:
        raise ValueError("dataset and request_key must be nonempty strings")
    if not isinstance(ids, list) or not ids or any(type(i) is not int or i < 0 for i in ids):
        raise ValueError(f"{key}: input_token_ids must be a nonempty array of nonnegative integers")
    if expected is not None and prompt_sha256(ids) != expected:
        raise ValueError(
            f"{key}: prompt fingerprint differs; check base tokenizer, revision and chat template"
        )
    return {"dataset": dataset, "request_key": key, "input_token_ids": ids}


def _named(task, tokenizer, offline):
    """Rebuild exactly the original request order and fail closed if tokenization drifts."""
    population = SOURCES[task][-1]
    indices = sorted(random.Random(0).sample(range(population), min(100, population)))
    selected = set(indices)
    hashes = _fixture("prompt_hashes.json")
    history = _fixture("mt_bench_history.json") if task == "mt-bench" else {}
    for i, row in enumerate(_source_rows(task, offline)):
        if i not in selected:
            continue
        identifier = next(
            (row[k] for k in ("task_id", "question_id", "prompt_id", "id") if k in row), i
        )
        turns = _turns(task, row)
        expected_turns = 2 if task == "mt-bench" else 1
        if len(turns) != expected_turns:
            raise ValueError(f"{task}:{identifier}: unexpected turn count")
        messages = []
        for j, turn in enumerate(turns):
            key = f"{task}:{identifier}:{j}"
            if j:
                messages.append(
                    {"role": "assistant", "content": history[f"{task}:{identifier}:{j - 1}"]}
                )
            messages.append({"role": "user", "content": turn})
            yield _request(task, key, _encode(tokenizer, messages), hashes[key])
        selected.remove(i)
        if not selected:
            return
    raise ValueError(f"{task}: upstream data ended before all selected questions were found")


def load_requests(
    tokenizer, *, prompt=None, jsonl=None, bundle=None, task=None, limit=None, offline=False
):
    """Load one input source; limit is per task, counted in requests (not questions)."""
    if limit is not None and (type(limit) is not int or limit < 1):
        raise ValueError("limit must be a positive integer")
    if task is not None and task not in (*TASKS, "all"):
        raise ValueError(f"unknown task: {task}")
    if sum(v is not None for v in (prompt, jsonl, bundle)) > 1 or (
        task and (prompt is not None or jsonl is not None)
    ):
        raise ValueError(
            "choose one of prompt, jsonl, bundle, or task; task can also filter a bundle"
        )
    if prompt is not None:
        return [
            _request(
                "custom", "custom:0:0", _encode(tokenizer, [{"role": "user", "content": prompt}])
            )
        ]
    if bundle is None and jsonl is None:
        if not task:
            raise ValueError("provide a prompt, jsonl, bundle, or named task")
        tasks = TASKS if task == "all" else (task,)
        return [r for t in tasks for r in itertools.islice(_named(t, tokenizer, offline), limit)]

    if bundle is not None:
        data = json.loads(Path(bundle).read_text(encoding="utf-8"))
        if not isinstance(data, dict) or not isinstance(data.get("requests"), list):
            raise ValueError("bundle must be an object with a requests array")
        rows = data["requests"]
    else:
        rows = _jsonl(jsonl)
    result, seen, counts = [], set(), Counter()
    for i, row in enumerate(rows):
        if not isinstance(row, dict):
            raise ValueError(f"request {i} must be an object")
        name = row["dataset"] if bundle is not None else row.get("dataset", "custom")
        if task not in (None, "all", name) or (limit and counts[name] >= limit):
            continue
        key = row["request_key"] if bundle is not None else row.get("request_key", f"{name}:{i}:0")
        if "input_token_ids" in row:
            ids = row["input_token_ids"]
        elif bundle is not None:
            raise ValueError(f"{key}: frozen bundle requires input_token_ids")
        elif ("messages" in row) != ("prompt" in row):
            msgs = (
                row["messages"]
                if "messages" in row
                else [{"role": "user", "content": row["prompt"]}]
            )
            ids = _encode(tokenizer, msgs)
        else:
            raise ValueError(f"{key}: expected prompt, messages or input_token_ids")
        result.append(_request(name, key, ids, row.get("prompt_sha256")))
        if key in seen:
            raise ValueError(f"duplicate request_key: {key}")
        seen.add(key)
        counts[name] += 1
    if not result:
        raise ValueError("no matching requests")
    return result

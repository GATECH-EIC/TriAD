"""Run one method and temperature per process so graphs and GPU memory are isolated."""

import argparse
import hashlib
import json
import math
import time
from datetime import datetime, timezone
from importlib.metadata import version
from pathlib import Path

from .assets import MODELS, resolve_model
from .metrics import request_metrics, summarize


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--method", required=True, choices=("ar", "triad", "dflash", "eagle3"))
    p.add_argument(
        "--base-model", default=MODELS["base"][0], help="Qwen3 target: Hub ID or local directory"
    )
    p.add_argument(
        "--draft-model",
        help="Compatible Hub ID or local directory (default: pinned checkpoint for method)",
    )
    p.add_argument(
        "--base-revision", help="Git revision for a Hub ID; known checkpoints are pinned by default"
    )
    p.add_argument("--draft-revision")
    p.add_argument(
        "--verify-draft",
        action="store_true",
        help="Check an explicit TriAD draft (weights and unpacked SDPA logits) before graph "
        "preparation or timing; writes draft-check.json",
    )
    p.add_argument(
        "--offline",
        action="store_true",
        help="Use only local files or previously cached Hub snapshots",
    )
    src = p.add_mutually_exclusive_group()
    src.add_argument("--prompt", help="Single user message (thinking disabled)")
    src.add_argument(
        "--jsonl", type=Path, help="One prompt, messages list, or tokenized request per line"
    )
    src.add_argument(
        "--bundle", type=Path, help="Frozen historical bundle.json, directly using its token IDs"
    )
    p.add_argument(
        "--task",
        choices=(
            "all",
            "gsm8k",
            "math500",
            "aime25",
            "humaneval",
            "mbpp",
            "livecodebench",
            "mt-bench",
        ),
        help="Pinned public workload, or filter for --bundle",
    )
    p.add_argument("--limit", type=int, help="Maximum requests per task")
    p.add_argument("--temperature", type=float, choices=(0.0, 1.0), default=0.0)
    p.add_argument("--max-new-tokens", type=int, default=2048)
    p.add_argument(
        "--capacity",
        type=int,
        default=4352,
        help="KV capacity, a multiple of 128 (must fit prompt + output + 16)",
    )
    p.add_argument("--warmup-seconds", type=float, default=60.0)
    p.add_argument(
        "--output-dir",
        type=Path,
        help="New directory for run.json, requests.jsonl and summary.json",
    )
    p.add_argument(
        "--show-text", action="store_true", help="Print decoded answers as well as speeds"
    )
    return p


def _draft_identity(drafter, draft):
    from .triad import SecondFfnStage

    # the architecture is read from the built stages
    stages = list(drafter.stages)
    pairs = [[i, i + 1] for i in range(20, 36, 2)]
    if len(stages) != len(pairs) or not all(
        isinstance(stage, SecondFfnStage) and stage.first == first and stage.count == 2
        for stage, (first, _) in zip(stages, pairs)
    ):
        raise ValueError("--verify-draft requires eight TriAD draft pairs on layers 20–35")
    hashes = {}
    for name in ("adapter_model.safetensors", "adapter_config.json", "draft_training_config.json"):
        with (draft / name).open("rb") as f:
            hashes[name] = hashlib.file_digest(f, "sha256").hexdigest()
    return dict(
        draft_architecture="triad_tail_pairs_seq",
        layer_pairs=pairs,
        norm_policy="merged_norm_trained",
        draft_sha256=hashes,
    )


def main(argv=None):
    p = parser()
    a = p.parse_args(argv)
    if a.verify_draft and (a.method != "triad" or not a.draft_model):
        p.error("--verify-draft requires --method triad and an explicit --draft-model")
    if a.method == "ar" and (a.draft_model is not None or a.draft_revision is not None):
        p.error("--method ar uses only --base-model, not --draft-model or --draft-revision")
    if a.task and (a.prompt is not None or a.jsonl):
        p.error("--task cannot be combined with --prompt or --jsonl")
    if a.prompt is None and not (a.jsonl or a.bundle or a.task):
        p.error("provide --prompt, --jsonl, --bundle, or --task")
    if (
        a.max_new_tokens < 2
        or a.capacity < 128
        or a.capacity % 128
        or a.max_new_tokens + 17 > a.capacity
        or not math.isfinite(a.warmup_seconds)
        or a.warmup_seconds < 0
        or (a.limit is not None and a.limit < 1)
    ):
        p.error("inconsistent token budget, capacity, limit or warmup")
    import torch
    from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer

    from .workload import load_requests, prompt_sha256, sampling_seed

    if not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] < 8:
        p.error("a CUDA GPU with native BF16 support (SM80 or later) is required")
    torch.set_num_threads(8)
    torch.manual_seed(0)
    base = resolve_model(a.base_model, revision=a.base_revision, offline=a.offline)
    draft_id = draft = None
    if a.method != "ar":
        draft_id = a.draft_model or MODELS[a.method][0]
        draft = resolve_model(draft_id, revision=a.draft_revision, offline=a.offline)
    cfg = AutoConfig.from_pretrained(base, local_files_only=True, trust_remote_code=False)
    if cfg.model_type != "qwen3" or any(t != "full_attention" for t in cfg.layer_types):
        p.error("only full-attention Qwen3 text checkpoints are supported")
    tokenizer = AutoTokenizer.from_pretrained(base, local_files_only=True, trust_remote_code=False)
    eos = tokenizer.eos_token_id
    if not isinstance(eos, int):
        p.error("base tokenizer must declare an EOS token")
    requests = load_requests(
        tokenizer,
        prompt=a.prompt,
        jsonl=a.jsonl,
        bundle=a.bundle,
        task=a.task,
        limit=a.limit,
        offline=a.offline,
    )
    if not requests:
        p.error("workload is empty")
    for r in requests:
        ids = r["input_token_ids"]
        if not ids or len(ids) + a.max_new_tokens + 16 > a.capacity:
            p.error(f"{r['request_key']}: KV capacity must cover prompt + max-new-tokens + 16")
        if any(type(i) is not int or not 0 <= i < cfg.vocab_size for i in ids):
            p.error(f"{r['request_key']}: invalid token ID for this base model")
    out = a.output_dir or Path("results") / datetime.now(timezone.utc).strftime(
        f"%Y%m%dT%H%M%S%fZ-{a.method}"
    )
    out.mkdir(parents=True, exist_ok=False)
    config = dict(
        method=a.method,
        temperature=a.temperature,
        base_model=a.base_model,
        draft_model=draft_id,
        resolved_base=str(base),
        resolved_draft=str(draft) if draft is not None else None,
        base_revision=a.base_revision or dict(MODELS.values()).get(a.base_model),
        draft_revision=a.draft_revision or dict(MODELS.values()).get(draft_id),
        gpu=torch.cuda.get_device_name(),
        torch=torch.__version__,
        transformers=version("transformers"),
        triton=version("triton"),
        cuda=torch.version.cuda,
        cpu_threads=torch.get_num_threads(),
        verifier="Qwen3ForCausalLM/sdpa",
        draft_policy={"ar": None, "triad": "paired_packed_triton_overlay"}.get(a.method, a.method),
        dtype="bfloat16",
        batch_size=1,
        query_width=1 if a.method == "ar" else 16,
        capacity=a.capacity,
        max_new_tokens=a.max_new_tokens,
        warmup_seconds=a.warmup_seconds,
        requests=len(requests),
        task=a.task,
        bundle=str(a.bundle) if a.bundle else None,
        limit=a.limit,
    )
    if not a.verify_draft:
        (out / "run.json").write_text(json.dumps(config, indent=2) + "\n")
    print(
        f"Preparing {a.method} (T={a.temperature:g}, {len(requests)} requests) -> {out}", flush=True
    )
    target = (
        AutoModelForCausalLM.from_pretrained(
            base,
            dtype=torch.bfloat16,
            attn_implementation="sdpa",
            local_files_only=True,
            trust_remote_code=False,
            use_safetensors=True,
        )
        .cuda()
        .eval()
        .requires_grad_(False)
    )
    kwargs = dict(
        capacity=a.capacity,
        buckets=list(range(128, a.capacity + 1, 128)),
        temperature=a.temperature,
    )
    with (
        torch.inference_mode(),
        torch._dynamo.config.patch(
            suppress_errors=False,
            fail_on_recompile_limit_hit=True,
            recompile_limit=256,
            accumulated_recompile_limit=2048,
        ),
    ):
        if a.method == "triad":
            from .triad import build_triad

            runtime = build_triad(target, draft, **kwargs)
        else:
            from .baselines import build_baseline

            runtime = build_baseline(a.method, target, draft, **kwargs)
        if a.verify_draft:
            from .draft_check import verify_draft

            config.update(_draft_identity(runtime.drafter, draft))
            properties = torch.cuda.get_device_properties(torch.cuda.current_device())
            uuid = getattr(properties, "uuid", None)
            config["gpu_uuid"] = str(uuid) if uuid is not None else None
            proof = verify_draft(target, runtime.drafter, draft, requests[0]["input_token_ids"])
            (out / "draft-check.json").write_text(
                json.dumps(proof, indent=2, allow_nan=False) + "\n"
            )
            (out / "run.json").write_text(json.dumps(config, indent=2) + "\n")
        runtime.prepare()

        def generate(r, *, profile, budget):
            ids = torch.tensor([r["input_token_ids"]], dtype=torch.long, device="cuda")
            return runtime.generate(
                a.method,
                ids,
                max_new_tokens=budget,
                eos_token_id=eos,
                profile_stages=profile,
                sampling_seed=sampling_seed(r["request_key"]) if a.temperature else None,
            )

        with torch.compiler.set_stance("fail_on_recompile"):
            start, n = time.monotonic(), 0
            while a.warmup_seconds and (n < 2 or time.monotonic() - start < a.warmup_seconds):
                generate(
                    requests[n % len(requests)],
                    profile=bool(n % 2),
                    budget=min(128, a.max_new_tokens),
                )
                n += 1
            rows = []
            with (out / "requests.jsonl").open("x") as f:
                for r in requests:
                    plain = generate(r, profile=False, budget=a.max_new_tokens)
                    prof = generate(r, profile=True, budget=a.max_new_tokens)
                    # AR has no draft/acceptance: a greedy plain/profile token mismatch can only come from
                    # run-to-run numerics of the target (separately captured graphs), so it is recorded
                    # (plain_profile_match=false) instead of aborting; timing uses the plain replay.
                    row = request_metrics(plain, prof, greedy=a.temperature == 0 and a.method != "ar")
                    row.update(
                        dataset=r["dataset"],
                        request_key=r["request_key"],
                        input_tokens=plain.num_input_tokens,
                        prompt_sha256=prompt_sha256(r["input_token_ids"]),
                    )
                    print(json.dumps(row, allow_nan=False), file=f, flush=True)
                    rows.append(row)
                    if a.show_text:
                        print(
                            tokenizer.decode(
                                plain.output_ids[0, plain.num_input_tokens :].tolist(),
                                skip_special_tokens=True,
                            ),
                            flush=True,
                        )
    summary = summarize(rows)
    (out / "summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()

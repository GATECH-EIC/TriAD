"""Multi-concurrency benchmark: AR / DFlash-b16 / TriAD at several batch sizes on ONE GPU.

One process loads the target once (plus the DFlash and TriAD drafts), then for each batch size B
and each method builds a BatchedRuntime, captures its graphs, runs a short discarded warm-up and
serves the whole workload with continuous batching (plain replay = timing; optionally a second
stage-profiled pass for draft/verify ms). Order is interleaved per B (AR, DFlash, TriAD) so slow
drift affects all methods alike. A discarded AR warm-up pass at the smallest B runs first.

usage: triad-eval-concurrency --base-model DIR --triad-draft DIR --dflash-draft DIR \
         --bundle bundle.json --task gsm8k --batch-sizes 1,2,4,8,16 --output-dir OUT
"""

import argparse
import gc
import json
import time
from pathlib import Path


def parser():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--base-model", required=True)
    p.add_argument("--triad-draft")
    p.add_argument("--dflash-draft")
    p.add_argument("--methods", default="ar,dflash,triad")
    p.add_argument("--batch-sizes", default="1,2,4,8,16")
    p.add_argument("--bundle", type=Path, required=True)
    p.add_argument("--task", required=True)
    p.add_argument("--limit", type=int)
    p.add_argument("--temperature", type=float, choices=(0.0, 1.0), default=0.0)
    p.add_argument("--max-new-tokens", type=int, default=2048)
    p.add_argument("--capacity", type=int, default=4352)
    p.add_argument("--warmup-requests", type=int, default=2,
                   help="per (method,B): this many x B requests at 128 new tokens, discarded")
    p.add_argument("--initial-ar-warmup", type=int, default=20,
                   help="requests of a discarded AR pass (smallest B) before any measurement; 0=off")
    p.add_argument("--no-profile", action="store_true", help="skip the stage-profiled second pass")
    p.add_argument("--no-compile", action="store_true")
    p.add_argument("--output-dir", type=Path, required=True)
    return p


def main(argv=None):
    a = parser().parse_args(argv)
    methods = a.methods.split(",")
    sizes = [int(x) for x in a.batch_sizes.split(",")]
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    from .batched import BatchedRuntime, run_pass, summarize_pass, write_json
    from .workload import load_requests

    torch.set_num_threads(8)
    torch.manual_seed(0)
    tok = AutoTokenizer.from_pretrained(a.base_model, local_files_only=True)
    eos = tok.eos_token_id
    requests = load_requests(tok, prompt=None, jsonl=None, bundle=a.bundle, task=a.task,
                             limit=a.limit, offline=True)
    a.output_dir.mkdir(parents=True, exist_ok=True)
    target = AutoModelForCausalLM.from_pretrained(
        a.base_model, dtype=torch.bfloat16, attn_implementation="sdpa", local_files_only=True,
        use_safetensors=True).cuda().eval().requires_grad_(False)
    drafter = dflash = None
    if "triad" in methods:
        from .triad import TriADDraft

        drafter = TriADDraft(target, a.triad_draft).eval()
    if "dflash" in methods:
        from .dflash import DFlashDraftModel

        dflash, info = DFlashDraftModel.from_pretrained(
            a.dflash_draft, dtype=torch.bfloat16, attn_implementation="sdpa",
            local_files_only=True, output_loading_info=True, use_safetensors=True)
        if any(info.get(k) for k in ("missing_keys", "unexpected_keys", "mismatched_keys")):
            raise ValueError(f"Incomplete DFlash checkpoint: {info}")
        dflash = dflash.to(target.device).eval().requires_grad_(False)
    run_cfg = dict(vars(a), output_dir=str(a.output_dir), bundle=str(a.bundle),
                   gpu=torch.cuda.get_device_name(), torch=torch.__version__,
                   requests=len(requests))
    write_json(a.output_dir / "run.json", run_cfg)
    buckets = list(range(128, a.capacity + 1, 128))

    def build(method, B):
        return BatchedRuntime(method, target, B, a.capacity, buckets, drafter=drafter, dflash=dflash,
                              temperature=a.temperature, compile_forward=not a.no_compile)

    def free(rt):
        del rt
        gc.collect()
        torch._dynamo.reset()
        torch.cuda.empty_cache()

    patch = torch._dynamo.config.patch(suppress_errors=False, recompile_limit=1024,
                                       accumulated_recompile_limit=8192)
    with torch.inference_mode(), patch:
        if a.initial_ar_warmup:
            B = min(sizes)
            t = time.time()
            rt = build("ar", B)
            rt.prepare()
            run_pass(rt, requests[: a.initial_ar_warmup], max_new_tokens=a.max_new_tokens, eos=eos)
            print(f"[warmup] AR B={B} {a.initial_ar_warmup} requests discarded ({time.time() - t:.0f}s)",
                  flush=True)
            free(rt)
        for B in sizes:
            for method in methods:
                name = f"{method}-b{B}"
                d = a.output_dir / name
                d.mkdir(exist_ok=True)
                t0 = time.time()
                rt = build(method, B)
                prep = rt.prepare()
                warm = requests[: max(1, a.warmup_requests * B)]
                run_pass(rt, warm, max_new_tokens=min(128, a.max_new_tokens), eos=eos)
                recs, info = run_pass(rt, requests, max_new_tokens=a.max_new_tokens, eos=eos)
                summary = summarize_pass(recs, info, B)
                summary.update(method=method, task=a.task, prepare_seconds=prep)
                if not a.no_profile:
                    precs, pinfo = run_pass(rt, requests, max_new_tokens=a.max_new_tokens, eos=eos,
                                            profile=True)
                    ps = summarize_pass(precs, pinfo, B)
                    summary.update({k: ps[k] for k in ("draft_gpu_ms", "verification_gpu_ms",
                                                       "postprocess_gpu_ms", "cycle_gpu_ms") if k in ps})
                    summary["plain_profile_token_match"] = sum(
                        x["output_ids"] == y["output_ids"] for x, y in zip(recs, precs))
                with (d / "requests.jsonl").open("w") as f:
                    for r in recs:
                        print(json.dumps(r), file=f)
                write_json(d / "summary.json", summary)
                print(f"[{name}] {a.task}: thr {summary['throughput_tok_s']:.1f} tok/s, "
                      f"per-req {summary['per_request_tok_s']:.1f} tok/s, "
                      f"tau {summary['committed_per_step'] or 1:.3f}, "
                      f"active {summary['mean_active_slots']:.2f}, prep {prep:.0f}s, "
                      f"total {time.time() - t0:.0f}s", flush=True)
                free(rt)


if __name__ == "__main__":
    main()

# Reproducing the paper's speed results

All speed numbers are measured on **one NVIDIA H200** at batch size 1 unless stated otherwise. Other GPUs give
different absolute tok/s and speedups. Compare methods only on the same GPU, inside one job.

## Environment

```bash
python3.12 -m venv .venv && source .venv/bin/activate
pip install -e eval      # torch 2.13, transformers 5.15, triton 3.7 (as used for the paper)
```

## Protocol

For each task, on the same GPU:

1. Run one discarded warm-up (compilation and GPU warm-up).
2. Run the AR baseline once per temperature.
3. Run TriAD three times per temperature, in the order T=0, 1, 1, 0, 0, 1.

Speedup is TriAD tok/s divided by AR tok/s. Watch the SM clock (`nvidia-smi`). If it drops below the nominal
1,980 MHz, the GPU is throttled and the run should be repeated on another GPU.

```bash
triad-eval --method triad --draft-model GaTech-EIC/Qwen3-8B-TriAD --task gsm8k --temperature 0 --limit 10 --warmup-seconds 20 --output-dir runs/warmup
triad-eval --method ar --task gsm8k --temperature 0 --output-dir runs/ar_t0
triad-eval --method triad --draft-model GaTech-EIC/Qwen3-8B-TriAD --task gsm8k --temperature 0 --output-dir runs/triad_t0_r1
```

`scripts/eval_table2.sh` runs AR, TriAD, DFlash-b16 and EAGLE-3 on all seven tasks (warm-up + one run each by default; `REPEATS=3` follows the protocol above), and `scripts/summarize_table2.py` prints the Table 2 layout.

Each `summary.json` reports:

- `tok_s`: decode throughput;
- `committed_per_step`: τ;
- `draft_gpu_ms` and `verification_gpu_ms`: time per step;
- `first_rejection_position`: distribution of where the first draft token is rejected.

## Reference results (H200, NLD checkpoint 10000; Table 2 of the paper)

| | GSM8K | MATH-500 | AIME25 | HumanEval | MBPP | LiveCodeBench | MT-Bench | Mean |
|---|---|---|---|---|---|---|---|---|
| Speedup, T=0 | 6.89× | 6.64× | 5.38× | 5.66× | 5.18× | 5.73× | 2.82× | 5.47× |
| Speedup, T=1 | 5.79× | 4.95× | 3.34× | 4.24× | 4.47× | 5.35× | 2.51× | 4.38× |
| τ, T=0 | 9.51 | 9.45 | 8.23 | 7.59 | 6.80 | 8.44 | 5.14 | 7.88 |
| τ, T=1 | 8.12 | 7.44 | 5.31 | 6.06 | 5.90 | 7.92 | 4.41 | 6.45 |

Speedup is the best of 3 runs, as reported in Table 2; the mean of 3 runs is 5.34× at T=0 and 4.32× at T=1. τ is the
same in every run. On a different H200, τ can differ by about 1% because bf16 arithmetic makes a few greedy outputs diverge early.
Tok/s varies by a few percent between GPUs.

## Multi-concurrency

`scripts/eval_concurrency.sh` measures AR, DFlash-b16 and TriAD with continuous batching at B = 1, 2, 4, 8 and
16 on one H200 per task. It reports total throughput and per-request tok/s. Set `--capacity` to at least the
longest prompt + 2,048 + 32. MT-Bench needs 4,480.

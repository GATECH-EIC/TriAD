<div align="center">

# TriAD: A Tri-Mode Autoregressive-Diffusion Language Model

**Yong Liu**<sup>1\*</sup>, **Yeonjoon Jung**<sup>1\*</sup>, Xiaoyou Wu<sup>1</sup>, Yuxuan Lou<sup>2</sup>, Duc Hoang<sup>3</sup>, Ajay Jaiswal<sup>3</sup>, Fatih Ilhan<sup>3</sup>, Han-Byul Kim<sup>3</sup>, Lauren Hannah<sup>3</sup>, Richa Dixit<sup>3</sup>, Minsik Cho<sup>3</sup>, Cho-Jui Hsieh<sup>4</sup>, Yingyan (Celine) Lin<sup>1</sup>

<sup>1</sup>Georgia Institute of Technology &nbsp; <sup>2</sup>National University of Singapore &nbsp; <sup>3</sup>Apple &nbsp; <sup>4</sup>University of California, Los Angeles

<sup>\*</sup>Equal contribution

[![Project](https://img.shields.io/badge/Project-Page-blue)](https://gatech-eic.github.io/TriAD/)
[![arXiv](https://img.shields.io/badge/arXiv-2612.29567-b31b1b)](https://arxiv.org/abs/2612.29567)
[![Models](https://img.shields.io/badge/%F0%9F%A4%97%20Models-TriAD-yellow)](https://hf.co/collections/GaTech-EIC/triad)
[![Dataset](https://img.shields.io/badge/%F0%9F%A4%97%20Dataset-TriAD-yellow)](https://hf.co/collections/GaTech-EIC/triad)
[![License](https://img.shields.io/badge/License-Apache%202.0-green)](LICENSE)

</div>

TriAD is a tri-mode language model on a frozen AR backbone: it supports AR generation, standalone diffusion, and
self-speculative decoding, and trains only switchable low-rank adapters and separate normalization parameters.
**This repository releases the self-speculative decoding mode for Qwen3-8B**, which is lossless: the unmodified
target verifies every draft.

<p align="center"><img src="assets/triad_demo.gif" width="95%" alt="Animation of TriAD self-speculative decoding: prefill, shallow draft, AR verification and commit"></p>
<p align="center"><em>One prefill and two decoding rounds, from the project page. The AR backbone writes the KV cache, the 16-layer draft path
reads it and proposes 16 tokens in one pass, and the frozen AR backbone verifies them and commits the longest matching prefix
plus one AR token.</em></p>

The draft reuses the last 16 of Qwen3-8B's 36 layers as 8 sequential layer pairs. Each pair skips the first
layer's MLP and keeps both attention sublayers, which read the target's own KV cache, so the draft keeps no
separate cache. From one anchor token and 15 mask tokens it proposes a block in one parallel pass, and the target
verifies the whole block in one forward pass.

<p align="center"><img src="assets/triad_overview.png" width="95%" alt="TriAD self-speculative decoding on Qwen3-8B"></p>
<p align="center"><em>(a) Adapted parallel drafting alternates with original AR verification. (b) The 16-layer draft
reads the full AR context KV cache. (c) Within each layer pair, the draft keeps both attention sublayers and skips
the MLP of the first layer.</em></p>

## News

- **2026-xx**: The paper is on arXiv. Code, weights and training data are released.

## Results

Decode-phase speedup over AR and acceptance length τ on Qwen3-8B (one H200, batch size 1, BF16; Table 2 of the
paper). τ counts committed tokens per verification round, including the additional AR token.

| T | Method | GSM8K | MATH-500 | AIME25 | HumanEval | MBPP | LCB | MT-Bench | **Avg.** |
|---|---|---|---|---|---|---|---|---|---|
| 0 | EAGLE-3 | 2.21× / 3.26 | 1.98× / 3.11 | 2.00× / 3.10 | 2.16× / 3.23 | 1.85× / 2.88 | 1.68× / 2.75 | 1.69× / 2.86 | 1.94× / 3.03 |
| 0 | DFlash | 5.11× / 6.41 | 5.85× / 7.98 | 5.32× / 7.04 | 5.16× / 6.51 | 4.44× / 5.90 | 4.92× / 6.99 | 2.45× / 4.21 | 4.75× / 6.43 |
| 0 | **TriAD** | **6.89× / 9.51** | **6.64× / 9.45** | **5.38× / 8.23** | **5.66× / 7.59** | **5.18× / 6.80** | **5.73× / 8.44** | **2.82× / 5.14** | **5.47× / 7.88** |
| 1 | EAGLE-3 | 1.99× / 3.17 | 1.81× / 2.91 | 1.63× / 2.72 | 1.93× / 3.09 | 1.78× / 2.82 | 1.60× / 2.62 | 1.63× / 2.72 | 1.77× / 2.86 |
| 1 | DFlash | 4.46× / 6.00 | 4.44× / 6.43 | 3.14× / 4.72 | 4.01× / 5.51 | 3.68× / 5.07 | 4.42× / 6.67 | 2.26× / 3.79 | 3.77× / 5.46 |
| 1 | **TriAD** | **5.79× / 8.12** | **4.95× / 7.44** | **3.34× / 5.31** | **4.24× / 6.06** | **4.47× / 5.90** | **5.35× / 7.92** | **2.51× / 4.41** | **4.38× / 6.45** |

Each cell is speedup / τ. Under multi-request serving (B = 1 to 16 on one H200), TriAD's throughput stays
1.1–1.4× above DFlash; see [docs/REPRODUCE.md](docs/REPRODUCE.md).

## Contents

| Directory | What it is |
|---|---|
| [`train/`](train) | Two-stage training on 4 GPUs (DeepSpeed ZeRO-2, built on LMFlow). Stage 1 is anchor cross-entropy; stage 2 is NLD distribution matching against the frozen target, with training-time drafter sampling. |
| [`data/`](data) | Scripts that build the training data: prompt collection, 13-gram decontamination, mixing, and packing into 2,048-token sequences. |
| [`eval/`](eval) | Evaluation: end-to-end speed (tok/s, speedup, draft/verify time), τ, first-rejection positions, and multi-concurrency throughput for AR, TriAD, DFlash-b16 and EAGLE-3. |
| [`scripts/`](scripts) | One-command entry points for every step below. |

## Released weights and data

| | Hugging Face | Notes |
|---|---|---|
| TriAD draft for Qwen3-8B | [`GaTech-EIC/Qwen3-8B-TriAD`](https://huggingface.co/GaTech-EIC/Qwen3-8B-TriAD) | LoRA adapter (580 MB). Base model: `Qwen/Qwen3-8B`. |
| Training data (conversations) | [`GaTech-EIC/Qwen3-8B-TriAD-Dataset`](https://huggingface.co/datasets/GaTech-EIC/Qwen3-8B-TriAD-Dataset) | 1,723,737 conversations with Qwen3-8B responses; `data/pack.sh` packs them into training sequences. |
| Training data (packed) | [`GaTech-EIC/Qwen3-8B-TriAD-Dataset-Packed-2048`](https://huggingface.co/datasets/GaTech-EIC/Qwen3-8B-TriAD-Dataset-Packed-2048) | The 2,048-token stage-1 sequences (734,253); `data/scripts/fetch_packed.py` converts them for the trainer. Stage 2 (773,863) is built locally, see `docs/TRAINING.md`. |

## Installation

Evaluation (one CUDA GPU, SM80 or newer; reference: H200, PyTorch 2.13, Transformers 5.15, Triton 3.7):

```bash
pip install -e eval
```

Training uses a separate environment (reference: 4× H100/H200, PyTorch 2.7.0, Transformers 4.53.1,
PEFT 0.20.0, DeepSpeed 0.19.2):

```bash
pip install -r train/requirements.txt
```

## Quick start: measure TriAD

```bash
triad-eval --method triad --draft-model GaTech-EIC/Qwen3-8B-TriAD --task gsm8k --temperature 0
triad-eval --method ar --task gsm8k --temperature 0          # the autoregressive baseline
```

On an H200 this gives about 1,150 tok/s for TriAD (τ ≈ 9.5) and about 170 tok/s for AR on GSM8K at T=0.
Each run writes `run.json`, `requests.jsonl` and `summary.json`. The summary reports throughput (`tok_s`),
τ (`committed_per_step`), draft and verification ms per step, and the first-rejection distribution.

## Reproducing the paper

| Result | Command |
|---|---|
| Table 2: speed and τ on seven tasks, T=0 and T=1 | `bash scripts/eval_table2.sh` (warm-up + one run per method and temperature) |
| Table 2 with the paper's protocol (3 repeats, best repeat reported) | `REPEATS=3 bash scripts/eval_table2.sh` |
| Print the Table 2 layout from any results directory | `python scripts/summarize_table2.py results/table2` |
| Multi-concurrency (B = 1, 2, 4, 8, 16) | `BASE=… TRIAD=… DFLASH=… BUNDLE=bundle.json TASK=gsm8k bash scripts/eval_concurrency.sh` (local model directories; [how to write `bundle.json`](eval/docs/WORKLOAD.md)) |
| Training base: Qwen3-8B plus the mask token | `bash scripts/prepare_base.sh` |
| Stage 1: CE, 20K steps | `bash scripts/train_stage1.sh` |
| Stage 2: NLD, 10K steps from stage-1 step 20K | `bash scripts/train_stage2.sh` |

### Expected numbers (one H200, batch size 1)

`summarize_table2.py` prints speedup / τ in the layout of Table 2 above. With `REPEATS=3` the speedups should match
Table 2; a single run usually lands close to the mean of three (5.34× at T=0, 4.32× at T=1). τ does not change
between runs and should match within about 1% on any H200.

| | GSM8K | MATH-500 | AIME25 | HumanEval | MBPP | LCB | MT-Bench | Avg. |
|---|---|---|---|---|---|---|---|---|
| AR tok/s, T=0 | 172 | 172 | 167 | 163 | 165 | 164 | 174 | 168 |
| TriAD tok/s, T=0 (best of 3) | 1,187 | 1,143 | 897 | 925 | 857 | 938 | 490 | 920 |
| TriAD τ, T=0 | 9.51 | 9.45 | 8.23 | 7.59 | 6.80 | 8.44 | 5.14 | 7.88 |
| AR tok/s, T=1 | 165 | 171 | 166 | 164 | 164 | 159 | 171 | 166 |
| TriAD tok/s, T=1 (best of 3) | 954 | 845 | 554 | 696 | 733 | 848 | 429 | 723 |
| TriAD τ, T=1 | 8.12 | 7.44 | 5.31 | 6.06 | 5.90 | 7.92 | 4.41 | 6.45 |

Absolute tok/s varies by a few percent between H200s; a much lower number usually means a throttled GPU (see
Troubleshooting). Other GPUs give different speedups.

Step-by-step guides: [docs/TRAINING.md](docs/TRAINING.md) (environment, data, two stages) and
[docs/REPRODUCE.md](docs/REPRODUCE.md) (speed protocol and reference numbers).

Training uses a global batch of 256 sequences of 2,048 tokens. That is about 15.7B training tokens: 10.5B in
stage 1 and 5.2B in stage 2. The full hyperparameters are in
[`train/configs/stage1_ce.env`](train/configs/stage1_ce.env) and
[`train/configs/stage2_nld.env`](train/configs/stage2_nld.env).

## Troubleshooting

- **`Cuda failure 802 'system not yet initialized'` in NCCL at the first training barrier.** NVLink SHARP is not
  available on that node. Set `NCCL_NVLS_ENABLE=0`.
- **Speed far below the reference.** Check the GPU's SM clock with `nvidia-smi`. A throttled H200 (for example,
  stuck at 345 MHz) can halve the throughput. Compare methods only on the same GPU.

## Citation

```bibtex
@misc{liu2026triad,
  title         = {TriAD: A Tri-Mode Autoregressive-Diffusion Language Model},
  author        = {Yong Liu and Yeonjoon Jung and Xiaoyou Wu and Yuxuan Lou and
                   Duc Hoang and Ajay Jaiswal and Fatih Ilhan and Han-Byul Kim and
                   Lauren Hannah and Richa Dixit and Minsik Cho and Cho-Jui Hsieh and
                   Yingyan Celine Lin},
  year          = {2026},
  eprint        = {2612.29567},
  archivePrefix = {arXiv},
  primaryClass  = {cs.CL},
  url           = {https://arxiv.org/abs/2612.29567}
}
```

## License and acknowledgements

The code is released under the Apache-2.0 License ([LICENSE](LICENSE)). The training code builds on
[LMFlow](https://github.com/OptimalScale/LMFlow) (Apache-2.0) and [Fast-dLLM v2](https://github.com/NVlabs/Fast-dLLM).
The DFlash baseline is adapted from [Z Lab's DFlash](https://github.com/z-lab/dflash) (MIT,
[eval/third_party/DFLASH-LICENSE](eval/third_party/DFLASH-LICENSE)). The EAGLE-3 baseline adapts
[SafeAILab's EAGLE](https://github.com/SafeAILab/EAGLE) (Apache-2.0, [eval/third_party](eval/third_party)).

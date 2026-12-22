---
license: apache-2.0
base_model: Qwen/Qwen3-8B
library_name: peft
pipeline_tag: text-generation
datasets:
  - GaTech-EIC/Qwen3-8B-TriAD-Dataset
  - GaTech-EIC/Qwen3-8B-TriAD-Dataset-Packed-2048
tags:
  - speculative-decoding
  - draft-model
  - qwen3
---

# Qwen3-8B-TriAD

Paper: [TriAD: A Tri-Mode Autoregressive-Diffusion Language Model](https://arxiv.org/abs/2612.29567) · Code: [GATECH-EIC/TriAD](https://github.com/GATECH-EIC/TriAD)

TriAD is a lossless speculative-decoding draft for [Qwen/Qwen3-8B](https://huggingface.co/Qwen/Qwen3-8B). It
reuses the target's last 16 decoder layers as 8 sequential layer pairs and reads the target's own KV cache. It
proposes 15 tokens in one parallel pass, and the unmodified target verifies them, so the output distribution is
exactly the target's.

This repository holds only the draft's trainable weights: a 580 MB LoRA adapter, plus trained copies of the norms,
the embeddings and the LM head. The frozen weights come from `Qwen/Qwen3-8B`.

## Results (one H200, batch 1, Qwen3-8B, reasoning off)

| T | GSM8K | MATH-500 | AIME25 | HumanEval | MBPP | LiveCodeBench | MT-Bench | Mean |
|---|---|---|---|---|---|---|---|---|
| 0 speedup | 6.89× | 6.64× | 5.38× | 5.66× | 5.18× | 5.73× | 2.82× | 5.47× |
| 1 speedup | 5.79× | 4.95× | 3.34× | 4.24× | 4.47× | 5.35× | 2.51× | 4.38× |

Speedup is end-to-end decode throughput relative to autoregressive Qwen3-8B on the same GPU (best of 3 runs; the
mean over 3 runs is 5.34× at T=0 and 4.32× at T=1).

## Usage

Use the evaluation package in the [TriAD repository](https://github.com/GATECH-EIC/TriAD):

```bash
pip install -e eval
triad-eval --method triad --draft-model GaTech-EIC/Qwen3-8B-TriAD --task gsm8k --temperature 0
```

## Files

| File | Contents |
|---|---|
| `adapter_model.safetensors`, `adapter_config.json` | LoRA r=256, α=128 on q/k/v/o of layers 20–35 and on the merged FFN; trained embeddings, LM head and norms |
| `draft_training_config.json` | Draft architecture (`draft_pair_mode: seq`, 8 tail pairs, mask token 151669, block width 16) |
| tokenizer files | Qwen3 tokenizer plus the `|<MASK>|` token (id 151669, inside the original vocabulary size) |

## Training

There are two stages on 4 GPUs, with a global batch of 256 × 2,048 tokens and about 15.7B training tokens in total:

1. **Stage 1 (CE), 20K steps, lr 5e-4.** Anchor cross-entropy with position weights (γ=7).
2. **Stage 2 (NLD), 10K steps, lr 1e-4.** Distribution matching against the frozen target (KL + TV on the top-200
   support, T=3) plus CE on the target's argmax, with drafts sampled at T=1 during training.

## Citation

```bibtex
@misc{liu2026triad,
  title         = {TriAD: A Tri-Mode Autoregressive-Diffusion Language Model},
  author        = {Yong Liu and Yeonjoon Jung and Xiaoyou Wu and Yuxuan Lou and
                   Scott Hoang and Ajay Jaiswal and Faith Ilhan and Han-byul Kim and
                   Lauren Hannah and Richa Dixit and Minsik Cho and Cho-Jui Hsieh and
                   Yingyan Celine Lin},
  year          = {2026},
  eprint        = {2612.29567},
  archivePrefix = {arXiv},
  primaryClass  = {cs.CL},
  url           = {https://arxiv.org/abs/2612.29567}
}
```

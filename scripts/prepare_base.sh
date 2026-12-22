#!/usr/bin/env bash
# Build the training base: Qwen3-8B weights unchanged, plus the |<MASK>| token (id 151669, inside the existing
# 151936-row vocabulary) and the TriAD model code/config (block size 32).  Run once.
#   QWEN3_8B=Qwen/Qwen3-8B OUT=models/qwen3_8b_triad_base bash scripts/prepare_base.sh
set -euo pipefail
ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
python "$ROOT/train/train_scripts/init_fast_dllm_v2_from_qwen3.py" \
  --qwen_model_name_or_path "${QWEN3_8B:-Qwen/Qwen3-8B}" \
  --output_dir "${OUT:-models/qwen3_8b_triad_base}" \
  --torch_dtype bfloat16

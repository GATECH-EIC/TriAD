#!/usr/bin/env bash
# Stage 1 of TriAD training on one node with 4 GPUs (H100/H200 80GB+); resumes automatically from OUTPUT_DIR.
#   BASE_MODEL=<qwen3_8b skeleton> STAGE1_DATA=<packed stage-1 data> bash scripts/train_stage1.sh
set -euo pipefail
ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
source "$ROOT/train/configs/stage1_ce.env"
: "${BASE_MODEL:?set BASE_MODEL to the Qwen3-8B skeleton with the |<MASK>| token (scripts/prepare_base.sh)}"
export MODEL_NAME_OR_PATH=$BASE_MODEL
OUTPUT_DIR=${OUTPUT_DIR:-outputs/stage1_ce}
: "${STAGE1_DATA:?set STAGE1_DATA to the packed stage-1 dataset (see data/README.md)}"
export PREPROCESSED_DATASET_PATH=$STAGE1_DATA
export OUTPUT_DIR=$(realpath -m "$OUTPUT_DIR")
[ -n "${MAX_STEPS_OVERRIDE:-}" ] && export MAX_STEPS=$MAX_STEPS_OVERRIDE   # short verification runs
export DEEPSPEED_CONFIG=$ROOT/train/configs/ds_zero2.json
export DRAFT_POSITION_LOSS_LOG=$OUTPUT_DIR/position_loss.jsonl
export PYTHONPATH=$ROOT/train/src:$ROOT/train${PYTHONPATH:+:$PYTHONPATH}
mkdir -p "$OUTPUT_DIR"
exec python "$ROOT/train/train_scripts/launch.py" train "$@"

#!/usr/bin/env bash
# Tokenize a conversation JSONL with the Qwen3 chat template and pack it into 2,048-token training sequences
# (each conversation is padded with |<MASK>| to a multiple of 32 tokens, then conversations are concatenated and
# cut every 2,048 tokens; loss only on assistant tokens).  CPU only; needs ~50 GB of local scratch.
#   bash data/pack.sh INPUT.jsonl OUTPUT_DIR BASE_MODEL
set -euo pipefail
ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
input=$1; output=$2; base=$3
# Resolve paths before the cd below.  BASE_MODEL may also be a Hugging Face repo id; keep it as is if not a local path.
input=$(realpath -- "$input"); output=$(realpath -m -- "$output")
[ -e "$base" ] && base=$(realpath -- "$base")
# Work in a fresh directory (under HF_DATASETS_CACHE if set, else TMPDIR) and remove only that directory on exit.
parent=${HF_DATASETS_CACHE:-${TMPDIR:-/tmp}}; mkdir -p "$parent"
work=$(mktemp -d "$parent/triad_pack.XXXXXX"); trap 'rm -rf "$work"' EXIT
export HF_DATASETS_CACHE="$work/cache" TOKENIZERS_PARALLELISM=false WANDB_DISABLED=true
export PYTHONPATH="$ROOT/train/src:$ROOT/train${PYTHONPATH:+:$PYTHONPATH}"
cd "$ROOT/train"
python train_scripts/finetune.py \
  --model_name_or_path "$base" --trust_remote_code 1 --torch_dtype bfloat16 --mdm 1 --bd_size 32 \
  --dataset_path "$input" --conversation_template qwen3 --disable_group_texts 0 --pad_mask_token 1 --block_size 2048 \
  --preprocess_only 1 --preprocessed_dataset_save_path "$output" \
  --output_dir "$work/out" --overwrite_output_dir 1 --do_train --validation_split_percentage 0 \
  --preprocessing_num_workers ${WORKERS:-16} --tokenization_batch_size 16 --tokenization_writer_batch_size 16 --use_lora 0

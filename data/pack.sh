#!/usr/bin/env bash
# Tokenize a conversation JSONL with the Qwen3 chat template and pack it into 2,048-token training sequences
# (each conversation is padded with |<MASK>| to a multiple of 32 tokens, then conversations are concatenated and
# cut every 2,048 tokens; loss only on assistant tokens).  CPU only; needs ~50 GB of local scratch.
#   bash data/pack.sh INPUT.jsonl OUTPUT_DIR BASE_MODEL
set -euo pipefail
ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
input=$1; output=$2; base=$3
export HF_DATASETS_CACHE=${HF_DATASETS_CACHE:-${TMPDIR:-/tmp}/triad_pack_$$} TOKENIZERS_PARALLELISM=false WANDB_DISABLED=true
export PYTHONPATH="$ROOT/train/src:$ROOT/train${PYTHONPATH:+:$PYTHONPATH}"
mkdir -p "$HF_DATASETS_CACHE"; trap 'rm -rf "$HF_DATASETS_CACHE" "${TMPDIR:-/tmp}/triad_pack_out_$$"' EXIT
cd "$ROOT/train"
python train_scripts/finetune.py \
  --model_name_or_path "$base" --trust_remote_code 1 --torch_dtype bfloat16 --mdm 1 --bd_size 32 \
  --dataset_path "$input" --conversation_template qwen3 --disable_group_texts 0 --pad_mask_token 1 --block_size 2048 \
  --preprocess_only 1 --preprocessed_dataset_save_path "$output" \
  --output_dir "${TMPDIR:-/tmp}/triad_pack_out_$$" --overwrite_output_dir 1 --do_train --validation_split_percentage 0 \
  --preprocessing_num_workers ${WORKERS:-16} --tokenization_batch_size 16 --tokenization_writer_batch_size 16 --use_lora 0

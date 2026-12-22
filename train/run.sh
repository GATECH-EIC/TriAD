#!/bin/bash

set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
cd "${SCRIPT_DIR}"
# This repository contains multiple LMFlow copies.  Always put the enhanced
# LoRA implementation first so DeepSpeed workers cannot silently import the
# parent v2/src package from an older editable installation.
export PYTHONPATH="${SCRIPT_DIR}/src${PYTHONPATH:+:${PYTHONPATH}}"

export PYTORCH_CUDA_ALLOC_CONF=${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}
export TRITON_PRINT_AUTOTUNING=${TRITON_PRINT_AUTOTUNING:-0}
export TRITON_CACHE_AUTOTUNING=${TRITON_CACHE_AUTOTUNING:-1}
# Keep compiler caches on a node-local, user-writable path by default.
fast_dllm_cache_root=${FAST_DLLM_CACHE_ROOT:-${TMPDIR:-/tmp}/fast_dllm_cache_${USER:-user}}
export TRITON_CACHE_DIR=${TRITON_CACHE_DIR:-${fast_dllm_cache_root}/triton}
export TORCHINDUCTOR_CACHE_DIR=${TORCHINDUCTOR_CACHE_DIR:-${fast_dllm_cache_root}/torchinductor}
if ! mkdir -p "${TRITON_CACHE_DIR}" "${TORCHINDUCTOR_CACHE_DIR}"; then
    echo "Unable to create compiler cache directories. Set FAST_DLLM_CACHE_ROOT to a writable path." >&2
    exit 2
fi
export TORCH_NCCL_TRACE_BUFFER_SIZE=${TORCH_NCCL_TRACE_BUFFER_SIZE:-1048576}
export TORCH_NCCL_DUMP_ON_TIMEOUT=${TORCH_NCCL_DUMP_ON_TIMEOUT:-1}
export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0,1,2,3,4,5,6,7}
export WANDB_DISABLED=${WANDB_DISABLED:-true}

echo "Using LMFlow source: ${SCRIPT_DIR}/src"

# Fast-dLLM-v2 LoRA SFT. Override these env vars when needed.
# Supported preset: qwen3_8b.  With MDM=1, MODEL_NAME_OR_PATH
# must explicitly point to an AR-initialized Fast-dLLM skeleton; the Python-side
# training guard also rejects an ordinary causal Qwen checkpoint.
dense_model_family=${DENSE_MODEL_FAMILY:-qwen3_8b}
case "${dense_model_family}" in
    qwen3_8b|qwen3-8b)
        default_model_name_or_path=${QWEN3_8B_PATH:-Qwen/Qwen3-8B}
        default_output_dir=outputs/qwen3_8b_dense_lora_sft
        default_conversation_template=qwen3
        default_run_name=qwen3_8b_dense_lora_sft
        ;;
    *)
        echo "Unknown DENSE_MODEL_FAMILY=${dense_model_family}. Use qwen3_8b." >&2
        exit 1
        ;;
esac

dataset_path=${DATASET_PATH:-}
preprocessed_dataset_path=${PREPROCESSED_DATASET_PATH:-}
preprocessed_dataset_save_path=${PREPROCESSED_DATASET_SAVE_PATH:-}
preprocess_only=${PREPROCESS_ONLY:-0}
output_dir=${OUTPUT_DIR:-${default_output_dir}}
overwrite_output_dir=${OVERWRITE_OUTPUT_DIR:-0}
deepspeed_config=${DEEPSPEED_CONFIG:-configs/ds_config_zero2_no_offload.json}
num_gpus=${NUM_GPUS:-8}
conversation_template=${CONVERSATION_TEMPLATE:-${default_conversation_template}}
auto_download_dataset=${AUTO_DOWNLOAD_DATASET:-0}
dataset_download_dir=${DATASET_DOWNLOAD_DIR:-}
dataset_cache_dir=${DATASET_CACHE_DIR:-}
# Set this only when DATASET_PATH is already the final, locally materialized
# raw-example sample (for example, the JSONL produced by a streaming sampler).
# In that case, asking the dataset loader to sample again is both redundant and
# potentially changes the intended mixture.
skip_pretokenization_sampling=${SKIP_PRETOKENIZATION_SAMPLING:-0}

trust_remote_code=${TRUST_REMOTE_CODE:-1}
# Load dtype for the frozen base weights.  The AR skeletons are stored in
# bfloat16 and DeepSpeed casts the module to bf16 at engine init anyway, so
# loading as bfloat16 is numerically identical to the historical fp32 load
# but halves the per-rank CPU peak (8B params: ~16 GB instead of ~33 GB).
# With N ranks on one node the whole model is materialized N times on the
# host before it moves to the GPUs -- the classic SIGKILL (-9) OOM at
# "Loading checkpoint shards".  Set TORCH_DTYPE=float32 to restore the old load.
torch_dtype=${TORCH_DTYPE:-bfloat16}
mdm=${MDM:-1}
bd_size=${BD_SIZE:-32}
pad_mask_token=${PAD_MASK_TOKEN:-1}
# Draft-KV-reuse objective (shallow LoRA drafter over the frozen verifier's
# causal cache).  DRAFT_DEPTH_SET example: "12,16,20,28".
draft_kv_reuse=${DRAFT_KV_REUSE:-0}
draft_depth_set=${DRAFT_DEPTH_SET:-}
# Strip spaces so a natural "12, 16" cannot word-split into a stray positional
# argument at the (deliberately unquoted, like every other arg here) use site.
draft_depth_set=${draft_depth_set// /}
draft_layer_policy=${DRAFT_LAYER_POLICY:-uniform}
draft_window_blocks=${DRAFT_WINDOW_BLOCKS:-1}
draft_distill_alpha=${DRAFT_DISTILL_ALPHA:-1.0}
draft_distill_beta=${DRAFT_DISTILL_BETA:-0.0}
draft_distill_topk=${DRAFT_DISTILL_TOPK:-64}
draft_depth_grad_dummy=${DRAFT_DEPTH_GRAD_DUMMY:-1}
draft_mask_pattern=${DRAFT_MASK_PATTERN:-random_token}
draft_anchor_width=${DRAFT_ANCHOR_WIDTH:-16}
draft_num_anchors=${DRAFT_NUM_ANCHORS:-64}

case "${mdm}" in
    1|true|True|TRUE)
        : "${MODEL_NAME_OR_PATH:?With MDM=1, set MODEL_NAME_OR_PATH to the AR-initialized Fast-dLLM skeleton}"
        model_name_or_path=${MODEL_NAME_OR_PATH}
        ;;
    *)
        model_name_or_path=${MODEL_NAME_OR_PATH:-${default_model_name_or_path}}
        ;;
esac

if [ ! -d "${model_name_or_path}" ] && { [ "${mdm}" = "1" ] || [ "${mdm}" = "true" ] || [ "${mdm}" = "True" ] || [ "${mdm}" = "TRUE" ]; }; then
    echo "MODEL_NAME_OR_PATH must be a local AR-initialized Fast-dLLM skeleton directory: ${model_name_or_path}" >&2
    exit 2
fi

dataset_input_arg=""
if [ -n "${preprocessed_dataset_path}" ]; then
    if [ ! -d "${preprocessed_dataset_path}" ]; then
        echo "PREPROCESSED_DATASET_PATH must be an existing directory: ${preprocessed_dataset_path}" >&2
        exit 2
    fi
    if [ ! -f "${preprocessed_dataset_path}/_SUCCESS" ]; then
        echo "PREPROCESSED_DATASET_PATH is incomplete (missing _SUCCESS): ${preprocessed_dataset_path}" >&2
        exit 2
    fi
    if [ -n "${preprocessed_dataset_save_path}" ]; then
        echo "PREPROCESSED_DATASET_PATH and PREPROCESSED_DATASET_SAVE_PATH cannot be used together." >&2
        exit 2
    fi
    dataset_input_arg="--preprocessed_dataset_path ${preprocessed_dataset_path}"
    echo "Using final preprocessed dataset: ${preprocessed_dataset_path}"
elif [ ! -e "${dataset_path}" ]; then
    IFS=/ read -r hub_namespace hub_repository hub_subdirectory hub_extra <<< "${dataset_path}"
    if [ -z "${hub_namespace}" ] || [ -z "${hub_repository}" ] || \
       [ -z "${hub_subdirectory}" ] || [ -n "${hub_extra}" ]; then
        echo "DATASET_PATH must be a local .json/.jsonl path or owner/repository/subdirectory: ${dataset_path}" >&2
        exit 2
    fi

    case "${auto_download_dataset}" in
        1|true|True|TRUE) ;;
        *)
            echo "DATASET_PATH looks like a Hugging Face dataset reference: ${dataset_path}" >&2
            echo "Set AUTO_DOWNLOAD_DATASET=1 and DATASET_DOWNLOAD_DIR to download it automatically." >&2
            exit 2
            ;;
    esac
    : "${dataset_download_dir:?Set DATASET_DOWNLOAD_DIR to a large writable local directory}"
    if ! command -v hf >/dev/null 2>&1; then
        echo "The 'hf' CLI is required for automatic dataset download. Install/upgrade huggingface_hub." >&2
        exit 2
    fi

    mkdir -p "${dataset_download_dir}"
    hub_repo_id="${hub_namespace}/${hub_repository}"
    echo "Downloading ${hub_repo_id}/${hub_subdirectory} to ${dataset_download_dir}"
    hf download \
        "${hub_repo_id}" \
        "${hub_subdirectory}/" \
        --repo-type dataset \
        --local-dir "${dataset_download_dir}"
    dataset_path="${dataset_download_dir}/${hub_subdirectory}"
    if [ ! -d "${dataset_path}" ]; then
        echo "Dataset download completed without the expected directory: ${dataset_path}" >&2
        exit 2
    fi
    if [ -z "${dataset_cache_dir}" ]; then
        dataset_cache_dir="${dataset_download_dir}/.cache/datasets"
    fi
fi

if [ -z "${dataset_input_arg}" ]; then
    dataset_input_arg="--dataset_path ${dataset_path}"
fi

dataset_cache_arg=""
if [ -n "${dataset_cache_dir}" ]; then
    mkdir -p "${dataset_cache_dir}"
    dataset_cache_arg="--dataset_cache_dir ${dataset_cache_dir}"
fi

max_steps=${MAX_STEPS:-2500}
warmup_steps=${WARMUP_STEPS:-500}
learning_rate=${LEARNING_RATE:-2e-4}
lr_scheduler_type=${LR_SCHEDULER_TYPE:-linear}
block_size=${BLOCK_SIZE:-2048}

per_device_train_batch_size=${PER_DEVICE_TRAIN_BATCH_SIZE:-4}
gradient_accumulation_steps=${GRADIENT_ACCUMULATION_STEPS:-8}
dataloader_num_workers=${DATALOADER_NUM_WORKERS:-2}
preprocessing_num_workers=${PREPROCESSING_NUM_WORKERS:-8}
tokenization_batch_size=${TOKENIZATION_BATCH_SIZE:-16}
tokenization_writer_batch_size=${TOKENIZATION_WRITER_BATCH_SIZE:-16}
max_pretokenization_samples=${MAX_PRETOKENIZATION_SAMPLES:-3000000}
pretokenization_sample_seed=${PRETOKENIZATION_SAMPLE_SEED:-42}

pretokenization_sampling_args=""
if [ -n "${preprocessed_dataset_path}" ]; then
    echo "Raw sampling/tokenization/grouping options are ignored for the final preprocessed dataset."
else
    case "${skip_pretokenization_sampling}" in
        1|true|True|TRUE)
            if [ ! -f "${dataset_path}" ] || [ "${dataset_path##*.}" != "jsonl" ]; then
                echo "SKIP_PRETOKENIZATION_SAMPLING=1 requires DATASET_PATH to be an existing local .jsonl file: ${dataset_path}" >&2
                exit 2
            fi
            echo "Using pre-sampled JSONL without a second pre-tokenization sampling pass: ${dataset_path}"
            ;;
        0|false|False|FALSE)
            pretokenization_sampling_args="--max_pretokenization_samples ${max_pretokenization_samples} --pretokenization_sample_seed ${pretokenization_sample_seed}"
            ;;
        *)
            echo "SKIP_PRETOKENIZATION_SAMPLING must be 1/true or 0/false; got ${skip_pretokenization_sampling}" >&2
            exit 2
            ;;
    esac
fi

lora_r=${LORA_R:-64}
lora_alpha=${LORA_ALPHA:-128}
lora_dropout=${LORA_DROPOUT:-0.05}
lora_target_modules=${LORA_TARGET_MODULES:-q_proj,k_proj,v_proj,o_proj,gate_proj,up_proj,down_proj}
lora_train_embeddings=${LORA_TRAIN_EMBEDDINGS:-1}
lora_train_lm_head=${LORA_TRAIN_LM_HEAD:-1}
lora_train_norms=${LORA_TRAIN_NORMS:-1}
save_aggregated_lora=${SAVE_AGGREGATED_LORA:-0}
# Warm start: initialize the trainable LoRA (and its norm/embedding/lm_head
# copies) from an existing PEFT adapter directory instead of random factors.
# The adapter's own rank/alpha/targets are used; LORA_R/LORA_ALPHA/... only
# describe a NEW adapter.  Optimizer state and the LR schedule start fresh, so
# this is a new run, not a resume (resume happens automatically from
# checkpoint-* inside OUTPUT_DIR and then takes precedence over this path).
lora_model_path=${LORA_MODEL_PATH:-}

logging_steps=${LOGGING_STEPS:-10}
save_steps=${SAVE_STEPS:-250}
save_total_limit=${SAVE_TOTAL_LIMIT:-10}
save_on_each_node=${SAVE_ON_EACH_NODE:-false}
ddp_timeout=${DDP_TIMEOUT:-72000}
run_name=${RUN_NAME:-${default_run_name}}
deepspeed_args=${DEEPSPEED_ARGS:-}

if [ -z "${deepspeed_args}" ]; then
    # Launching more ranks than the node exposes makes every extra rank fall
    # back to GPU 0 and fail later inside NCCL ("Duplicate GPU detected").
    # Under Slurm, nvidia-smi only lists the GPUs allocated to this job.
    if [ "${SKIP_GPU_COUNT_CHECK:-0}" != "1" ] && command -v nvidia-smi >/dev/null 2>&1; then
        visible_gpus=$(nvidia-smi -L 2>/dev/null | grep -c -E '^GPU [0-9]+:' || true)
        if [ "${visible_gpus:-0}" -gt 0 ] && [ "${num_gpus}" -gt "${visible_gpus}" ]; then
            echo "NUM_GPUS=${num_gpus}, but only ${visible_gpus} GPU(s) are visible on this node (check your Slurm allocation)." >&2
            echo "Either request more GPUs, or run with NUM_GPUS=${visible_gpus} GRADIENT_ACCUMULATION_STEPS=$((64 / visible_gpus)) to keep 256 sequences per step." >&2
            echo "Set SKIP_GPU_COUNT_CHECK=1 to bypass this check." >&2
            exit 2
        fi
    fi
    # The rendezvous port must be free on this node.  Stale ranks from an
    # earlier failed launch (or another user's job on a shared node) leave
    # EADDRINUSE on the fixed port, so probe it and fall back to a free one.
    requested_master_port=${MASTER_PORT:-11000}
    master_port=$(python3 - "${requested_master_port}" <<'PORTPROBE'
import socket, sys
requested = int(sys.argv[1])
def bindable(port):
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as probe:
        try:
            probe.bind(("", port))
            return True
        except OSError:
            return False
if bindable(requested):
    print(requested)
else:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as probe:
        probe.bind(("", 0))
        print(probe.getsockname()[1])
PORTPROBE
    )
    if [ -z "${master_port}" ]; then
        master_port=${requested_master_port}
    elif [ "${master_port}" != "${requested_master_port}" ]; then
        echo "master port ${requested_master_port} is in use on this node; using ${master_port} instead (set MASTER_PORT to choose)." >&2
    fi
    deepspeed_args="--master_port ${master_port} --num_gpus ${num_gpus}"
fi

latest_checkpoint=""
if [ -d "${output_dir}" ]; then
    while IFS= read -r checkpoint_candidate; do
        if [ -f "${checkpoint_candidate}/trainer_state.json" ] && \
           [ -f "${checkpoint_candidate}/adapter_config.json" ] && \
           { [ -f "${checkpoint_candidate}/adapter_model.safetensors" ] || \
             [ -f "${checkpoint_candidate}/adapter_model.bin" ]; }; then
            latest_checkpoint=${checkpoint_candidate}
        else
            echo "Skipping incomplete/legacy checkpoint: ${checkpoint_candidate}" >&2
        fi
    done < <(find "${output_dir}" -maxdepth 1 -name "checkpoint-*" -type d | sort -V)
    if [ -n "${latest_checkpoint}" ]; then
        echo "Found latest checkpoint: ${latest_checkpoint}"
    else
        echo "No checkpoint found in ${output_dir}"
    fi
else
    echo "Output directory ${output_dir} does not exist, training from scratch"
fi

# RESUME_FROM_CHECKPOINT overrides the automatic choice above: a checkpoint-*
# path resumes from exactly that directory (it must be complete), "none"
# disables resuming even when OUTPUT_DIR already holds checkpoints.
resume_from_checkpoint=${RESUME_FROM_CHECKPOINT:-}
case "${resume_from_checkpoint}" in
    "") ;;
    none|NONE|0)
        if [ -n "${latest_checkpoint}" ]; then
            echo "RESUME_FROM_CHECKPOINT=none: ignoring ${latest_checkpoint}; new checkpoints will be written next to it." >&2
        fi
        latest_checkpoint=""
        ;;
    *)
        resume_from_checkpoint=${resume_from_checkpoint%/}
        if [ ! -f "${resume_from_checkpoint}/trainer_state.json" ] || \
           [ ! -f "${resume_from_checkpoint}/adapter_config.json" ] || \
           { [ ! -f "${resume_from_checkpoint}/adapter_model.safetensors" ] && \
             [ ! -f "${resume_from_checkpoint}/adapter_model.bin" ]; }; then
            echo "RESUME_FROM_CHECKPOINT is not a complete checkpoint (needs trainer_state.json, adapter_config.json and adapter weights): ${resume_from_checkpoint}" >&2
            exit 2
        fi
        latest_checkpoint=${resume_from_checkpoint}
        echo "Resuming from RESUME_FROM_CHECKPOINT=${latest_checkpoint}"
        ;;
esac

resume_arg=""
if [ -n "${latest_checkpoint}" ]; then
    resume_arg="--resume_from_checkpoint ${latest_checkpoint}"
fi

lora_model_path_arg=""
if [ -n "${lora_model_path}" ]; then
    if [ ! -f "${lora_model_path}/adapter_config.json" ]; then
        echo "LORA_MODEL_PATH must be a PEFT adapter directory containing adapter_config.json: ${lora_model_path}" >&2
        exit 2
    fi
    if [ ! -f "${lora_model_path}/adapter_model.safetensors" ] && [ ! -f "${lora_model_path}/adapter_model.bin" ]; then
        echo "LORA_MODEL_PATH has no adapter weights (adapter_model.safetensors/.bin): ${lora_model_path}" >&2
        exit 2
    fi
    if [ -n "${latest_checkpoint}" ]; then
        echo "Warning: ${output_dir} already holds ${latest_checkpoint}; resuming from it overrides LORA_MODEL_PATH initialization." >&2
    fi
    # PEFT loads adapter weights with strict=False: tensors whose names or
    # shapes do not fit the freshly injected adapter are skipped with at most a
    # warning and the run silently continues from zero-initialised factors,
    # i.e. from scratch.  Verify the pairing (names, shapes, non-zero weights,
    # mask-token id) on the CPU before spending GPU hours.  CHECK_LORA_COMPAT=0
    # skips the check; LORA_COMPAT_CHECKER overrides the command.
    check_lora_compat=${CHECK_LORA_COMPAT:-1}
    if [ "${check_lora_compat}" = "1" ]; then
        lora_compat_checker=${LORA_COMPAT_CHECKER:-python3 train_scripts/check_lora_adapter_compat.py}
        echo "Verifying that ${lora_model_path} fits ${model_name_or_path} and looks trained (CHECK_LORA_COMPAT=0 skips)"
        if ! ${lora_compat_checker} --base_model_path "${model_name_or_path}" --adapter_path "${lora_model_path}" --trust_remote_code "${trust_remote_code}"; then
            echo "LORA_MODEL_PATH check failed: PEFT would silently skip mismatched tensors and train from scratch. Fix the adapter/base pairing or set CHECK_LORA_COMPAT=0 to launch anyway." >&2
            exit 2
        fi
    fi
    echo "Initializing LoRA from ${lora_model_path} (its rank/alpha/targets apply; LORA_R/LORA_ALPHA are ignored)"
    lora_model_path_arg="--lora_model_path ${lora_model_path}"
fi

save_aggregated_lora_arg=""
if [ "${save_aggregated_lora}" = "1" ] || [ "${save_aggregated_lora}" = "true" ] || [ "${save_aggregated_lora}" = "True" ]; then
    save_aggregated_lora_arg="--save_aggregated_lora true"
fi

preprocessed_dataset_args=""
if [ -n "${preprocessed_dataset_save_path}" ]; then
    if [ -e "${preprocessed_dataset_save_path}" ]; then
        echo "PREPROCESSED_DATASET_SAVE_PATH already exists; choose a new path: ${preprocessed_dataset_save_path}" >&2
        exit 2
    fi
    preprocessed_dataset_args="--preprocessed_dataset_save_path ${preprocessed_dataset_save_path}"
fi
case "${preprocess_only}" in
    1|true|True|TRUE)
        if [ -z "${preprocessed_dataset_save_path}" ]; then
            echo "PREPROCESS_ONLY=1 requires PREPROCESSED_DATASET_SAVE_PATH." >&2
            exit 2
        fi
        preprocessed_dataset_args="${preprocessed_dataset_args} --preprocess_only true"
        ;;
    0|false|False|FALSE) ;;
    *)
        echo "PREPROCESS_ONLY must be 1/true or 0/false; got ${preprocess_only}" >&2
        exit 2
        ;;
esac

# The ``deepspeed`` console script and ``python -m deepspeed.launcher.runner`` are
# the same entry point.  Environments that install DeepSpeed without exposing the
# script on PATH (e.g. ``pip install --user``, some conda setups) can still launch.
deepspeed_launcher=${DEEPSPEED_LAUNCHER:-}
if [ -z "${deepspeed_launcher}" ]; then
    if command -v deepspeed >/dev/null 2>&1; then
        deepspeed_launcher="deepspeed"
    elif python3 -c "import deepspeed" >/dev/null 2>&1; then
        deepspeed_launcher="python3 -m deepspeed.launcher.runner"
        echo "deepspeed CLI not on PATH; launching through ${deepspeed_launcher}" >&2
    else
        echo "DeepSpeed is not installed in this Python environment (no 'deepspeed' command and 'import deepspeed' fails)." >&2
        echo "Activate the training environment or install it: pip install 'deepspeed>=0.14.4'" >&2
        exit 2
    fi
fi

cmd="${deepspeed_launcher} ${deepspeed_args} \
  train_scripts/finetune.py \
    --model_name_or_path ${model_name_or_path} \
    --trust_remote_code ${trust_remote_code} \
    --torch_dtype ${torch_dtype} \
    --mdm ${mdm} \
    --bd_size ${bd_size} \
    --draft_kv_reuse ${draft_kv_reuse} \
    ${draft_depth_set:+--draft_depth_set ${draft_depth_set}} \
    --draft_layer_policy ${draft_layer_policy} \
    --draft_window_blocks ${draft_window_blocks} \
    --draft_distill_alpha ${draft_distill_alpha} \
    --draft_distill_beta ${draft_distill_beta} \
    --draft_distill_topk ${draft_distill_topk} \
    --draft_depth_grad_dummy ${draft_depth_grad_dummy} \
  --draft_mask_pattern "$draft_mask_pattern" \
  --draft_anchor_width "$draft_anchor_width" \
  --draft_num_anchors "$draft_num_anchors" \
    ${dataset_input_arg} \
    ${dataset_cache_arg} \
    ${pretokenization_sampling_args} \
    ${preprocessed_dataset_args} \
    --output_dir ${output_dir} \
    --overwrite_output_dir ${overwrite_output_dir} \
    ${resume_arg} \
    --conversation_template ${conversation_template} \
    --disable_group_texts 0 \
    --pad_mask_token ${pad_mask_token} \
    --block_size ${block_size} \
    --max_steps ${max_steps} \
    --learning_rate ${learning_rate} \
    --lr_scheduler_type ${lr_scheduler_type} \
    --warmup_steps ${warmup_steps} \
    --per_device_train_batch_size ${per_device_train_batch_size} \
    --gradient_accumulation_steps ${gradient_accumulation_steps} \
    --deepspeed ${deepspeed_config} \
    --bf16 \
    --run_name ${run_name} \
    --validation_split_percentage 0 \
    --logging_steps ${logging_steps} \
    --do_train \
    --ddp_timeout ${ddp_timeout} \
    --save_steps ${save_steps} \
    --save_total_limit ${save_total_limit} \
    --save_on_each_node ${save_on_each_node} \
    --dataloader_num_workers ${dataloader_num_workers} \
    --preprocessing_num_workers ${preprocessing_num_workers} \
    --tokenization_batch_size ${tokenization_batch_size} \
    --tokenization_writer_batch_size ${tokenization_writer_batch_size} \
    --gradient_checkpointing 1 \
    --use_lora 1 \
    --lora_r ${lora_r} \
    --lora_alpha ${lora_alpha} \
    --lora_dropout ${lora_dropout} \
    --lora_target_modules ${lora_target_modules} \
    --lora_train_embeddings ${lora_train_embeddings} \
    --lora_train_lm_head ${lora_train_lm_head} \
    --lora_train_norms ${lora_train_norms} \
    ${lora_model_path_arg} \
    ${save_aggregated_lora_arg}"

echo "${cmd}"
eval "${cmd}"

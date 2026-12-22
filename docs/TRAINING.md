# Training TriAD

TriAD is trained in two stages on one node with 4 GPUs (80 GB each; we used H100/H200) using DeepSpeed ZeRO-2.
The global batch is 256 sequences × 2,048 tokens: 4 GPUs × 4 sequences × 16 accumulation steps.

## 1. Environment

```bash
conda create -n triad-train python=3.10 -y && conda activate triad-train
pip install -r train/requirements.txt      # torch 2.7.0, transformers 4.53.1, peft 0.20.0, deepspeed 0.19.2
```

No flash-attn is needed; attention uses PyTorch `flex_attention`.

## 2. Base model

The draft is a LoRA adapter on Qwen3-8B. Training needs a copy of Qwen3-8B with the TriAD model code and the
`|<MASK>|` token (id 151669, inside the existing vocabulary). The weights are unchanged.

```bash
QWEN3_8B=Qwen/Qwen3-8B OUT=models/qwen3_8b_triad_base bash scripts/prepare_base.sh
```

## 3. Data

`split_conversations.py` downloads
[`GaTech-EIC/Qwen3-8B-TriAD-Dataset`](https://huggingface.co/datasets/GaTech-EIC/Qwen3-8B-TriAD-Dataset) and writes the
JSONL parts below; `pack.sh` packs them into 2,048-token sequences. See [`data/README.md`](../data/README.md) for how the conversations were built.
The packed stage-1 sequences can also be downloaded directly with `python data/scripts/fetch_packed.py data/triad_packed`;
stage 2 is built from the locally packed parts below.

```bash
python data/scripts/split_conversations.py data/conversations

# Stage 1: the three parts are packed separately, then merged (data / oci / chat).
bash data/pack.sh data/conversations/base_and_perfectblend_mathcode.jsonl packed/data models/qwen3_8b_triad_base
bash data/pack.sh data/conversations/opencodeinstruct.jsonl               packed/oci  models/qwen3_8b_triad_base
bash data/pack.sh data/conversations/perfectblend_chat.jsonl              packed/chat models/qwen3_8b_triad_base
python data/scripts/merge_packed.py data/triad_packed data=packed/data oci=packed/oci chat=packed/chat

# Stage 2: re-weighted mix of the stage-1 sequences plus one extra pass of the base-set code rows.
bash data/pack.sh data/conversations/base_code.jsonl packed/v2code models/qwen3_8b_triad_base
python data/scripts/build_stage2_mix.py data/triad_packed packed/v2code packed/stage2
```

## 4. Stage 1: CE, 20K steps

```bash
BASE_MODEL=models/qwen3_8b_triad_base STAGE1_DATA=data/triad_packed OUTPUT_DIR=outputs/stage1_ce \
  bash scripts/train_stage1.sh
```

The recipe is in [`train/configs/stage1_ce.env`](../train/configs/stage1_ce.env):

- anchor cross-entropy with position weights w_k = exp(-(k-1)/7);
- learning rate 5e-4, constant after 300 warmup steps;
- LoRA r=256, α=128.

## 5. Stage 2: NLD, 10K steps

```bash
BASE_MODEL=models/qwen3_8b_triad_base STAGE2_DATA=packed/stage2 \
  STAGE1_CKPT=outputs/stage1_ce/checkpoint-20000 OUTPUT_DIR=outputs/stage2_nld \
  bash scripts/train_stage2.sh
```

The recipe is in [`train/configs/stage2_nld.env`](../train/configs/stage2_nld.env):

- distribution matching against the frozen target: KL + TV on the union of top-200 supports at T=3;
- CE on the target's argmax;
- drafts sampled at T=1 during training;
- learning rate 1e-4, constant after 100 warmup steps.

The final adapter is `outputs/stage2_nld/checkpoint-10000`.

## Notes

- Training resumes automatically from the latest complete `checkpoint-*` in `OUTPUT_DIR`.
- To check an installation, set `MAX_STEPS_OVERRIDE=3`. With our data, the first two logged stage-1 losses are 6.7991
  and 6.8944.
- If NCCL fails at the first barrier with `Cuda failure 802 'system not yet initialized'` (NVLink SHARP is
  unavailable on the node), set `NCCL_NVLS_ENABLE=0`.

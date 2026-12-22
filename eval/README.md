# TriAD evaluation

Compare **base autoregressive decoding (AR)**, **TriAD**, **DFlash-b16** and **EAGLE-3** on Qwen3-8B, one NVIDIA GPU, batch size 1. One CLI runs all four. It accepts Hugging Face model IDs **or** local model directories. No Slurm, private dataset, custom Transformers fork, or downloaded model code is required.

**Benchmark policy:** all methods use the original, unmodified Qwen3 BF16 model using PyTorch SDPA. Only the **TriAD draft** uses premerged LoRA weights, packed projections and a Triton KV-overlay attention kernel. There is no packed or Triton *target* verifier. DFlash uses its block of 16 and EAGLE-3 its 16-node verification tree. Matching the target backend does not make the verification graphs identical: tree masks and the hidden features needed for the next proposal differ.

## Install and try it

Use Linux with a CUDA-enabled NVIDIA GPU (SM80 or newer) and enough memory for the target, draft, KV and graphs. The reference machine was a single **H200** with Python 3.12, PyTorch 2.13.0 (CUDA 13.0), Transformers 5.15.0 and Triton 3.7.1. Use a CUDA-enabled PyTorch build appropriate for your driver; CPU-only builds cannot run the benchmark.

```bash
cd eval   # inside the TriAD repository
python3.12 -m venv .venv && source .venv/bin/activate
python -m pip install -e .

# Small inference check (not a performance comparison). Prints the answer and timing.
triad-eval --method triad --prompt "What is 17 + 25?" --show-text \
  --capacity 128 --max-new-tokens 32 --warmup-seconds 0
```

To run **just the base model**, use `--method ar`. It does not download, load or execute any draft model:

```bash
triad-eval --method ar --base-model Qwen/Qwen3-8B --prompt "What is 17 + 25?" \
  --show-text --capacity 128 --max-new-tokens 32 --warmup-seconds 0
```

For the speculative baselines, use `--method dflash` or `--method eagle3`; only that method's draft is loaded. Known IDs use pinned revisions, not a moving `main`; use `--base-revision` / `--draft-revision` to override a Hub revision. Local paths are used directly. An inaccessible or incompatible model is an error, not a silent fallback to another model or slower verifier.

| Argument | Default checkpoint |
|---|---|
| Base (all methods) | [Qwen/Qwen3-8B](https://huggingface.co/Qwen/Qwen3-8B) |
| TriAD draft | [GaTech-EIC/Qwen3-8B-TriAD](https://huggingface.co/GaTech-EIC/Qwen3-8B-TriAD) |
| DFlash draft | [z-lab/Qwen3-8B-DFlash-b16](https://huggingface.co/z-lab/Qwen3-8B-DFlash-b16) |
| EAGLE-3 draft | [AngelSlim/Qwen3-8B_eagle3](https://huggingface.co/AngelSlim/Qwen3-8B_eagle3) |

```bash
# Mix and match a Hub ID and a local directory, or supply *both* as local directories.
triad-eval --method triad --base-model Qwen/Qwen3-8B --draft-model ./Qwen3-8B-TriAD \
  --task gsm8k --temperature 1 --limit 10

# Completely offline: local models + previously frozen input IDs
triad-eval --method eagle3 --base-model ./Qwen3-8B --draft-model ./Qwen3-8B_eagle3 \
  --offline --bundle ./bundle.json --task gsm8k
```

A TriAD adapter directory must contain `adapter_model.safetensors`, `adapter_config.json` and `draft_training_config.json`. The loader supports only the TriAD draft layout (below); it is **not** a generic PEFT inference engine. The DFlash loader supports the original Qwen3 b16 model (not DFlash2). The EAGLE-3 loader supports the corresponding Qwen3-8B head, not arbitrary EAGLE architectures. Base and draft must match. The base must include its tokenizer and safetensors weights.

## Reproduce the seven-task benchmark

```bash
for method in ar triad dflash eagle3; do
  for t in 0 1; do
    triad-eval --method "$method" --temperature "$t" --task all \
      --output-dir "results/$method-t$t"
  done
done
```

Run sequentially on an otherwise idle GPU. The performance defaults are the reference settings: 2,048 new tokens, 4,352-slot KV, 128-token buckets, width 1 for AR / 16 for speculative methods (same 16-slot budget headroom and bucket selection), 60 seconds of excluded warmup, reasoning off. Each method/temperature gets the same **690 requests** across GSM8K, MATH-500, AIME25, HumanEval, MBPP, LiveCodeBench and MT-Bench. Both MT-Bench turns use the same reference history across methods. See [workload, dataset sizes and offline preparation](docs/WORKLOAD.md). Use `--prompt` or `--jsonl` for your own inputs. The smaller check above deliberately changes the budget and number of captured graphs; it is not comparable to a full run.

- **T=0** uses greedy target tokens. **T=1** uses unfiltered categorical target sampling and a fixed seed derived from the request key. Proposals stay greedy. Outputs need not be identical across methods or software versions.
- **Throughput (tok/s)** is the inverse mean of per-request decode seconds per output token on the **uninstrumented** run, not total tokens divided by wall time. Prefill, loading, compilation, graph capture and warmup are excluded. The output count includes the anchor predicted at prefill, as in the reference.
- **Committed/step** averages each request's emitted tokens per decode step, including its correction/bonus but not its prefill anchor. The summary also reports the pooled step-weighted value.
- **Draft and verification ms/step** are summed CUDA-event times divided by decode cycles on a separate profiling replay of the same request. The harness checks greedy plain/profile parity and records sampled parity. For AR there is no proposal or acceptance test: each decode step commits one token, draft time is zero, and `verification_gpu_ms` measures the one-token target forward and sampling. A prefill-only EOS has no decode steps. These are GPU timeline intervals, not isolated kernel durations. This benchmark measures speed, not answer correctness.

Each run creates a **new** directory: `run.json` (configuration, device and resolved models), `requests.jsonl` (per-request measurements), and, only after successful completion, `summary.json` (per-task metrics). Local directories require the user to retain the same model bytes. Expect timing to depend on GPU clocks/power, driver, compiler and hardware; single-method runs do not reproduce the scheduling effects of interleaving multiple models.

## Tests and attribution

```bash
python -m unittest discover -s tests -v
```

Tests use tiny local models; the Triton test needs a compatible GPU. Weights and upstream datasets are **not** distributed here. The DFlash implementation is derived from [Z Lab's DFlash](https://github.com/z-lab/dflash) (MIT); the EAGLE-3 head and tree logic adapt [SafeAI Lab's EAGLE](https://github.com/SafeAILab/EAGLE) (Apache-2.0). See [LICENSE](../LICENSE) and [EAGLE notice](third_party/EAGLE-NOTICE). Model and dataset terms apply separately to their respective assets.

## The TriAD draft

The TriAD draft reuses the target's **last 16 layers as 8 pairs** (20,21) … (34,35), with LoRA-merged weights. In each pair the two attentions run **sequentially** (layer L+1's attention reads the residual after layer L's attention). Layer L's FFN is skipped; the pair keeps **one FFN**, layer L+1's FFN plus the trained `merged_mlp` LoRA, after a trained `merged_norm`. The draft reads the target's own committed KV cache through the Triton overlay kernel and never writes to it. The loader checks `draft_training_config.json` (`draft_layer_policy: "tail_pairs"`, `draft_gap_parallel_ffn_sum: true`, `draft_gap_parallel_layer: false`, `draft_depth_set: [8]`, `draft_pair_mode: "seq"` if recorded) and requires a `merged_norm` tensor per pair.

Pass `--verify-draft` (with an explicit `--draft-model`) to run an untimed check before graph capture: it confirms the eight pairs on layers 20–35, compares the trained `merged_norm` and samples of all 24 gate/up/down projections with the base weights and raw adapter, and compares the packed draft's logits with an unpacked SDPA reference at valid widths 16 and 7. It writes `draft-check.json` and adds the layer pairs and adapter SHA-256 hashes to `run.json`. The check itself is not timed.

```bash
triad-eval --method triad --verify-draft --draft-model ./Qwen3-8B-TriAD \
  --prompt "What is 17 + 25?" --show-text --capacity 128 --max-new-tokens 32 --warmup-seconds 0
```

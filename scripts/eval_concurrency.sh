#!/usr/bin/env bash
# Multi-concurrency throughput: AR / DFlash-b16 / TriAD at B = 1, 2, 4, 8, 16 (continuous batching), T=0, one H200
# per task.  A discarded AR pass warms the GPU first; methods are interleaved per batch size.
#   BASE=<Qwen3-8B dir> TRIAD=<TriAD dir> DFLASH=<DFlash-b16 dir> BUNDLE=<frozen bundle.json> TASK=gsm8k bash scripts/eval_concurrency.sh
set -euo pipefail
: "${BASE:?}" "${TRIAD:?}" "${DFLASH:?}" "${BUNDLE:?}" "${TASK:?}"
triad-eval-concurrency --base-model "$BASE" --triad-draft "$TRIAD" --dflash-draft "$DFLASH" \
  --bundle "$BUNDLE" --task "$TASK" --batch-sizes 1,2,4,8,16 --output-dir "${OUT:-results/concurrency}/$TASK"

#!/usr/bin/env bash
# Reproduce Table 2: AR / TriAD / DFlash-b16 / EAGLE-3 on the seven tasks at T=0 and T=1, on one idle H200.
# All runs go sequentially on the same GPU. One discarded warm-up run comes first (compilation and GPU warm-up).
#
#   bash scripts/eval_table2.sh                     # default: warm-up + each method once per temperature
#   REPEATS=3 bash scripts/eval_table2.sh           # the paper's protocol: speculative methods 3x per temperature
#                                                   # in the order T=0,1,1,0,0,1; Table 2 reports the best repeat
#   METHODS="ar triad" bash scripts/eval_table2.sh  # only some methods (AR is needed for the speedup)
#
# Results: $OUT/<method>-t<T>[-r<k>]/summary.json.  Then:  python scripts/summarize_table2.py $OUT
set -euo pipefail
TRIAD=${TRIAD_DRAFT:-GaTech-EIC/Qwen3-8B-TriAD}
OUT=${OUT:-results/table2}
REPEATS=${REPEATS:-1}
METHODS=${METHODS:-ar triad dflash eagle3}
case "$REPEATS" in 1) ORDER="0 1";; 3) ORDER="0 1 1 0 0 1";; *) echo "REPEATS must be 1 or 3" >&2; exit 2;; esac

run() { # method temperature output-dir
  local extra=(); [ "$1" = triad ] && extra=(--draft-model "$TRIAD")
  triad-eval --method "$1" --temperature "$2" --task all "${extra[@]}" --output-dir "$3"
}

# discarded warm-up: a short TriAD run (compiles kernels, brings the GPU to a steady clock)
triad-eval --method triad --draft-model "$TRIAD" --task gsm8k --temperature 0 --limit 10 --output-dir "$OUT/warmup_discard"

for method in $METHODS; do
  if [ "$method" = ar ] || [ "$REPEATS" = 1 ]; then
    for t in 0 1; do run "$method" "$t" "$OUT/$method-t$t"; done      # AR: once per temperature
  else
    declare -A rep=([0]=0 [1]=0)
    for t in $ORDER; do rep[$t]=$((rep[$t] + 1)); run "$method" "$t" "$OUT/$method-t$t-r${rep[$t]}"; done
    unset rep
  fi
done
python3 "$(dirname "$0")/summarize_table2.py" "$OUT"

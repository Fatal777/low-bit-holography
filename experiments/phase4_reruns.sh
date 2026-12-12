#!/usr/bin/env bash
# Phase 4 network reruns on the clean split: train on DIV2K_train_HR (last 20 usable images held out for
# checkpoint selection), test on all 100 DIV2K_valid_HR images, 30k steps. Mix and STE heads at 1 and 2 bits get
# 3 seeds; Gumbel and round heads (2 bits) get 1 seed. Runs are resumable: re-running this script continues each
# run from its last checkpoint and skips finished ones.
#   bash experiments/phase4_reruns.sh
set -euo pipefail
cd "$(dirname "$0")/.."
TAG=${TAG:-2026-12-12}
COMMON=(--width 8 --crop 512 --batch 4 --steps 30000 --lr 1e-3 --eval-every 2000
        --n-val 20 --n-test 100 --train-data ~/datasets/DIV2K/DIV2K_train_HR)

run() {  # head bits seed
  local out="results/${TAG}_phase4-clean-$1-b$2-s$3"
  if [ -f "$out/metrics.json" ]; then echo "done: $out"; return; fi
  echo "start: $out $(date +%H:%M)"
  .venv/bin/python experiments/phase4_train.py --head "$1" --bits "$2" --set seed="$3" --out "$out" "${COMMON[@]}" \
    > "$out.log" 2>&1 || { echo "FAILED: $out (see $out.log)"; return; }
  echo "end: $out $(date +%H:%M) $(tail -1 "$out.log" | cut -c1-160)"
}

# seed 0 of everything first, so a full comparison exists early
for hb in "mix 2" "ste 2" "mix 1" "ste 1" "gumbel 2" "round 2"; do run $hb 0; done
for s in 1 2; do for hb in "mix 2" "ste 2" "mix 1" "ste 1"; do run $hb $s; done; done

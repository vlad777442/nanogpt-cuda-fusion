#!/usr/bin/env bash
# Multi-seed follow-up to the loss-match gate (shakespeare_char): for each seed, 50 steps of
# eager_det, fused_det, compile and one default-mode eager run. Analysed by
# `python bench/compare_losses.py --seeds`.
set -euo pipefail
cd "$(dirname "$0")/.."
export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0}
CFG=${CFG:-shakespeare_char}
mkdir -p results/loss_match_seeds
for seed in 1 2 3 4 5; do
  run() { .venv/bin/python bench/bench_e2e.py --config $CFG --steps 50 --warmup 0 --no-record --seed $seed \
            --loss-log results/loss_match_seeds/${CFG}_s${seed}_$1.csv "${@:2}" > /dev/null 2>&1; }
  run eager_det --mode eager --deterministic
  run fused_det --mode fused --deterministic
  run compile   --mode compile
  run eager     --mode eager
done

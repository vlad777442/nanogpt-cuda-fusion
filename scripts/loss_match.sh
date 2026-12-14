#!/usr/bin/env bash
# Loss-match gate (CLAUDE.md): fused vs eager, same seed, first 50 steps, both configs.
#   eager_det / fused_det   : --deterministic, so the only difference is the kernels' arithmetic
#   eager_n1..eager_n6      : six default (non-deterministic) eager runs -> run-to-run noise envelope
#   compile / fused_compile : default mode, for reference
# Then: python bench/compare_losses.py
set -euo pipefail
cd "$(dirname "$0")/.."
export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0}
STEPS=${STEPS:-50}
for cfg in shakespeare_char gpt2_124m; do
  run() { .venv/bin/python bench/bench_e2e.py --config $cfg --steps $STEPS --warmup 0 --no-record \
            --loss-log results/loss_match/${cfg}_$1.csv "${@:2}" | grep "step time"; }
  run eager_det     --mode eager --deterministic
  run fused_det     --mode fused --deterministic
  for i in 1 2 3 4 5 6; do run eager_n$i --mode eager; done
  run fused         --mode fused
  run compile       --mode compile
  run fused_compile --mode fused+compile
done

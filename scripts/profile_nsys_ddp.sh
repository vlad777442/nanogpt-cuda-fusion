#!/usr/bin/env bash
# Nsight Systems timeline of 2-GPU DDP training: one report per rank (torchrun launches nsys).
# Usage: scripts/profile_nsys_ddp.sh <config> <mode> <sync: overlap|after|bf16> [steps]
# Analyze with: python bench/analyze_ddp_nsys.py
set -euo pipefail
cd "$(dirname "$0")/.."
CFG=${1:?config}; MODE=${2:?mode}; SYNC=${3:?sync}; STEPS=${4:-20}
NAME="nsys_ddp_${CFG}_${MODE//+/_}_${SYNC}"
CUDA_VISIBLE_DEVICES=0,1 .venv/bin/torchrun --standalone --nproc_per_node=2 --no-python \
  nsys profile -t cuda,nvtx,osrt --capture-range=cudaProfilerApi --capture-range-end=stop \
    --force-overwrite=true -o "profiles/${NAME}_rank%q{RANK}" \
    .venv/bin/python bench/bench_e2e.py --config "$CFG" --mode "$MODE" --ddp-sync "$SYNC" \
      --steps "$STEPS" --warmup 20 --profile
for r in 0 1; do
  nsys export --type sqlite --force-overwrite=true -o "profiles/${NAME}_rank${r}.sqlite" \
    "profiles/${NAME}_rank${r}.nsys-rep" >/dev/null
done
ls profiles/${NAME}_rank*.sqlite

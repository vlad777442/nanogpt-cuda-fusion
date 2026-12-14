#!/usr/bin/env bash
# Nsight Systems timeline of measured training steps (after warmup), then export the
# per-kernel GPU-time summary to results/.
# Usage: scripts/profile_nsys.sh <config> <mode> [steps]
set -euo pipefail
cd "$(dirname "$0")/.."
CFG=${1:?config}; MODE=${2:?mode}; STEPS=${3:-20}
NAME="nsys_${CFG}_${MODE//+/_}"
export CUDA_VISIBLE_DEVICES=0
nsys profile -t cuda,nvtx,osrt --capture-range=cudaProfilerApi --capture-range-end=stop \
  --force-overwrite=true -o "profiles/${NAME}" \
  taskset -c 0,2,4,6,8,10 .venv/bin/python bench/bench_e2e.py \
    --config "$CFG" --mode "$MODE" --steps "$STEPS" --warmup 20 --profile
nsys stats --force-export=true --report cuda_gpu_kern_sum --format csv \
  --output "profiles/${NAME}" "profiles/${NAME}.nsys-rep" >/dev/null
nsys stats --report nvtx_sum --format csv --output "profiles/${NAME}" "profiles/${NAME}.nsys-rep" >/dev/null
ls profiles/${NAME}*

#!/usr/bin/env bash
# Nsight Compute on the M1 target kernels (filtered — never profile a full step unfiltered).
# Needs GPU performance-counter access (RmProfilingAdminOnly=0 or root); fails with
# ERR_NVGPUCTRPERM otherwise. Kernel regexes match the demangled name (--kernel-name-base demangled):
# with ncu's default (function base name) PyTorch's GELU kernels are just 'vectorized_elementwise_kernel'.
# For the kernel-level before/after (M6) use scripts/profile_ncu_kernels.sh instead.
# Usage: scripts/profile_ncu.sh <config> <mode> [kernel-regex-key ...]
#   eager keys: gelu_fwd gelu_bwd ln_fwd ln_bwd bias_reduce (default for eager/compile modes)
#   fused keys: fused_ln_fwd fused_ln_bwd fused_gelu_fwd fused_gelu_bwd (default for fused modes)
set -euo pipefail
cd "$(dirname "$0")/.."
CFG=${1:?config}; MODE=${2:?mode}; shift 2
if [[ $MODE == fused* ]]; then DEF="fused_ln_fwd fused_ln_bwd fused_gelu_fwd fused_gelu_bwd"
else DEF="gelu_fwd gelu_bwd ln_fwd ln_bwd bias_reduce"; fi
KEYS=${*:-$DEF}
declare -A RE=(
  [gelu_fwd]='regex:GeluCUDAKernelImpl'
  [gelu_bwd]='regex:GeluBackwardCUDAKernelImpl'
  [ln_fwd]='regex:vectorized_layer_norm_kernel'
  [ln_bwd]='regex:layer_norm_grad_input_kernel'
  [bias_reduce]='regex:reduce_kernel.*ReduceOp<c10::BFloat16.*sum_functor'
  [fused_ln_fwd]='regex:residual_ln_fwd'
  [fused_ln_bwd]='regex:residual_ln_bwd'
  [fused_gelu_fwd]='regex:bias_gelu_fwd'
  [fused_gelu_bwd]='regex:bias_gelu_bwd'
)
NCU=${NCU:-/usr/local/cuda-12.6/bin/ncu}
export CUDA_VISIBLE_DEVICES=0
for k in $KEYS; do
  "$NCU" --set full --kernel-name-base demangled -k "${RE[$k]}" --launch-skip 50 --launch-count 5 --force-overwrite \
    -o "profiles/ncu_${CFG}_${MODE//+/_}_${k}" \
    .venv/bin/python bench/bench_e2e.py --config "$CFG" --mode "$MODE" --steps 10 --warmup 10 --no-record
  "$NCU" --import "profiles/ncu_${CFG}_${MODE//+/_}_${k}.ncu-rep" --page raw --csv \
    --metrics gpu__time_duration.sum,dram__bytes.sum,dram__throughput.avg.pct_of_peak_sustained_elapsed,sm__throughput.avg.pct_of_peak_sustained_elapsed,sm__warps_active.avg.pct_of_peak_sustained_active \
    > "results/ncu_${CFG}_${MODE//+/_}_${k}.csv"
done

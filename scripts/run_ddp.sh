#!/usr/bin/env bash
# M7 data-parallel protocol: 1-GPU vs 2-GPU DDP (weak scaling: each GPU keeps the config's
# micro-batch, so the global batch doubles), both configs, 3 repeats interleaved across variants,
# 20 warmup + 200 measured steps, bf16 autocast.
#   1gpu:<mode>          plain process on GPU 0, pinned to GPU0-local cores (same as M5b)
#   ddp:<mode>:<sync>    torchrun x2 on GPUs 0,1; each rank pins itself to its GPU's NUMA node
# Summarize with: python bench/summarize_ddp.py
set -euo pipefail
cd "$(dirname "$0")/.."
REPEATS=${REPEATS:-3}
SPECS=${SPECS:-"1gpu:eager 1gpu:fused 1gpu:compile 1gpu:fused+compile ddp:eager:overlap ddp:fused:overlap ddp:compile:overlap ddp:fused+compile:overlap ddp:fused:after ddp:fused+compile:after ddp:fused:bf16 ddp:fused+compile:bf16"}
for cfg in ${CONFIGS:-shakespeare_char gpt2_124m}; do
  for r in $(seq 1 $REPEATS); do
    for spec in $SPECS; do
      IFS=: read -r kind mode sync <<< "$spec"
      note="M7 ddp; $spec; repeat $r/$REPEATS interleaved"
      echo -n "$cfg $spec r$r load=$(cut -d' ' -f1 /proc/loadavg): "
      if [[ $kind == 1gpu ]]; then
        CUDA_VISIBLE_DEVICES=0 taskset -c 0,2,4,6,8,10 .venv/bin/python bench/bench_e2e.py \
          --config $cfg --mode $mode --steps 200 --warmup 20 --note "$note" 2>&1 | grep "step time"
      else
        CUDA_VISIBLE_DEVICES=0,1 .venv/bin/torchrun --standalone --nproc_per_node=2 bench/bench_e2e.py \
          --config $cfg --mode $mode --ddp-sync $sync --steps 200 --warmup 20 --note "$note" 2>&1 | grep "step time"
      fi
    done
  done
done

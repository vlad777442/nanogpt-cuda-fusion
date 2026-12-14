#!/usr/bin/env bash
# M7 data-parallel protocol: 1-GPU vs 2-GPU DDP (weak scaling: each GPU keeps the config's
# micro-batch, so the global batch doubles), both configs, 3 repeats interleaved across variants,
# 20 warmup + 200 measured steps, bf16 autocast.
#   1gpu:<mode>          plain process on GPU 0, pinned to GPU0-local cores (same as M5b)
#   ddp:<mode>:<sync>    torchrun x2 on GPUs 0,1; each rank pins itself to its GPU's NUMA node
# Load gate: before every run, wait until the 1-min load average is below MAX_LOAD (default 8).
# The DDP runs (SHM transport, two processes on both NUMA nodes) degrade 3x when another user's job
# occupies most cores (M7 rows, note "M7 ddp"); the gate applies to every run alike and each row
# still records host_loadavg_1m.
# Summarize with: python bench/summarize_ddp.py --note-prefix "M7b ddp"
set -euo pipefail
cd "$(dirname "$0")/.."
REPEATS=${REPEATS:-3}
START_REPEAT=${START_REPEAT:-1}   # to resume an interrupted protocol
LOGDIR=${LOGDIR:-/data/vesaulov1/tmp/ddp_runs}; mkdir -p "$LOGDIR"
MAX_LOAD=${MAX_LOAD:-8}
TAG=${TAG:-M7b ddp}
wait_for_quiet() {
  local waited=0
  while awk -v m="$MAX_LOAD" '{exit !($1 >= m)}' /proc/loadavg; do sleep 30; waited=$((waited + 30)); done
  [[ $waited -gt 0 ]] && echo -n "(waited ${waited}s) "
  return 0
}
SPECS=${SPECS:-"1gpu:eager 1gpu:fused 1gpu:compile 1gpu:fused+compile ddp:eager:overlap ddp:fused:overlap ddp:compile:overlap ddp:fused+compile:overlap ddp:fused:after ddp:fused+compile:after ddp:fused:bf16 ddp:fused+compile:bf16"}
for cfg in ${CONFIGS:-shakespeare_char gpt2_124m}; do
  for r in $(seq $START_REPEAT $REPEATS); do
    for spec in $SPECS; do
      IFS=: read -r kind mode sync <<< "$spec"
      note="$TAG; $spec; repeat $r/$REPEATS interleaved; load gate <$MAX_LOAD"
      wait_for_quiet
      echo -n "$cfg $spec r$r load=$(cut -d' ' -f1 /proc/loadavg): "
      log="$LOGDIR/${cfg}_${spec//[:+]/_}_r$r.log"   # full output of every run is kept
      if [[ $kind == 1gpu ]]; then
        CUDA_VISIBLE_DEVICES=0 taskset -c 0,2,4,6,8,10 .venv/bin/python bench/bench_e2e.py \
          --config $cfg --mode $mode --steps 200 --warmup 20 --note "$note" > "$log" 2>&1 || true
      else
        CUDA_VISIBLE_DEVICES=0,1 .venv/bin/torchrun --standalone --nproc_per_node=2 bench/bench_e2e.py \
          --config $cfg --mode $mode --ddp-sync $sync --steps 200 --warmup 20 --note "$note" > "$log" 2>&1 || true
      fi
      grep "step time" "$log" || echo "FAILED (see $log)"
    done
  done
done

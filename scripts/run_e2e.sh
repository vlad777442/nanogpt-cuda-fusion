#!/usr/bin/env bash
# M5 end-to-end protocol: every mode, both configs, 3 repeats interleaved across modes,
# 20 warmup + 200 measured steps, bf16 autocast, GPU 0, pinned to GPU0-local cores.
# Ablations: fused with only one of the two ops ("ln", "gelu").
# Summarize with: python bench/summarize_e2e.py --note-prefix "M5b"
set -euo pipefail
cd "$(dirname "$0")/.."
export CUDA_VISIBLE_DEVICES=0
REPEATS=${REPEATS:-3}
for cfg in ${CONFIGS:-shakespeare_char gpt2_124m}; do
  for r in $(seq 1 $REPEATS); do
    for spec in eager fused compile fused+compile fused:ln fused:gelu; do
      mode=${spec%%:*}; which=ln+gelu; [[ $spec == *:* ]] && which=${spec#*:}
      tag=$mode; [[ $spec == fused:* ]] && tag="fused[$which]"
      echo -n "$cfg $tag r$r load=$(cut -d' ' -f1 /proc/loadavg): "
      taskset -c 0,2,4,6,8,10 .venv/bin/python bench/bench_e2e.py --config $cfg --mode $mode \
        --fused-which $which --steps 200 --warmup 20 \
        --note "M5b e2e; $tag; taskset GPU0-local; repeat $r/$REPEATS interleaved" 2>&1 | grep "step time"
    done
  done
done

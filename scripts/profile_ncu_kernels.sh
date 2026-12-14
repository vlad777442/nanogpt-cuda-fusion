#!/usr/bin/env bash
# Nsight Compute, kernel-level before/after (M6): every op/variant/direction of bench/bench_kernels.py
# at one config's shapes, one ncu run per case. bench/ncu_kernels.py runs the case once inside a
# cudaProfilerStart/Stop region and ncu runs with --profile-from-start off, so the report holds exactly
# that case's kernels: no kernel-name filter (a filter on PyTorch's templated kernel names is fragile).
#
# Needs GPU performance counters: run with sudo (RmProfilingAdminOnly=1 on this host). Files written as
# root are chowned back to the invoking user (SUDO_USER) at the end.
#
# Usage: sudo scripts/profile_ncu_kernels.sh [config=gpt2_124m] [setting=autocast]
# Output: profiles/ncu_k_<cfg>_<setting>_<op>_<variant>_<dir>.ncu-rep   (gitignored)
#         results/ncu/<cfg>_<setting>_<op>_<variant>_<dir>.csv          (raw page, all metrics, base units)
#         results/ncu/<cfg>_<setting>_<op>_<variant>_<dir>.txt          (details page, text "screenshot")
# Then:   python bench/summarize_ncu.py
set -uo pipefail
cd "$(dirname "$0")/.."
CFG=${1:-gpt2_124m}; SET=${2:-autocast}
NCU=${NCU:-/usr/local/cuda-12.6/bin/ncu}
PY=.venv/bin/python
export CUDA_VISIBLE_DEVICES=0
mkdir -p results/ncu profiles
fail=0
while read -r op variant dir; do
  name="${CFG}_${SET}_${op}_${variant}_${dir}"
  rep="profiles/ncu_k_${name}"
  echo "== $name"
  rm -f "$rep.ncu-rep"
  if ! "$NCU" --set full --profile-from-start off --force-overwrite -o "$rep" \
        "$PY" bench/ncu_kernels.py --config "$CFG" --setting "$SET" --op "$op" --variant "$variant" --dir "$dir" \
        > "results/ncu/${name}.log" 2>&1 || [[ ! -f "$rep.ncu-rep" ]]; then
    echo "   FAILED (see results/ncu/${name}.log)"; fail=$((fail + 1)); continue
  fi
  "$NCU" --import "$rep.ncu-rep" --page raw --csv --print-units base > "results/ncu/${name}.csv"
  "$NCU" --import "$rep.ncu-rep" --page details --print-units base > "results/ncu/${name}.txt"
  rm -f "results/ncu/${name}.log"
done < <("$PY" bench/ncu_kernels.py --list)
if [[ -n ${SUDO_USER:-} ]]; then
  chown -R "$SUDO_USER": results/ncu profiles/ncu_k_* 2>/dev/null || true
fi
echo "done; $fail case(s) failed"

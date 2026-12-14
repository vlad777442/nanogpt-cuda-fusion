"""One kernel-benchmark case inside a cudaProfilerStart/Stop region, for Nsight Compute.

Runs the same cases as bench/bench_kernels.py (same shapes, dtypes and variants), but executes exactly
one (op, variant, direction) once inside the profiler region, after warmup. Run under
`ncu --profile-from-start off` (scripts/profile_ncu_kernels.sh), so that every kernel in the report
belongs to that case and no kernel-name filter is needed. An eager or compiled variant may launch
several kernels; bench/summarize_ncu.py sums them per case.

Usage (normally via scripts/profile_ncu_kernels.sh):
  python bench/ncu_kernels.py --config gpt2_124m --setting autocast --op bias_gelu --variant fused_naive --dir bwd
  python bench/ncu_kernels.py --list    # print every op/variant/dir case, one per line
"""
import argparse
import os
import sys

import torch

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(REPO, "bench"))
from bench_e2e import CONFIGS  # noqa: E402
from bench_kernels import SETTINGS, bias_gelu_cases, residual_ln_cases  # noqa: E402

VARIANTS = {
    "residual_ln": ["eager", "compile", "fused", "fused_generic", "fused_naive"],
    "bias_gelu": ["eager", "eager_gelu_only", "compile", "fused", "fused_generic", "fused_naive"],
}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--config", choices=CONFIGS, default="gpt2_124m")
    p.add_argument("--setting", choices=SETTINGS, default="autocast")
    p.add_argument("--op", choices=VARIANTS)
    p.add_argument("--variant")
    p.add_argument("--dir", choices=["fwd", "bwd"])
    p.add_argument("--warmup", type=int, default=5)
    p.add_argument("--list", action="store_true")
    a = p.parse_args()
    if a.list:
        for op, vs in VARIANTS.items():
            for v in vs:
                for d in ("fwd", "bwd"):
                    print(op, v, d)
        return
    if not (a.op and a.variant and a.dir) or a.variant not in VARIANTS[a.op]:
        p.error(f"need --op, --variant (one of {VARIANTS.get(a.op)}) and --dir")

    torch.backends.cuda.matmul.allow_tf32 = True
    c = CONFIGS[a.config]
    M, C = c["batch_size"] * c["block_size"], c["n_embd"]
    s = SETTINGS[a.setting]
    cases = residual_ln_cases(M, C, s, bias=True) if a.op == "residual_ln" else bias_gelu_cases(M, 4 * C, s)
    # the generators build (and for compile, compile) each variant before yielding it, so stop at ours
    for name, fwd, bwd, _, _ in cases:
        if name == a.variant:
            fn = fwd if a.dir == "fwd" else bwd
            break
    for _ in range(a.warmup):
        fn()
    torch.cuda.synchronize()
    torch.cuda.cudart().cudaProfilerStart()
    torch.cuda.nvtx.range_push(f"{a.op}/{a.variant}/{a.dir}")
    fn()
    torch.cuda.nvtx.range_pop()
    torch.cuda.synchronize()
    torch.cuda.cudart().cudaProfilerStop()


if __name__ == "__main__":
    main()

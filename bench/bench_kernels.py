"""Kernel-level benchmark: fused ops vs eager PyTorch vs torch.compile.

For each op, model shape and dtype setting, times forward and backward separately with CUDA
events (one event pair per iteration; warmup excluded) and reports median / p10 / p90 / mean / std
in microseconds plus *effective* bandwidth = analytic minimum bytes of the op / median time
(the same byte count for every variant, so GB/s is directly comparable; a variant that moves
more bytes than the minimum shows up as lower effective bandwidth).

Timing is GPU time: see time_fn (the GPU is kept ahead of the CPU, as in training).

Variants
  residual+LN   eager     x + h; F.layer_norm; .to(y_dtype)   (what nanoGPT eager does under autocast,
                          including the cast to bf16 that the next matmul performs)
                compile   torch.compile of the same function
                fused / fused_generic / fused_naive
  bias+GELU     eager     F.gelu(h + b.to(h.dtype))  (unfused; bias cast as autocast's addmm does)
                eager_gelu_only  F.gelu(z): eager's real forward cost, since nanoGPT eager applies the
                          bias inside the cuBLAS epilogue (lower bound, not a like-for-like op)
                compile   torch.compile of F.gelu(h + b)
                fused / fused_generic / fused_naive

Usage: CUDA_VISIBLE_DEVICES=0 taskset -c 0,2,4,6,8,10 python bench/bench_kernels.py
"""
import argparse
import csv
import datetime
import os
import platform
import sys

import numpy as np
import torch
import torch.nn.functional as F

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(REPO, "bench"))
from bench_e2e import CONFIGS, git_commit, gpu_query, physical_gpu_id  # noqa: E402
from fused_ops import fused_bias_gelu, fused_residual_ln  # noqa: E402

PEAK_GBPS = 640.0
DT = {"fp32": torch.float32, "bf16": torch.bfloat16}
# dtype settings: (x / residual, h / branch output, params, y) for residual+LN; (h, bias) for GELU
SETTINGS = {
    "autocast": dict(x="fp32", h="bf16", p="fp32", y="bf16"),
    "fp32": dict(x="fp32", h="fp32", p="fp32", y="fp32"),
}


def time_fn(fn, warmup, iters):
    """Per-iteration GPU time (us) with CUDA events, with the GPU running ahead of the CPU.

    The backward calls go through the autograd engine, whose CPU cost per call can exceed the GPU
    time of the kernels; timed naively, the events would then include GPU idle gaps. In training
    the GPU is ahead of the CPU (gpt2_124m: 99.6% busy), so GPU time is what matters. A
    torch.cuda._sleep long enough to cover the CPU enqueue time of all iterations is queued first;
    the iterations then execute back-to-back on the GPU.
    """
    import time
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(10):
        fn()
    cpu_us = (time.perf_counter() - t0) / 10 * 1e6
    torch.cuda.synchronize()
    st = [torch.cuda.Event(enable_timing=True) for _ in range(iters)]
    en = [torch.cuda.Event(enable_timing=True) for _ in range(iters)]
    # cycles = us * 2100 (max SM clock 2.1 GHz) -> sleep lasts at least the intended time
    torch.cuda._sleep(int(2100 * (cpu_us * iters * 3 + 2000)))
    for i in range(iters):
        st[i].record()
        fn()
        en[i].record()
    torch.cuda.synchronize()
    t = np.array([s.elapsed_time(e) * 1e3 for s, e in zip(st, en)])  # us
    # GPU idle time between consecutive iterations: ~0 when the GPU really ran back-to-back
    gaps = np.array([en[i].elapsed_time(st[i + 1]) * 1e3 for i in range(iters - 1)])
    return t, float(gaps.max())


def nbytes(dtype):
    return torch.tensor([], dtype=DT[dtype]).element_size()


# ------------------------------------------------------------------ residual + LayerNorm
def residual_ln_cases(M, C, s, bias):
    xd, hd, pd, yd = DT[s["x"]], DT[s["h"]], DT[s["p"]], DT[s["y"]]
    g = torch.Generator(device="cuda").manual_seed(0)
    x = torch.randn(M, C, device="cuda", generator=g, dtype=torch.float32).to(xd)
    h = torch.randn(M, C, device="cuda", generator=g, dtype=torch.float32).to(hd)
    w = (1 + 0.1 * torch.randn(C, device="cuda", generator=g)).to(pd)
    b = (0.1 * torch.randn(C, device="cuda", generator=g)).to(pd) if bias else None
    gy = torch.randn(M, C, device="cuda", generator=g).to(yd)
    gx = torch.randn(M, C, device="cuda", generator=g).to(xd)

    def eager(x, h, w, b):
        xo = x + h
        return xo, F.layer_norm(xo, (C,), w, b, 1e-5).to(yd)

    compiled = torch.compile(eager, dynamic=False)
    fused = {impl: (lambda impl: lambda x, h, w, b: fused_residual_ln(x, h, w, b, 1e-5, yd, impl))(impl)
             for impl in ("auto", "generic", "naive")}
    variants = {"eager": eager, "compile": compiled, "fused": fused["auto"],
                "fused_generic": fused["generic"], "fused_naive": fused["naive"]}

    E = M * C
    p_bytes = C * nbytes(s["p"]) * (2 if bias else 1)
    fwd_bytes = E * (2 * nbytes(s["x"]) + nbytes(s["h"]) + nbytes(s["y"])) + p_bytes + 2 * M * 4
    # bwd: read dy, grad_x_out, x_out, mean/rstd, w; write dx (and dh when its dtype differs)
    bwd_bytes = (E * (nbytes(s["y"]) + 2 * nbytes(s["x"]) + nbytes(s["x"])
                      + (nbytes(s["h"]) if s["h"] != s["x"] else 0)) + 2 * M * 4 + 2 * p_bytes)
    leaves = [x, h, w] + ([b] if bias else [])
    for name, fn in variants.items():
        def fwd(fn=fn):
            with torch.no_grad():
                fn(x, h, w, b)
        ins = [t.detach().clone().requires_grad_(True) for t in leaves]
        args = ins + ([] if bias else [None])
        xo, y = fn(*args)

        def bwd(xo=xo, y=y, ins=ins):
            torch.autograd.grad((xo, y), ins, (gx, gy), retain_graph=True)
        yield name, fwd, bwd, fwd_bytes, bwd_bytes


# ------------------------------------------------------------------ bias + GELU
def bias_gelu_cases(M, N, s):
    hd, bd = DT[s["h"]], DT[s["p"]]
    g = torch.Generator(device="cuda").manual_seed(0)
    h = torch.randn(M, N, device="cuda", generator=g).to(hd)
    b = (0.1 * torch.randn(N, device="cuda", generator=g)).to(bd)
    gy = torch.randn(M, N, device="cuda", generator=g).to(hd)

    def eager(h, b):
        # unfused eager: bias add then GELU. Under autocast, addmm casts the fp32 bias to bf16 and the
        # add happens in bf16, so do the same here (an fp32 bias would otherwise promote h + b to fp32)
        return F.gelu(h + b.to(hd))

    def gelu_only(h, b):
        return F.gelu(h)

    compiled = torch.compile(eager, dynamic=False)
    variants = {"eager": eager, "eager_gelu_only": gelu_only, "compile": compiled,
                "fused": lambda h, b: fused_bias_gelu(h, b, "auto"),
                "fused_generic": lambda h, b: fused_bias_gelu(h, b, "generic"),
                "fused_naive": lambda h, b: fused_bias_gelu(h, b, "naive")}
    E = M * N
    fwd_bytes = E * 2 * nbytes(s["h"]) + N * nbytes(s["p"])
    bwd_bytes = E * 3 * nbytes(s["h"]) + 2 * N * nbytes(s["p"])  # read dy, h; write dh; b, db
    for name, fn in variants.items():
        def fwd(fn=fn):
            with torch.no_grad():
                fn(h, b)
        hi, bi = h.detach().clone().requires_grad_(True), b.detach().clone().requires_grad_(True)
        y = fn(hi, bi)

        def bwd(y=y, hi=hi, bi=bi, name=name):
            if name == "eager_gelu_only":  # no bias grad: GELU backward only
                torch.autograd.grad(y, (hi,), gy, retain_graph=True)
            else:
                torch.autograd.grad(y, (hi, bi), gy, retain_graph=True)
        yield name, fwd, bwd, fwd_bytes, bwd_bytes


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--configs", nargs="+", default=list(CONFIGS))
    p.add_argument("--settings", nargs="+", default=list(SETTINGS))
    p.add_argument("--ops", nargs="+", default=["residual_ln", "bias_gelu"])
    p.add_argument("--warmup", type=int, default=20)
    p.add_argument("--iters", type=int, default=200)
    p.add_argument("--out", default=os.path.join(REPO, "results", "kernels.csv"))
    p.add_argument("--clock-locked", default="no")
    p.add_argument("--note", default="")
    p.add_argument("--no-record", action="store_true")
    args = p.parse_args()

    torch.backends.cuda.matmul.allow_tf32 = True
    gid = physical_gpu_id()
    name, _, _, _, drv = gpu_query(gid, "name,uuid,temperature.gpu,clocks.sm,driver_version")
    meta = dict(git_commit=git_commit(), gpu_id=gid, gpu_name=name, driver=drv, cuda=torch.version.cuda,
                torch=torch.__version__, python=platform.python_version(), clock_locked=args.clock_locked,
                warmup=args.warmup, iters=args.iters, note=args.note)
    rows = []
    for cfg in args.configs:
        c = CONFIGS[cfg]
        M, C = c["batch_size"] * c["block_size"], c["n_embd"]
        for sname in args.settings:
            s = SETTINGS[sname]
            jobs = []
            if "residual_ln" in args.ops:
                jobs.append(("residual_ln", C, residual_ln_cases(M, C, s, bias=True)))
            if "bias_gelu" in args.ops:
                jobs.append(("bias_gelu", 4 * C, bias_gelu_cases(M, 4 * C, s)))
            for op, width, cases in jobs:
                for variant, fwd, bwd, fb, bb in cases:
                    for direction, fn, by in (("fwd", fwd, fb), ("bwd", bwd, bb)):
                        t, max_gap = time_fn(fn, args.warmup, args.iters)
                        med = float(np.median(t))
                        gbps = by / (med * 1e3)
                        temp, clk = gpu_query(gid, "temperature.gpu,clocks.sm")
                        row = dict(timestamp=datetime.datetime.now().isoformat(timespec="seconds"),
                                   op=op, direction=direction, variant=variant, config=cfg, dtypes=sname,
                                   rows=M, width=width, median_us=round(med, 2),
                                   p10_us=round(float(np.percentile(t, 10)), 2),
                                   p90_us=round(float(np.percentile(t, 90)), 2),
                                   mean_us=round(float(t.mean()), 2), std_us=round(float(t.std(ddof=1)), 2),
                                   min_bytes=by, eff_gbps=round(gbps, 1),
                                   pct_of_640=round(100 * gbps / PEAK_GBPS, 1), max_gap_us=round(max_gap, 1),
                                   gpu_temp_c=temp, sm_clock_mhz=clk, **meta)
                        rows.append(row)
                        print(f"{op:11s} {direction} {cfg:16s} {sname:8s} {variant:16s} "
                              f"{med:9.1f} us  (p10 {row['p10_us']:.1f}, p90 {row['p90_us']:.1f})  "
                              f"{gbps:6.1f} GB/s  {row['pct_of_640']:5.1f}%  gap {max_gap:.1f}us", flush=True)
    if not args.no_record:
        os.makedirs(os.path.dirname(args.out), exist_ok=True)
        old, fields = [], list(rows[0])
        if os.path.exists(args.out):
            with open(args.out, newline="") as f:
                r = csv.DictReader(f)
                old = list(r)
                fields = list(r.fieldnames) + [k for k in fields if k not in r.fieldnames]
        with open(args.out, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=fields, restval="")
            w.writeheader()
            w.writerows(old + rows)
        print(f"wrote {len(rows)} rows to {args.out}")


if __name__ == "__main__":
    main()

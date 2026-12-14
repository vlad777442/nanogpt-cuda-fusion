"""Turn nsys kernel summaries into M1 tables in results/.

Inputs (made by scripts/profile_nsys.sh), per <config>_<mode>:
    profiles/nsys_<cfg>_<mode>.sqlite                   (kernels + NVTX phase per kernel)
    profiles/nsys_<cfg>_<mode>.nsys-rep                 (for nvtx_gpu_proj_sum: GPU time per step)
Outputs:
    results/m1_kernels_<cfg>_<mode>.csv  every kernel: category, ms/step, calls/step, avg us, % GPU time
    results/m1_categories.csv            ms/step per category, all profiled runs
    results/m1_bandwidth.csv             achieved DRAM bandwidth of target memory-bound kernels (eager),
                                         from analytic bytes / nsys mean kernel duration
    results/m1_summary.md                the above as markdown

Durations are nsys GPU timestamps at the (unlocked) running clocks, not ncu durations.
"""
import argparse
import csv
import os
import re
import subprocess
import sys

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(REPO, "bench"))
from bench_e2e import CONFIGS  # noqa: E402

PEAK_GBPS = 640.0

# First match wins: order encodes priority for Triton kernels that fuse several ops
# (e.g. "..._to_copy_add_native_layer_norm_backward..." is a LayerNorm-backward kernel).
CATEGORIES = [
    ("attention", r"flash_|fmha|scaled_dot_product|_efficient_attention"),
    ("gemm", r"gemm|cutlass|xmma|cublas|ampere_bf16|sm80_|matmul|addmm|_mm_"),
    ("layernorm", r"layer_norm|GammaBeta|RowwiseMoments|fused::residual_ln|fused::ln_col_reduce|fused::ln_gamma_beta"),
    ("softmax_xent", r"SoftMax|softmax|nll_loss"),
    ("gelu", r"Gelu|gelu|fused::col_reduce"),
    ("optimizer", r"FusedAdam|_fused_adam"),
    ("grad_clip", r"lpnorm|NormTwoOps|norm_kernel|_foreach_|TensorListMetadata|LpNorm"),
    ("bias_grad_reduce", r"reduce_kernel.*sum|ReduceOp.*sum|triton_red_fused_sum|triton_per_fused_sum"),
    ("embedding", r"embedding|indexSelect|index_select|indexing_backward|index_put|scatter"),
    ("add", r"CUDAFunctor_add|CUDAFunctorOnSelf_add|triton_poi_fused_add"),
    ("dtype_cast", r"bfloat16_copy|_to_copy|to_copy"),
    ("copy_cat", r"direct_copy|CatArray|copy_kernel|cat_|transpose|clone"),
    ("fill", r"FillFunctor|fill_|zero"),
]

def categorize(name):
    for cat, pat in CATEGORIES:
        if re.search(pat, name):
            return cat
    return "other"


def read_kernels(sqlite_path):
    """Per (kernel name, phase) totals from the nsys SQLite export.

    Phase = the NVTX range (forward / backward / optimizer) whose wall-time window contains
    the kernel's launch API call. Matched by time, not thread: autograd launches backward
    kernels from its worker thread while the main thread sits inside loss.backward().
    """
    import bisect
    import sqlite3
    con = sqlite3.connect(sqlite_path)
    ranges = sorted(con.execute(
        "SELECT start, end, text FROM NVTX_EVENTS WHERE text IN ('forward','backward','optimizer')"))
    steps = sum(1 for r in ranges if r[2] == "forward")
    starts = [r[0] for r in ranges]
    q = """SELECT s.value, k.end - k.start, r.start
           FROM CUPTI_ACTIVITY_KIND_KERNEL k
           JOIN CUPTI_ACTIVITY_KIND_RUNTIME r ON r.correlationId = k.correlationId
           JOIN StringIds s ON s.id = k.demangledName"""
    agg = {}
    for name, dur, launch in con.execute(q):
        i = bisect.bisect_right(starts, launch) - 1
        phase = ranges[i][2] if i >= 0 and launch <= ranges[i][1] else "none"
        d = agg.setdefault((name, phase), [0, 0, []])
        d[0] += dur; d[1] += 1; d[2].append(dur)
    rows = []
    for (name, phase), (tot, n, durs) in agg.items():
        durs.sort()
        rows.append(dict(category=categorize(name), phase=phase, ms_per_step=tot / 1e6 / steps,
                         calls_per_step=n / steps, avg_us=tot / n / 1e3,
                         med_us=durs[len(durs) // 2] / 1e3, name=name))
    rows.sort(key=lambda r: -r["ms_per_step"])
    total = sum(r["ms_per_step"] for r in rows)
    for r in rows:
        r["pct_gpu_time"] = 100 * r["ms_per_step"] / total
    return rows, total, steps


def gpu_step_ms(rep, scratch):
    """Mean GPU-projected duration of NVTX 'step N' ranges (first ignored as capture edge)."""
    out = os.path.join(scratch, os.path.basename(rep).replace(".nsys-rep", ""))
    subprocess.run(["nsys", "stats", "--force-export=false", "--report", "nvtx_gpu_proj_sum",
                    "--format", "csv", "--force-overwrite=true", "-o", out, rep],
                   check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    steps = []
    for r in csv.DictReader(open(out + "_nvtx_gpu_proj_sum.csv")):
        m = re.match(r":?step (\d+)$", r["Range"])
        if m:
            steps.append((int(m.group(1)), float(r["Total Proj Time (ns)"]) / 1e6))
    steps.sort()
    vals = [v for _, v in steps[1:]] or [v for _, v in steps]
    return sum(vals) / len(vals), len(steps)


def analytic_bytes(cfg):
    """Bytes moved per call by the eager kernels we target (bf16 autocast).

    Under autocast, F.layer_norm runs in fp32 (fp32 in/out); c_fc output and GELU are bf16.
    M = B*T rows, C = n_embd, H = 4C. Small terms (LN weight/bias, mean/rstd) included.
    """
    c = CONFIGS[cfg]
    M, C = c["batch_size"] * c["block_size"], c["n_embd"]
    H = 4 * C
    return {
        # name regex -> (label, bytes)
        r"GeluCUDAKernelImpl": ("GELU fwd (bf16 in, bf16 out)", 2 * M * H * 2),
        r"GeluBackwardCUDAKernelImpl": ("GELU bwd (bf16 dy, x in; dx out)", 3 * M * H * 2),
        r"vectorized_layer_norm_kernel": ("LayerNorm fwd (fp32 x in, fp32 y out, mean/rstd)",
                                          2 * M * C * 4 + 2 * M * 4 + 2 * C * 4),
        r"layer_norm_grad_input_kernel": ("LayerNorm bwd dx (fp32 dy, x in; dx out)",
                                          3 * M * C * 4 + 2 * M * 4 + C * 4),
    }


def write_csv(path, rows, fields):
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        w.writeheader()
        for r in rows:
            w.writerow({k: (round(v, 4) if isinstance(v, float) else v) for k, v in r.items()})


def md_table(rows, fields, fmt=None):
    fmt = fmt or {}
    out = ["| " + " | ".join(fields) + " |", "|" + "---|" * len(fields)]
    for r in rows:
        out.append("| " + " | ".join(
            (fmt.get(k, "{:.3f}").format(r[k]) if isinstance(r[k], float) else str(r[k]))
            for k in fields) + " |")
    return "\n".join(out)


GROUPS = {  # category -> row of the mode comparison
    "layernorm": "LayerNorm + residual adds", "add": "LayerNorm + residual adds",
    "gelu": "GELU + bias-grad reductions", "bias_grad_reduce": "GELU + bias-grad reductions",
    "dtype_cast": "dtype casts + copies", "copy_cat": "dtype casts + copies",
    "gemm": "GEMM", "attention": "attention", "softmax_xent": "cross-entropy",
    "optimizer": "AdamW + grad clip", "grad_clip": "AdamW + grad clip",
}


def compare_modes(cat_rows, step_ms_by_run, res):
    """Per config: GPU ms/step by category group for every profiled mode (results/m5_breakdown.md)."""
    import pandas as pd
    df = pd.DataFrame(cat_rows)
    df["group"] = df["category"].map(GROUPS).fillna("other (embedding, fill, ...)")
    out = ["# GPU time per step by category and mode (nsys)\n",
           "Generated by `bench/analyze_nsys.py` (20 profiled steps after 20 warmup, bf16 autocast, GPU 0). "
           "Summed kernel time per step; forward + backward + optimizer.\n"]
    order = ["eager", "fused", "compile", "fused+compile"]
    for cfg in df.config.unique():
        p = df[df.config == cfg].pivot_table(index="group", columns="mode", values="ms_per_step", aggfunc="sum").fillna(0.0)
        cols = [m for m in order if m in p.columns]
        p = p[cols].sort_values(cols[0], ascending=False)
        out.append(f"\n## {cfg}\n")
        out.append("| group | " + " | ".join(cols) + " |")
        out.append("|---|" + "---|" * len(cols))
        for g, r in p.iterrows():
            out.append(f"| {g} | " + " | ".join(f"{r[c]:.2f}" for c in cols) + " |")
        out.append("| **summed kernel time** | " + " | ".join(f"**{p[c].sum():.2f}**" for c in cols) + " |")
        out.append("| GPU step time (NVTX-projected) | " +
                   " | ".join(f"{step_ms_by_run[(cfg, c)][0]:.2f}" for c in cols) + " |")
        out.append("| GPU busy | " + " | ".join(
            f"{100 * step_ms_by_run[(cfg, c)][1] / step_ms_by_run[(cfg, c)][0]:.1f}%" for c in cols) + " |")
    open(os.path.join(res, "m5_breakdown.md"), "w").write("\n".join(out) + "\n")
    print("\n".join(out))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--runs", nargs="+", default=[
        "shakespeare_char:eager", "shakespeare_char:compile", "gpt2_124m:eager", "gpt2_124m:compile",
        "shakespeare_char:fused", "shakespeare_char:fused+compile", "gpt2_124m:fused", "gpt2_124m:fused+compile"])
    p.add_argument("--steps", type=int, default=20, help="profiled steps per run")
    p.add_argument("--top", type=int, default=15)
    p.add_argument("--scratch", default=os.path.join(REPO, "profiles"))
    args = p.parse_args()

    res = os.path.join(REPO, "results")
    step_ms_by_run = {}
    cat_rows, bw_rows, md = [], [], ["# M1: Nsight Systems kernel breakdown\n",
        "Generated by `bench/analyze_nsys.py` from `scripts/profile_nsys.sh` runs "
        f"({args.steps} profiled steps after 20 warmup, bf16 autocast, GPU 0, clocks not locked). "
        "`ms/step` = summed kernel time / steps.\n"]
    for run in args.runs:
        cfg, mode = run.split(":")
        tag = f"{cfg}_{mode.replace('+', '_')}"
        base = os.path.join(REPO, "profiles", f"nsys_{tag}")
        kernels, total, nsteps_k = read_kernels(base + ".sqlite")
        assert nsteps_k == args.steps, (run, nsteps_k)
        step_ms, nsteps = gpu_step_ms(base + ".nsys-rep", args.scratch)
        step_ms_by_run[(cfg, mode)] = (step_ms, total)
        write_csv(os.path.join(res, f"m1_kernels_{tag}.csv"), kernels,
                  ["category", "phase", "ms_per_step", "pct_gpu_time", "calls_per_step", "avg_us", "med_us", "name"])

        cats = {}
        for k in kernels:
            d = cats.setdefault((k["category"], k["phase"]), dict(ms=0.0, calls=0.0, kinds=0))
            d["ms"] += k["ms_per_step"]; d["calls"] += k["calls_per_step"]; d["kinds"] += 1
        crow = sorted(({"config": cfg, "mode": mode, "category": c[0], "phase": c[1], "ms_per_step": d["ms"],
                        "pct_gpu_time": 100 * d["ms"] / total, "calls_per_step": d["calls"],
                        "distinct_kernels": d["kinds"]} for c, d in cats.items()),
                      key=lambda r: -r["ms_per_step"])
        cat_rows += crow

        md.append(f"\n## {cfg} / {mode}\n")
        md.append(f"GPU step time (NVTX projected, mean of {nsteps - 1} steps): **{step_ms:.2f} ms**; "
                  f"summed kernel time {total:.2f} ms/step → GPU busy {100 * total / step_ms:.1f}%; "
                  f"{sum(k['calls_per_step'] for k in kernels):.0f} kernel launches/step.\n")
        md.append("### By category\n")
        md.append(md_table(crow, ["category", "phase", "ms_per_step", "pct_gpu_time", "calls_per_step",
                                  "distinct_kernels"], {"pct_gpu_time": "{:.1f}", "calls_per_step": "{:.0f}"}))
        md.append(f"\n\n### Top {args.top} kernels\n")
        top = [dict(k, name=k["name"][:90].replace("|", "/")) for k in kernels[:args.top]]
        md.append(md_table(top, ["category", "phase", "ms_per_step", "pct_gpu_time", "calls_per_step", "avg_us", "name"],
                           {"pct_gpu_time": "{:.1f}", "calls_per_step": "{:.0f}", "avg_us": "{:.1f}"}))
        md.append("\n")

        if mode == "eager":
            for pat, (label, nbytes) in analytic_bytes(cfg).items():
                for k in kernels:
                    if re.search(pat, k["name"]) and k["phase"] in ("forward", "backward"):
                        gbps = nbytes / (k["avg_us"] * 1e3)
                        bw_rows.append(dict(config=cfg, kernel=label, calls_per_step=k["calls_per_step"],
                                            avg_us=k["avg_us"], mbytes_per_call=nbytes / 1e6,
                                            achieved_gbps=gbps, pct_of_640=100 * gbps / PEAK_GBPS,
                                            ms_per_step=k["ms_per_step"], name=k["name"][:120]))

    write_csv(os.path.join(res, "m1_categories.csv"), cat_rows,
              ["config", "mode", "category", "phase", "ms_per_step", "pct_gpu_time", "calls_per_step", "distinct_kernels"])
    bw_fields = ["config", "kernel", "calls_per_step", "avg_us", "mbytes_per_call", "achieved_gbps",
                 "pct_of_640", "ms_per_step", "name"]
    write_csv(os.path.join(res, "m1_bandwidth.csv"), bw_rows, bw_fields)
    md.append("\n## Achieved DRAM bandwidth of target kernels (eager, analytic bytes / nsys mean duration)\n")
    md.append("Bytes are the minimum traffic per call (each input read once, each output written once). "
              "Not yet cross-checked with ncu `dram__bytes` (counters restricted on this host).\n")
    md.append(md_table(bw_rows, bw_fields[:-1], {"calls_per_step": "{:.0f}", "avg_us": "{:.1f}",
                                                  "mbytes_per_call": "{:.2f}", "achieved_gbps": "{:.1f}",
                                                  "pct_of_640": "{:.1f}"}))
    open(os.path.join(res, "m1_summary.md"), "w").write("\n".join(md) + "\n")
    compare_modes(cat_rows, step_ms_by_run, res)
    print("\n".join(md))


if __name__ == "__main__":
    main()

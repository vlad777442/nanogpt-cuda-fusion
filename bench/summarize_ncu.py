"""Summarize the Nsight Compute kernel-level runs (scripts/profile_ncu_kernels.sh) -> results/ncu_summary.md
and results/ncu_before_after.png.

Per case (op / direction / variant), the kernels in the report are summed:
  dram bytes (read + write)  vs the analytic minimum bytes used for effective bandwidth in
                             results/kernels.csv (same shapes, same dtypes): ratio 1.00 = no excess traffic.
                             ncu flushes caches before each kernel (--cache-control all), so this is a
                             cold-cache count, as in training where every tensor is far larger than L2.
  DRAM throughput % of peak  time-weighted mean of dram__throughput over the case's kernels
  duration                   ncu's gpu__time_duration at ncu's locked base clocks. Only comparable with
                             other ncu durations, never with the CUDA-event times in kernels.csv.
Plus a per-kernel table (grid, block, registers, occupancy, sectors per global load/store request).

Usage: python bench/summarize_ncu.py [--config gpt2_124m] [--setting autocast]
"""
import argparse
import glob
import io
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RES = os.path.join(REPO, "results")
OPS = [("residual_ln", "fwd"), ("residual_ln", "bwd"), ("bias_gelu", "fwd"), ("bias_gelu", "bwd")]
VARIANTS = ["eager", "eager_gelu_only", "compile", "fused_naive", "fused_generic", "fused"]
M = {  # short name -> ncu metric
    "dur_ns": "gpu__time_duration.sum",
    "rd": "dram__bytes_read.sum",
    "wr": "dram__bytes_write.sum",
    "dram_bps": "dram__bytes.sum.per_second",
    "dram_peak_bpc": "dram__bytes.sum.peak_sustained",   # bytes per DRAM cycle
    "dram_hz": "dram__cycles_elapsed.avg.per_second",
    "sm_hz": "sm__cycles_elapsed.avg.per_second",
    "sm_pct": "sm__throughput.avg.pct_of_peak_sustained_elapsed",
    "occ": "sm__warps_active.avg.pct_of_peak_sustained_active",
    "occ_theory": "sm__maximum_warps_per_active_cycle_pct",
    "regs": "launch__registers_per_thread",
    "ld_sec": "l1tex__t_sectors_pipe_lsu_mem_global_op_ld.sum",
    "ld_req": "l1tex__t_requests_pipe_lsu_mem_global_op_ld.sum",
    "st_sec": "l1tex__t_sectors_pipe_lsu_mem_global_op_st.sum",
    "st_req": "l1tex__t_requests_pipe_lsu_mem_global_op_st.sum",
}


def read_raw(path):
    """ncu --page raw --csv: header row, units row, one row per kernel. Numbers may carry ',' separators."""
    with open(path) as f:
        lines = f.read().splitlines()
    start = next(i for i, l in enumerate(lines) if l.startswith('"ID"'))
    df = pd.read_csv(io.StringIO("\n".join(lines[start:])), skiprows=[1], dtype=str)
    out = pd.DataFrame({"kernel": df["Kernel Name"], "block": df.get("Block Size"), "grid": df.get("Grid Size")})
    for k, col in M.items():
        out[k] = pd.to_numeric(df[col].str.replace(",", ""), errors="coerce") if col in df else np.nan
    out["peak_bps"] = out.dram_peak_bpc * out.dram_hz          # 80 B/cycle x ~7.99 GHz = ~639 GB/s
    out["dram_pct"] = 100 * out.dram_bps / out.peak_bps
    return out


def short(name, n=48):
    name = name.split("(")[0].replace("void ", "")
    return name if len(name) <= n else name[: n - 1] + "…"


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--config", default="gpt2_124m")
    p.add_argument("--setting", default="autocast")
    a = p.parse_args()

    kb = pd.read_csv(os.path.join(RES, "kernels.csv"))
    kb = kb[(kb.config == a.config) & (kb["dtypes"] == a.setting)].sort_values("timestamp")
    kb = kb.groupby(["op", "direction", "variant"]).tail(1).set_index(["op", "direction", "variant"])

    cases, kernels, missing = [], [], []
    for op, d in OPS:
        for v in VARIANTS:
            path = os.path.join(RES, "ncu", f"{a.config}_{a.setting}_{op}_{v}_{d}.csv")
            if not os.path.exists(path):
                if (op, d, v) in kb.index:
                    missing.append(f"{op}/{v}/{d}")
                continue
            k = read_raw(path)
            k.insert(0, "case", f"{op} {d} {v}")
            kernels.append(k)
            byt = (k.rd + k.wr).sum()
            mn = kb.loc[(op, d, v), "min_bytes"] if (op, d, v) in kb.index else np.nan
            gbps = byt / k.dur_ns.sum()  # bytes/ns = GB/s
            cases.append(dict(op=op, dir=d, variant=v, kernels=len(k), dur_us=k.dur_ns.sum() / 1e3,
                              dram_mb=byt / 1e6, min_mb=mn / 1e6, ratio=byt / mn, dram_gbps=gbps,
                              dram_pct=100 * gbps / (k.peak_bps.mean() / 1e9),
                              min_gbps=mn / k.dur_ns.sum(), sm_mhz=k.sm_hz.mean() / 1e6,
                              peak_gbps=k.peak_bps.mean() / 1e9))
    if not cases:
        raise SystemExit("no results/ncu/*.csv found: run scripts/profile_ncu_kernels.sh first")
    cs = pd.DataFrame(cases)
    ks = pd.concat(kernels, ignore_index=True)
    stray = sorted(set(glob.glob(os.path.join(RES, "ncu", "*.log"))))

    L = [f"# Nsight Compute: kernel-level before/after ({a.config}, {a.setting} dtypes)", "",
         "Generated by `bench/summarize_ncu.py` from `results/ncu/*.csv` "
         "(`scripts/profile_ncu_kernels.sh`: `ncu --set full`, one run per case, all kernels of the case).", "",
         "- **DRAM bytes / min**: ncu `dram__bytes_read + dram__bytes_write`, summed over the case's kernels, "
         "divided by the analytic minimum bytes used for effective bandwidth in `results/kernels.csv`. "
         "ncu flushes caches before each kernel, so this is a cold-cache count.",
         "- **DRAM GB/s**: DRAM bytes / summed `gpu__time_duration` of the case's kernels; **% peak** against "
         "ncu's own peak, `dram__bytes.sum.peak_sustained` x `dram__cycles_elapsed.avg.per_second` "
         f"(= {cs.peak_gbps.mean():.1f} GB/s here). **useful GB/s** = analytic minimum bytes / the same time.",
         f"- ncu locks the SM clock to base ({cs.sm_mhz.min():.0f}–{cs.sm_mhz.max():.0f} MHz here); the DRAM "
         "clock is not reduced. ncu times are therefore compared only with other ncu times, never with the "
         "CUDA-event times in `results/kernels.csv` (unlocked clocks).", ""]
    if missing:
        L += [f"Cases with no ncu data: {', '.join(missing)}.", ""]
    if stray:
        L += [f"Failed ncu runs (logs kept): {', '.join(os.path.basename(s) for s in stray)}.", ""]
    L += ["## Per case", "",
          "| op | dir | variant | kernels | DRAM MB | min MB | DRAM bytes / min | ncu time µs | DRAM GB/s | "
          "DRAM % peak | useful GB/s |", "|---|---|---|---|---|---|---|---|---|---|---|"]
    for r in cs.itertuples():
        L.append(f"| {r.op} | {r.dir} | {r.variant} | {r.kernels} | {r.dram_mb:.1f} | {r.min_mb:.1f} | "
                 f"{r.ratio:.2f} | {r.dur_us:.1f} | {r.dram_gbps:.1f} | {r.dram_pct:.1f} | {r.min_gbps:.1f} |")
    L += ["", "## Per kernel", "",
          "| case | kernel | grid | block | regs | occupancy achieved / theoretical % | DRAM % peak | "
          "DRAM read MB | DRAM write MB | sectors / ld req | sectors / st req | ncu time µs |",
          "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for r in ks.itertuples():
        L.append(f"| {r.case} | `{short(r.kernel)}` | {r.grid} | {r.block} | {r.regs:.0f} | "
                 f"{r.occ:.1f} / {r.occ_theory:.1f} | {r.dram_pct:.1f} | {r.rd / 1e6:.1f} | {r.wr / 1e6:.1f} | "
                 f"{r.ld_sec / r.ld_req:.2f} | {r.st_sec / r.st_req:.2f} | {r.dur_ns / 1e3:.1f} |")
    out = os.path.join(RES, "ncu_summary.md")
    with open(out, "w") as f:
        f.write("\n".join(L) + "\n")
    print("wrote", out)
    plot(cs, a)


def plot(cs, a):
    from plot_results import GRAY, SERIES, style
    colors = {"eager": SERIES["eager"], "compile": SERIES["compile"], "fused_naive": GRAY, "fused": SERIES["fused"]}
    order = list(colors)
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.4))
    rows = [f"{'residual+LN' if op == 'residual_ln' else 'bias+GELU'} {d}" for op, d in OPS]
    h = 0.8 / len(order)
    for ax, col, xlabel, ref in ((axes[0], "ratio", "DRAM bytes moved ÷ analytic minimum (ncu)", 1.0),
                                 (axes[1], "dram_pct", "DRAM throughput, % of peak (ncu)", None)):
        for j, v in enumerate(order):
            ys, xs = [], []
            for i, (op, d) in enumerate(OPS):
                r = cs[(cs.op == op) & (cs.dir == d) & (cs.variant == v)]
                if len(r):
                    ys.append(i + (j - (len(order) - 1) / 2) * h)
                    xs.append(float(r[col].iloc[0]))
            ax.barh(ys, xs, height=h, color=colors[v], edgecolor="white", linewidth=1.5,
                    label=v.replace("fused_naive", "fused (naive)"))
            for y, x in zip(ys, xs):
                ax.text(x, y, f" {x:.2f}" if col == "ratio" else f" {x:.0f}", va="center", fontsize=7, color="#191919")
        if ref:
            ax.axvline(ref, color=GRAY, lw=1, ls="--")
        ax.set_yticks(range(len(OPS)))
        ax.set_yticklabels(rows)
        ax.invert_yaxis()
        ax.set_xlabel(xlabel)
        style(ax)
    axes[1].set_xlim(0, 100)
    axes[1].set_yticklabels([])
    h_, l_ = axes[0].get_legend_handles_labels()
    fig.legend(h_, l_, loc="center left", bbox_to_anchor=(0.995, 0.5), frameon=False, fontsize=8)
    fig.suptitle(f"Nsight Compute, {a.config} shapes, {a.setting} dtypes", fontsize=10, color="#191919")
    fig.tight_layout()
    out = os.path.join(RES, "ncu_before_after.png")
    fig.savefig(out, dpi=150, bbox_inches="tight")
    print("wrote", out)


if __name__ == "__main__":
    import sys
    sys.path.insert(0, os.path.join(REPO, "bench"))
    main()

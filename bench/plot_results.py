"""README figures from results/*.csv.

  results/kernel_times.png   per-kernel median time, gpt2_124m shapes, bf16-autocast dtypes
  results/roofline.png       roofline (A4500 bandwidth + fp32 peak) with the measured kernels
  results/e2e_step_time.png  end-to-end step time per mode (median of run medians, min..max bars)

Colors: first four slots of the dataviz reference categorical palette, in fixed order
(validated set in that palette; the validator script needs node, which this host lacks).
"""
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RES = os.path.join(REPO, "results")
SERIES = {"eager": "#257de0", "compile": "#f47230", "fused": "#00b894", "fused+compile": "#f2a600"}
GRAY = "#9c9c9c"
INK, INK2 = "#191919", "#666666"
PEAK_GBPS = 640.0
PEAK_FP32_TFLOPS = 23.7  # RTX A4500 spec sheet, non-tensor-core fp32
# Approximate fp32 FLOPs per element (analytic; erf counted as ~15 FLOPs). Only used to place the
# kernels on the roofline's x axis; every one of them is far left of the ridge point either way.
FLOPS_PER_ELEM = {("residual_ln", "fwd"): 8, ("residual_ln", "bwd"): 14,
                  ("bias_gelu", "fwd"): 20, ("bias_gelu", "bwd"): 30}


def style(ax):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(GRAY)
    ax.tick_params(colors=INK2, labelsize=8)
    ax.yaxis.label.set_color(INK2)
    ax.xaxis.label.set_color(INK2)
    ax.title.set_color(INK)


def latest(df, keys):
    """Latest row per key (a later re-run supersedes an earlier one in the plots; all stay in the CSV)."""
    return df.sort_values("timestamp").groupby(keys, as_index=False).tail(1)


def kernel_times():
    df = pd.read_csv(os.path.join(RES, "kernels.csv"))
    df = latest(df[(df.config == "gpt2_124m") & (df["dtypes"] == "autocast")], ["op", "direction", "variant"])
    variants = [("eager", SERIES["eager"]), ("compile", SERIES["compile"]), ("fused", SERIES["fused"]),
                ("fused_naive", GRAY)]
    panels = [("residual_ln", "fwd"), ("residual_ln", "bwd"), ("bias_gelu", "fwd"), ("bias_gelu", "bwd")]
    fig, axes = plt.subplots(1, 4, figsize=(12, 3.6), sharey=False)
    for ax, (op, d) in zip(axes, panels):
        sub = df[(df.op == op) & (df.direction == d)].set_index("variant")
        names = [v for v, _ in variants if v in sub.index]
        vals = [sub.loc[v, "median_us"] for v in names]
        bars = ax.bar(range(len(names)), vals, color=[dict(variants)[v] for v in names], width=0.7,
                      edgecolor="white", linewidth=2)
        for b, v, n in zip(bars, vals, names):
            ax.text(b.get_x() + b.get_width() / 2, v, f"{v:.0f}", ha="center", va="bottom", fontsize=8, color=INK)
        if op == "bias_gelu" and "eager_gelu_only" in sub.index:
            g = sub.loc["eager_gelu_only", "median_us"]
            ax.axhline(g, color=INK2, lw=1, ls="--")
            ax.text(len(names) - 0.5, g, "GELU alone", ha="right", va="bottom", fontsize=7, color=INK2)
        ax.set_xticks(range(len(names)), [n.replace("fused_naive", "naive") for n in names], fontsize=8)
        ax.set_title(f"{op.replace('_', '+').replace('ln', 'LN').replace('gelu', 'GELU')} {d}", fontsize=10)
        ax.set_ylabel("median time (µs)" if ax is axes[0] else "")
        style(ax)
    fig.suptitle("Kernel time, gpt2_124m shapes (12288 rows; C=768 / 3072), bf16 autocast dtypes, lower is better",
                 fontsize=10, color=INK)
    fig.tight_layout()
    fig.savefig(os.path.join(RES, "kernel_times.png"), dpi=130)
    plt.close(fig)


def roofline():
    df = pd.read_csv(os.path.join(RES, "kernels.csv"))
    df = latest(df[(df.config == "gpt2_124m") & (df["dtypes"] == "autocast")
                   & df.variant.isin(["eager", "compile", "fused", "fused_naive"])],
                ["op", "direction", "variant"])
    fig, ax = plt.subplots(figsize=(7.5, 4.8))
    ai = np.logspace(-1, 3, 200)
    roof = np.minimum(PEAK_GBPS * ai, PEAK_FP32_TFLOPS * 1e3)  # GFLOP/s
    ax.loglog(ai, roof, color=INK2, lw=1.5)
    ridge = PEAK_FP32_TFLOPS * 1e3 / PEAK_GBPS
    ax.text(0.12, PEAK_GBPS * 0.12 * 1.3, "640 GB/s", rotation=33, fontsize=8, color=INK2)
    ax.text(ridge * 1.3, PEAK_FP32_TFLOPS * 1e3 * 1.08, f"{PEAK_FP32_TFLOPS} TFLOP/s fp32", fontsize=8, color=INK2)
    markers = {"residual_ln": "o", "bias_gelu": "s"}
    colors = {"eager": SERIES["eager"], "compile": SERIES["compile"], "fused": SERIES["fused"], "fused_naive": GRAY}
    for r in df.itertuples():
        f = FLOPS_PER_ELEM[(r.op, r.direction)] * r.rows * r.width
        x, y = f / r.min_bytes, f / (r.median_us * 1e3)
        fwd = r.direction == "fwd"
        ax.loglog(x, y, markers[r.op], ms=9, mfc=colors[r.variant] if fwd else "white",
                  mec=colors[r.variant] if not fwd else "white", mew=2 if not fwd else 1.5)
    from matplotlib.lines import Line2D
    handles = [Line2D([], [], ls="", marker="o", color=c, ms=8, label=v.replace("fused_naive", "naive"))
               for v, c in colors.items()]
    handles += [Line2D([], [], ls="", marker="o", color=INK2, ms=8, label="residual+LN"),
                Line2D([], [], ls="", marker="s", color=INK2, ms=8, label="bias+GELU"),
                Line2D([], [], ls="", marker="o", mfc="white", mec=INK2, mew=2, ms=8, label="backward (hollow)")]
    ax.legend(handles=handles, fontsize=7, frameon=False, loc="upper left")
    ax.set(xlabel="arithmetic intensity (approx. FLOP / min. byte)", ylabel="achieved GFLOP/s",
           xlim=(0.1, 1000), ylim=(10, 4e4))
    ax.set_title("Roofline: all four ops are memory-bound (gpt2_124m shapes, bf16 autocast)", fontsize=10)
    style(ax)
    fig.tight_layout()
    fig.savefig(os.path.join(RES, "roofline.png"), dpi=130)
    plt.close(fig)


def e2e(note_prefix="M5b"):
    path = os.path.join(RES, "e2e.csv")
    df = pd.read_csv(path)
    df = df[df["note"].fillna("").str.startswith(note_prefix + " ")].copy()
    if df.empty:
        return
    df["label"] = np.where(df["fused_which"].fillna("").isin(["ln", "gelu"]) & (df["mode"] == "fused"),
                           "fused[" + df["fused_which"].fillna("") + "]", df["mode"])
    order = ["eager", "compile", "fused", "fused+compile", "fused[ln]", "fused[gelu]"]
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.8))
    for ax, cfg in zip(axes, ["shakespeare_char", "gpt2_124m"]):
        g = df[df.config == cfg].groupby("label")["step_ms_median"]
        labels = [l for l in order if l in g.groups]
        med = [g.get_group(l).median() for l in labels]
        lo = [m - g.get_group(l).min() for l, m in zip(labels, med)]
        hi = [g.get_group(l).max() - m for l, m in zip(labels, med)]
        cols = [SERIES.get(l, GRAY) for l in labels]
        bars = ax.bar(range(len(labels)), med, color=cols, width=0.7, edgecolor="white", linewidth=2,
                      yerr=[lo, hi], error_kw=dict(ecolor=INK2, lw=1, capsize=3))
        base = med[labels.index("eager")]
        for b, m, c in zip(bars, med, cols):
            ax.text(b.get_x() + b.get_width() / 2, m * 0.5, f"{m:.1f}\n{base / m:.2f}×", ha="center",
                    va="center", fontsize=7, color="#0b0b0b" if c == SERIES["fused+compile"] else "white")
        ax.set_xticks(range(len(labels)), labels, fontsize=8, rotation=15)
        ax.set_ylabel("step time, ms (median of runs)")
        ax.set_title(cfg, fontsize=10)
        style(ax)
    fig.suptitle("End-to-end training step (bf16 autocast, GPU 0, clocks not locked); bars = min..max of run medians; "
                 "× = speedup vs eager", fontsize=9, color=INK)
    fig.tight_layout()
    fig.savefig(os.path.join(RES, "e2e_step_time.png"), dpi=130)
    plt.close(fig)


def ddp(note_prefix="M7c ddp", cfg="gpt2_124m"):
    """Global training throughput, 1 GPU vs 2-GPU DDP per gradient-sync strategy (results/ddp_throughput.png)."""
    df = pd.read_csv(os.path.join(RES, "e2e.csv"))
    df = df[(df["config"] == cfg) & df["note"].fillna("").str.startswith(note_prefix + ";")].copy()
    if df.empty:
        return
    df["variant"] = df["note"].str.split(";").str[1].str.strip()
    med = df.groupby("variant")["tokens_per_s"].median() / 1e3
    lo = df.groupby("variant")["tokens_per_s"].min() / 1e3
    hi = df.groupby("variant")["tokens_per_s"].max() / 1e3
    modes = ["eager", "fused", "compile", "fused+compile"]
    kinds = [("1 GPU", "1gpu:{m}", GRAY), ("2 GPU DDP, overlapped all-reduce (stock)", "ddp:{m}:overlap", "#257de0"),
             ("2 GPU DDP, all-reduce after backward", "ddp:{m}:after", "#f47230"),
             ("2 GPU DDP, bf16-compressed all-reduce", "ddp:{m}:bf16", "#00b894")]
    fig, ax = plt.subplots(figsize=(12.5, 4.6))
    h = 0.19
    for k, (label, pat, col) in enumerate(kinds):
        ys, xs, el, eh = [], [], [], []
        for i, m in enumerate(modes):
            v = pat.format(m=m)
            if v in med.index:
                ys.append(i + (k - 1.5) * (h + 0.02)); xs.append(med[v]); el.append(med[v] - lo[v]); eh.append(hi[v] - med[v])
        ax.barh(ys, xs, height=h, color=col, label=label, xerr=[el, eh], error_kw=dict(ecolor=INK2, lw=1, capsize=2))
        for y, x in zip(ys, xs):
            ax.text(x + 1, y, f"{x:.1f}k", va="center", fontsize=7, color=INK)
    one = {m: med[f"1gpu:{m}"] for m in modes if f"1gpu:{m}" in med.index}
    ax.set_yticks(range(len(modes)), modes, fontsize=9)
    ax.invert_yaxis()
    ax.set_xlabel("global training throughput, thousand tokens/s (median of 3 runs; bars = min..max)")
    ax.set_xlim(0, max(med) * 1.12)
    style(ax)
    ax.legend(fontsize=8, frameon=False, loc="upper left", bbox_to_anchor=(1.01, 1.0))
    ax.set_title(f"{cfg}: 1 GPU vs 2× RTX A4500 data parallel (weak scaling, B=12×1024 per GPU; NCCL over host SHM, "
                 f"7.3 GB/s)\nbest: DDP bf16 + fused+compile = {med.get('ddp:fused+compile:bf16', float('nan')):.1f}k tok/s, "
                 f"{med.get('ddp:fused+compile:bf16', float('nan')) / one['eager']:.2f}× the 1-GPU eager throughput "
                 "(bf16 sync changes gradient numerics: 2.5e-3 rel.)", fontsize=9, color=INK)
    fig.tight_layout()
    fig.savefig(os.path.join(RES, "ddp_throughput.png"), dpi=130)
    plt.close(fig)


if __name__ == "__main__":
    kernel_times()
    roofline()
    e2e()
    ddp()
    print("wrote results/kernel_times.png, roofline.png, e2e_step_time.png, ddp_throughput.png")

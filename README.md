# Fused CUDA kernels for nanoGPT training: profile → fuse → measure

Profile-guided optimization of [nanoGPT](https://github.com/karpathy/nanoGPT) training on one
NVIDIA RTX A4500 (Ampere sm_86, 640 GB/s). Nsight Systems located the memory-bound work. Two
fused CUDA ops replace it, exposed as PyTorch autograd ops and `torch.library` custom ops:

1. **Fused residual-add + LayerNorm** (`x = x + h; y = LN(x)` → one kernel, forward and backward)
2. **Fused bias + exact-erf GELU** (forward; backward fuses dGELU with the bias-gradient reduction)

Every number below was measured by a script in this repo and is logged in [`results/`](results/).

## Results at a glance

End-to-end training step, bf16 autocast, GPU 0, 3 interleaved repeats × (20 warmup + 200 measured
steps). The table gives the median of the per-run medians; the range is min..max of run medians
([`results/e2e_summary_m5.md`](results/e2e_summary_m5.md)).

| config | eager | fused | torch.compile | **fused + compile** |
|---|---|---|---|---|
| **gpt2_124m** (B=12, T=1024) | 234.06 ms | 216.17 ms (**1.083×**) | 202.91 ms (1.154×) | **194.72 ms (1.202× vs eager, 1.042× vs compile)** |
| run-to-run range | 232.19–234.18 | 215.89–216.18 | 202.86–202.96 | 194.61–194.72 |
| **shakespeare_char** (B=64, T=256) | 35.56 ms | 37.63 ms (0.945×) | 30.52 ms (1.165×) | **28.94 ms (1.229× vs eager, 1.055× vs compile)** |
| run-to-run range | 35.34–40.14 | 36.74–39.77 | 30.51–30.54 | 28.92–33.12 |

![end-to-end step time](results/e2e_step_time.png)

- **gpt2_124m is GPU-bound (99.6% busy), and the fused ops speed it up by 8.3% in eager mode.**
  `torch.compile` alone is faster (15.4%): it also fuses dtype casts, the cross-entropy and
  other elementwise work outside this project's scope. **The fused ops still add 4.2% on top of
  `torch.compile`**, because they beat Inductor's own residual+LN backward and GELU-backward
  kernels (see below).
- **shakespeare_char eager-mode fused is *slower* than eager (0.945×).** This small config is
  host-bound on this machine. The fused kernels cut GPU time per step from 34.20 to 28.46 ms
  (nsys), but the GPU is then idle 25% of the step waiting for the CPU. Enqueueing one step takes
  ~31–33 ms of CPU for eager and fused alike at host load ≈ 27, plus data loading
  ([`results/cpu_overhead.md`](results/cpu_overhead.md)). That is above fused's GPU time but below
  eager's. Eager's p10 step time is its GPU floor (35.42 ms); fused's p10 is
  30.22 ms, the speed it reaches when the host keeps up. With `torch.compile`, which removes most
  of the CPU overhead, the fused ops give 1.055× over compile.
- **Two GPUs (DDP, §4):** with fused + compile + bf16 gradient sync, 112.1k tokens/s, 2.11× the
  1-GPU eager throughput. The link is host shared memory at 7.3 GB/s. DDP hides about two-thirds of
  the 68 ms/step all-reduce behind backward; the rest is mainly the tied embedding gradient, which
  can only be sent after backward ends.
- **Ablation:** almost all of the eager-mode gain is residual+LN (fused[ln] 217.38 ms vs
  fused[gelu] 232.61 ms on gpt2_124m). That matches the profile-based expectation for bias+GELU, below.

### Kernels (gpt2_124m shapes: 12288 rows, C = 768 / 3072; bf16-autocast dtypes)

GPU time per call (median of 200), effective bandwidth = analytic minimum bytes / time
([`results/kernels.csv`](results/kernels.csv)):

| op | eager | torch.compile | **fused** | fused % of 640 GB/s | vs eager | vs compile |
|---|---|---|---|---|---|---|
| residual+LN forward | 406.53 µs | 192.51 µs | **193.54 µs** | 91.5% | 2.10× | 0.995× |
| residual+LN backward | 781.31 µs | 350.21 µs | **273.41 µs** | 86.4% | 2.86× | 1.28× |
| bias+GELU forward | 527.36 µs (GELU alone: 256.00) | 254.98 µs | **258.05 µs** | 91.4% | 2.04× (0.99× of GELU alone) | 0.99× |
| bias+GELU backward | 516.10 µs | 505.86 µs | **397.31 µs** | 89.1% | 1.30× | 1.27× |

Nsight Compute confirms the byte counts behind these bandwidths: the fused kernels' DRAM traffic is
0.99–1.03× the analytic minimum, so effective bandwidth here is real DRAM bandwidth (§2, *Nsight Compute*).

![kernel times](results/kernel_times.png)
![roofline](results/roofline.png)

## 1. Profiling (M1): where the time is

Nsight Systems, 20 steps ([`results/m1_summary.md`](results/m1_summary.md), interpretation in
[`results/m1_findings.md`](results/m1_findings.md)). GEMMs are 53% of gpt2_124m GPU time; the rest is
mostly memory-bound. Three profile findings shaped the kernels:

1. **Under bf16 autocast, the residual stream and LayerNorm are fp32.** `F.layer_norm` runs in fp32,
   the residual adds are fp32, and each LN output is then cast to bf16 by a separate copy kernel
   before the next matmul. So the fused LN kernel takes **fp32 `x`, bf16 `h`** and writes **fp32
   `x_out`** and **bf16 `y`**. That folds the cast into the kernel, and the backward writes `dh`
   directly in bf16, removing another cast.
2. **Eager GELU already runs at ~93% of peak DRAM bandwidth**, and eager nanoGPT applies the `c_fc` bias
   inside the cuBLAS GEMM epilogue. A fused bias+GELU *forward* therefore cannot beat eager GELU. The
   only removable traffic is the separate bias-gradient reduction in backward, which re-reads `dz`:
   ~1.6 ms/step (0.7%) on gpt2_124m. That is why bias+GELU contributes little end to end.
3. **LayerNorm had headroom** (eager: 79% of peak forward, 65% backward-dx, as analytic bytes / nsys time)
   and the separate residual adds cost a full extra pass over the fp32 residual stream in forward and
   backward. Nsight Compute later refined the backward figure: eager's `layer_norm_grad_input` kernel runs at
   92.9% of peak DRAM throughput but reads 123.1 MB where its inputs (`dy`, `x`) total 75.5 MB. Its headroom
   was excess traffic, not idle bandwidth ([`results/ncu_summary.md`](results/ncu_summary.md)).

GPU time per step by category, eager → fused, and compile → fused+compile
([`results/m5_breakdown.md`](results/m5_breakdown.md)):

| gpt2_124m, ms/step | eager | fused | compile | fused+compile |
|---|---|---|---|---|
| LayerNorm + residual adds | 23.01 | **12.93** | 15.97 | **11.84** |
| dtype casts + copies | 25.57 | **18.41** | 8.99 | **6.78** |
| GELU + bias-grad reductions | 11.72 | **10.35** | 11.07 | **8.73** |
| GEMM | 121.57 | 123.28 | 124.50 | 126.70 |
| cross-entropy | 15.65 | 15.65 | 8.69 | 8.74 |
| **summed kernel time** | **228.70** | **212.14** | **198.27** | **192.28** |

(The GEMM row rises by 1.7 ms with the fused ops. The `c_fc` matmul now runs without the bias epilogue,
and cuBLAS picks different kernels. That cost is not investigated further here.)

## 2. Kernel design

**Residual + LayerNorm** ([`csrc/residual_layernorm.cu`](csrc/residual_layernorm.cu))
- Forward: one warp per row. The row (C ≤ 1024) is cached in registers with 4-wide vector loads (16 B
  for fp32, 8 B for bf16), so `x + h` is read once and written once. Statistics are **two-pass** (mean,
  then sum of squared deviations) over the register-cached row: numerically robust, at no extra memory
  traffic. LN is applied to `x_out` *after* rounding to x's dtype, exactly as eager `x = x + h; ln(x)`.
  `mean`/`rstd` (fp32) are saved for backward, along with `x_out`, which is an output anyway.
- Backward: persistent grid (8 blocks/SM), one warp per row. It computes
  `d = grad_x_out + rstd·(g − mean(g) − x̂·mean(g·x̂))` with `g = dy·w` in a single pass, writes `dx`
  (fp32) and `dh` (bf16) from the same registers, and accumulates dγ/dβ per lane in registers → one
  partial row per block (shared-memory reduce across warps) → a small column-reduce kernel.
  Deterministic: no atomics.
- A generic scalar path handles any C (C % 4 ≠ 0, misaligned views, C > 1024). A deliberately
  **naive** version (block per row, scalar, recomputes `x + h` from global memory in every pass) is kept
  for comparison.
- dtypes: fp32/bf16 for each of x, h, y and the params independently (fp32 accumulation); fp64 for
  gradcheck. `bias=False` supported.

**Bias + GELU** ([`csrc/bias_gelu.cu`](csrc/bias_gelu.cu))
- Forward: grid-stride elementwise, 16-byte vector loads, exact erf GELU in fp32.
- Backward: 2-D tiled. Each thread owns 8 adjacent bf16 columns and walks a strided subset of rows,
  writes `dh` and accumulates `db` in registers from the *unrounded* fp32 `dz` → fp32 partial rows →
  column reduce. Nothing extra is saved: `z = h + b` is recomputed.

**Integration** ([`nanogpt/model.py`](nanogpt/model.py), behind `GPTConfig.use_fused_ops`; the eager path
is unchanged): `c_fc` runs as `F.linear(x, W)` followed by `fused_bias_gelu`. Every residual add that is
followed by a LayerNorm becomes one `fused_residual_ln` call: `ln_2` in each block, the *next* block's
`ln_1`, and the final `ln_f`.

**Two call paths** ([`fused_ops/ops.py`](fused_ops/ops.py)): under `torch.compile`, the kernels are
`torch.library.custom_op`s with fake implementations and registered autograd, so the compiler sees
opaque nodes and fuses around them (no graph breaks; tests compile with `fullgraph=True`). In eager mode,
a plain `autograd.Function` calls the extension directly. The custom-op path costs **103.1 µs of CPU per
call** vs 59.0 µs for the Function, the same as eager `x + h; layer_norm` at 59.8 µs (host load ≈ 27,
[`results/cpu_overhead.md`](results/cpu_overhead.md)). The custom-op overhead made host-bound runs slower:
the first M5 run, rows tagged `M5` in `results/e2e.csv`, was superseded by `M5b` after this fix.

### Naive vs optimized

At the gpt2 autocast shapes:

| | naive | optimized | |
|---|---|---|---|
| residual+LN forward | 199.68 µs (88.7%) | 193.54 µs (91.5%) | a block-per-row kernel already nearly saturates DRAM |
| residual+LN backward | 431.10 µs (54.8%) | 273.41 µs (86.4%) | register-resident row + fused dγ/dβ partials |
| bias+GELU forward | 431.10 µs (54.7%) | 258.05 µs (91.4%) | 16-byte vector loads vs scalar bf16 + per-element modulo |
| bias+GELU backward | 1474.56 µs (24.0%) | 397.31 µs (89.1%) | fused bias reduction vs. a one-thread-per-column row sum |

### Nsight Compute: before / after (M6)

`ncu --set full` on every variant at the same gpt2 autocast shapes, one run per case
([`scripts/profile_ncu_kernels.sh`](scripts/profile_ncu_kernels.sh) →
[`results/ncu_summary.md`](results/ncu_summary.md); per-kernel details pages, the text form of the ncu
GUI's "screenshots", in [`results/ncu/`](results/ncu/)). Each cell gives **DRAM bytes ÷ analytic minimum ·
DRAM throughput as % of peak** (ncu's peak is 638.4 GB/s), summed over all of the case's kernels:

| | eager | torch.compile | fused (naive) | **fused** |
|---|---|---|---|---|
| residual+LN forward | 1.98× · 84.3% | 0.99× · 91.8% | 0.99× · 54.8% | **0.99× · 91.8%** |
| residual+LN backward | 3.05× · 89.0% | 1.06× · 44.6% | 1.38× · 56.6% | **1.03× · 83.6%** |
| bias+GELU forward | 1.99× · 78.2% (GELU alone: 0.99× · 92.5%) | 0.99× · 91.2% | 1.00× · 38.7% | **0.99× · 89.4%** |
| bias+GELU backward | 1.34× · 90.3% | 1.33× · 93.2% | 1.34× · 22.6% | **1.01× · 87.1%** |

![ncu before/after](results/ncu_before_after.png)

ncu runs with the SM clock locked to base (1009–1047 MHz; the DRAM clock is not reduced), so these
throughputs are not those of the CUDA-event tables above, and ncu times are compared only with each other.

- **Eager is slow because it moves more bytes, not because its kernels are inefficient.** Its kernels run
  at 78–90% of peak DRAM throughput but move 1.3–3.1× the minimum: separate residual add, LN and bf16-cast
  kernels in forward; five kernels in LN backward. The fused kernels move at most 1.03× the minimum at
  84–92% of peak. Fusion's gain over eager is the byte reduction.
- **Against torch.compile, the forwards are the same kernel in effect.** Inductor's Triton kernel for
  residual+LN forward moves the same bytes at the same throughput (ncu time 191.3 vs 191.4 µs), which is
  why fused only ties compile there. In **LN backward**, Inductor moves nearly minimal bytes (1.06×) but is
  latency-bound: its per-row kernel runs at 24% occupancy with issue slots 10% busy and reaches 49% of
  peak. dγ/dβ then go to two reduce kernels of 6 blocks each (34.0 and 34.8 µs at 11% of peak). The fused
  backward reaches 85% of peak in its main kernel and finishes dγ/dβ in an 11.6 µs column reduce: ncu
  time 292.0 vs 562.0 µs. In **GELU backward**, Inductor writes `dz` and re-reads it for the bias sum
  (1.33× bytes); the fused kernel reduces from registers (1.01×).
- **Occupancy was not the target.** The fused LN backward uses 189 registers per thread, for 16.5%
  achieved occupancy, and still reaches 85.3% of peak DRAM throughput: each warp holds a whole row in
  registers, so enough bytes are in flight.
- **Why the naive kernels lose:**
  - *residual+LN forward:* minimal DRAM bytes, but the block-per-row kernel executes 7.7× the
    instructions of the fused one (40.8 M vs 5.3 M). Its re-reads of `x + h` hit in cache, so they don't
    show in DRAM bytes, but the SM is 88% busy while DRAM throughput is 55%.
  - *bias+GELU forward:* 2.5× the instructions (101.4 M vs 40.8 M; scalar 2-byte loads, a modulo per
    element). Issue slots are 72% busy: instruction-bound.
  - *bias+GELU backward:* the row sum for the bias gradient runs one thread per column, 12 blocks on 56
    SMs. That kernel takes 1412.7 of the 2105.2 µs at 8.5% of peak.
  - *residual+LN backward:* re-reads give 1.38× the minimum bytes, and dγ/dβ use a separate 24-block kernel
    (42% of peak).

## 3. Correctness

- **605 pytest cases** ([`tests/`](tests/)):
  - fp32 vs PyTorch at `atol=rtol=1e-5`;
  - bf16 vs fp32 references;
  - `torch.autograd.gradcheck` in fp64 for every backward and every implementation;
  - shapes: single row, non-power-of-2 rows, C % 4 ≠ 0, C = 1, 4096-wide LN rows, 16384-wide GELU
    rows, 4096×768 for the persistent grid, misaligned views;
  - `bias=False`;
  - the compiled path vs the eager path (`fullgraph=True`);
  - exact erf GELU, not tanh;
  - `torch.library.opcheck` on the custom ops.
- **Tolerance changes, each justified in its test.**
  - For backward through bf16 activations, CLAUDE.md's `atol=rtol=1e-2` against an fp32 reference
    is replaced with "no less accurate than eager PyTorch with the same dtypes". Eager itself misses
    1e-2 there: grad_y is rounded to bf16 and multiplied by rstd, giving up to ~2e-2 error at |grad| ≈ 5.
  - Where the dtypes match eager's roundings (fp32 and autocast), the fused gradients match eager
    PyTorch at the tolerance of their own dtype.
  - dγ/dβ/db over 4096 rows use a summation-order allowance that scales with M.
- **A bug the tests found:** FMA contraction made the two passes of the LN backward compute `dy·w`
  differently. For zero-variance rows, rstd = 1/√eps amplified that difference to 1e-5. Fixed with
  explicitly rounded products (`__fmul_rn`).
- **Convergence** (shakespeare_char, nanoGPT's config: 5000 steps, dropout 0.2, same seed): best val
  loss **1.4711 eager vs 1.4714 fused**; final train loss 0.7984 vs 0.7939
  ([`results/converge.md`](results/converge.md)).
  ![convergence](results/converge_shakespeare_char.png)
- **50-step loss-match gate: passes on gpt2_124m, fails as literally specified on shakespeare_char.**
  Results are in [`results/loss_match.md`](results/loss_match.md),
  [`results/loss_match_seeds.md`](results/loss_match_seeds.md) and
  [`results/grad_perturbation.md`](results/grad_perturbation.md).
  - The gate requires fused-vs-eager (both deterministic) to stay within eager's own run-to-run
    noise over 50 steps.
    - gpt2_124m: 2.18e-4 vs a noise envelope of 2.61e-4 → **pass**.
    - shakespeare_char: 8.44e-3 vs 4.27e-3 → **fail**, and in 4 of 5 further seeds as well.
  - Diagnosis: on identical weights and batch (one step, no training dynamics):
    - the fused path's gradient differs from eager by 1.29e-3 relative;
    - `torch.compile`'s differs by 1.45e-3;
    - eager's own non-determinism on this config is only 1.4e-8.
    - So the fused ops are as close to eager as `torch.compile` is. On this config eager happens to be
      almost deterministic, and early training amplifies any perturbation chaotically.
  - Across 5 seeds:
    - fused's 50-step deviation is no larger than compile's in 4 of 5 seeds;
    - the mean signed difference changes sign across seeds (no systematic bias);
    - the 5000-step curves overlay.
  - The perturbation comes from the LN path: its step-0 forward loss already differs by 4.7e-5, while
    the GELU path alone differs from eager by only 3e-5 relative in gradients. The likely mechanism
    (not separately measured) is that a few bf16-rounded `y` elements land one ulp away from eager's,
    because the fp32 values before rounding differ in their last bits.

## 4. Two GPUs: data parallel (M7)

Data-parallel training with PyTorch DDP on both A4500s, under weak scaling: each GPU keeps the
config's micro-batch, so a 2-GPU step trains on twice the tokens. Runs are tagged `M7c` in
[`results/e2e.csv`](results/e2e.csv) and summarized in [`results/ddp_summary.md`](results/ddp_summary.md).

**The interconnect is the constraint.**
- `nvidia-smi topo -m` reports `SYS`: the two GPUs hang off different CPU sockets, with no NVLink.
- NCCL routes the all-reduce through host shared memory at **7.34 GB/s** for 512 MiB messages.
  Forcing GPU-to-GPU P2P (`NCCL_P2P_LEVEL=SYS`) is slower, at 6.05 GB/s
  ([`results/allreduce.csv`](results/allreduce.csv)).
- gpt2_124m has 474.8 MiB of fp32 gradients, about **68 ms of all-reduce per step**, against
  194–232 ms of single-GPU compute.

**Gradients are correct.** The DDP gradient of 2 × B rows matches a single process on the same 2B rows
to 3.9e-7 relative for both the eager and fused models. bf16-compressed sync differs by 2.5e-3
([`results/ddp_grad_check.md`](results/ddp_grad_check.md)).

gpt2_124m, median step of 3 interleaved runs (every run within 0.8% of the median):

| mode | 1 GPU | 2 GPU, stock DDP (overlapped) | 2 GPU, all-reduce after backward | 2 GPU, bf16-compressed sync |
|---|---|---|---|---|
| eager | 231.60 ms | 265.19 ms (1.75× throughput) | – | – |
| fused | 215.33 ms | 251.13 ms (1.72×) | 289.99 ms (1.49×) | 240.11 ms (1.79×) |
| compile | 202.64 ms | 239.45 ms (1.69×) | – | – |
| **fused + compile** | 194.60 ms | 230.62 ms (1.69×) | 267.96 ms (1.45×) | **219.28 ms (1.78×)** |

In each DDP cell, the ×-figure is global throughput vs 1 GPU in the same mode (2 × t₁ / t₂).

![DDP throughput](results/ddp_throughput.png)

**Findings** (timelines: [`results/m7_overlap.md`](results/m7_overlap.md), nsys on both ranks; each
profile's GPU window is within 5% of the timed step):
- **Overlap hides about two-thirds of the all-reduce.**
  - With the all-reduce after backward, 70–75 ms of NCCL per step is fully exposed.
  - Stock DDP's bucketed all-reduce runs 66–73% of NCCL time concurrently with backward. That
    leaves 25–29 ms exposed and saves 38.9 ms per step (290.0 → 251.1 ms, fused).
- **The exposed remainder is mostly one bucket: the tied token-embedding gradient.**
  - `wte` (shared with `lm_head`) holds 38.6M parameters, 147.4 MiB. Its gradient is complete only
    after the embedding backward, the last op of backward, so nothing is left to overlap with.
  - In 20 of 20 profiled steps on both ranks, the step's last all-reduce is also its longest. It runs
    22.4 ms with no compute alongside; the predicted time is 21.7 ms (147.4 MiB at 7.14 GB/s).
  - With bf16 sync, the same kernel shrinks to 11.9–12.8 ms (predicted 10.8 ms).
- **Concurrent NCCL kernels slow compute down.** Backward + forward kernel time rises from 214–218 ms
  per step (no overlap) to 223–227 ms (overlapped), because the NCCL kernels share SMs and
  memory bandwidth. Overlap is therefore not free: of the 68 ms all-reduce, the step pays
  ~26 ms exposed plus ~9 ms of slower compute.
- **The fused kernels still pay off with 2 GPUs.**
  - Eager → fused saves 14.1 ms per step under DDP (1-GPU: 16.3 ms).
  - compile → fused+compile saves 8.8 ms (1-GPU: 8.0 ms).
  - The communication cost is the same with or without them, so their relative gain shrinks slightly.
- **Best configuration: fused + compile + bf16 sync, at 112.1k tokens/s.** That is 2.11× the 1-GPU
  eager throughput and 1.77× the best 1-GPU setup. bf16 sync is the only variant here that changes
  numerics: gradients are rounded to bf16 before averaging, with relative error 2.5e-3. Its effect on
  convergence was **not** measured.
- **shakespeare_char (10.8M parameters, 41 MiB of gradients, ~6 ms of all-reduce) is host-bound
  with 2 GPUs as well.**
  - Throughput rises 1.46–1.87× over 1 GPU in the same mode ([`results/ddp_summary.md`](results/ddp_summary.md)).
  - The fused ops do not help: DDP fused 43.54 ms vs DDP eager 42.56 ms.
  - DDP fused+compile (38.54 ms) is slower than DDP compile (33.90 ms), and the cause was not
    isolated.
  - Its nsys profiles never landed within 5% of the timed step in 3 attempts (GPU idle 8–9 ms
    per step), so no timeline-based explanation is offered.

**Measurement notes.**
- **Earlier runs are kept but superseded.**
  - The first protocol run (`M7 ddp` rows) coincided with another user's job using ~30 of the 40
    cores. 2-GPU shakespeare_char steps tripled, from ~39 to ~115 ms, and all-reduce bandwidth fell 20%.
  - Those rows and the partial `M7b` rows remain in the CSV. The `M7c` protocol waits before
    every run until the 1-minute load average is below 8 ([`scripts/run_ddp.sh`](scripts/run_ddp.sh)).
- **A bug invalidated the earlier "after" rows.** The `after` variant first entered DDP's
  `no_sync()` only around `backward()`. DDP decides during forward whether to all-reduce, so its
  overlapped all-reduce still ran, followed by a second, serial one. nsys exposed it (14 NCCL
  kernels per step instead of 1); the fix is in `bench/bench_e2e.py`, verified at 1 NCCL kernel per
  step with 0% overlap.

## 5. Methodology and caveats

- **Hardware and software:** RTX A4500 (56 SMs, 5 MB L2), driver 560.35.05, CUDA 12.6, PyTorch
  2.14.1+cu126, GPU 0 only. Every CSV row records the git commit, GPU, versions, temperature, clock,
  host load average, and whether clocks were locked.
- **Timing:**
  - End to end: CUDA events per step, ≥ 20 warmup and 200 measured steps, 3 interleaved repeats,
    pinned to GPU 0's NUMA-local cores.
  - Kernels: CUDA events per call, with the GPU kept ahead of the CPU by a pre-queued
    `torch.cuda._sleep`, as in training. A `max_gap_us` column verifies back-to-back execution
    (≈ 2 µs = event overhead).
- **Clocks were not locked** (no root on this machine). The host is shared and often CPU-loaded, which is
  why shakespeare_char shows wide run-to-run ranges; gpt2_124m is stable to ±0.5%.
- **Nsight Compute needs root here** (GPU performance counters are admin-only); the ncu runs were made
  with `sudo`. Effective bandwidths in the timing tables are analytic minimum bytes / CUDA-event time;
  ncu's `dram__bytes` agrees with the analytic count for the fused kernels (0.99–1.03×). ncu runs at base
  SM clock, so its durations and throughputs are kept in separate tables from CUDA-event timings.
  ncu's cache flush before each kernel makes its byte counts cold-cache; every tensor here is far larger
  than the 5 MB L2. "Screenshots" are the text details pages in `results/ncu/`; the GUI isn't available
  on this headless host.
- gpt2_124m runs on tiny-shakespeare tokenized with GPT-2 BPE (OpenWebText does not fit on this disk):
  step time doesn't depend on token content. Both configs use `bias=True` (GPT-2 architecture; nanoGPT's
  `train.py` default is `bias=False`), `dropout=0`, and one micro-batch per step.
- Eager PyTorch is not bit-reproducible by default (atomics in backward). `bench_e2e.py --deterministic`
  makes it so, at some speed cost, and is used only for loss comparisons.

## Reproduce

```bash
# environment: see CLAUDE.md (venv, CUDA 12.6, build flags)
CUDA_HOME=/usr/local/cuda-12.6 TORCH_CUDA_ARCH_LIST=8.6 pip install -e . --no-build-isolation
(cd nanogpt/data/shakespeare_char && python prepare.py); (cd nanogpt/data/shakespeare && python prepare.py)

pytest tests -q                                          # correctness
CUDA_VISIBLE_DEVICES=0 python bench/bench_kernels.py     # kernels -> results/kernels.csv
scripts/run_e2e.sh && python bench/summarize_e2e.py --note-prefix M5b --out results/e2e_summary_m5.md
scripts/profile_nsys.sh gpt2_124m fused && python bench/analyze_nsys.py   # profiles -> results/m1_*, m5_breakdown.md
scripts/loss_match.sh && python bench/compare_losses.py  # loss-match gate
CUDA_VISIBLE_DEVICES=0,1 torchrun --standalone --nproc_per_node=2 bench/bench_allreduce.py   # NCCL bandwidth
CUDA_VISIBLE_DEVICES=0,1 torchrun --standalone --nproc_per_node=2 bench/check_ddp_grads.py  # DDP correctness
TAG="M7c ddp" scripts/run_ddp.sh && python bench/summarize_ddp.py --note-prefix "M7c ddp"   # 1 vs 2 GPUs
scripts/profile_nsys_ddp.sh gpt2_124m fused overlap && python bench/analyze_ddp_nsys.py    # overlap timeline
sudo scripts/profile_ncu_kernels.sh && python bench/summarize_ncu.py   # ncu before/after (needs counters)
python bench/plot_results.py                             # figures
```

## Layout

    nanogpt/    vendored nanoGPT @ 3adf61e (model.py: fused path behind use_fused_ops)
    csrc/       residual_layernorm.cu, bias_gelu.cu, common.cuh, bindings.cpp
    fused_ops/  ops.py: autograd Functions + torch.library custom ops, PyTorch references
    tests/      pytest correctness (fp32/bf16/fp64 gradcheck, compile path)
    bench/      bench_e2e, bench_kernels, ncu_kernels, summarize_ncu, analyze_nsys, compare_losses, grad_perturbation, plots
    scripts/    profile_nsys.sh, profile_ncu.sh, profile_ncu_kernels.sh, run_e2e.sh, loss_match*.sh
    results/    CSVs, markdown summaries, figures (all numbers in this README come from here)

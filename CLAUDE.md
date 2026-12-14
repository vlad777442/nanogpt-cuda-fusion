# CLAUDE.md

## Project

Profile-guided GPU optimization of transformer training. We take nanoGPT, find the
memory-bound kernels with Nsight Systems / Nsight Compute, replace them with custom fused
CUDA kernels exposed as PyTorch autograd ops, and measure the kernel-level and end-to-end
training speedup against eager PyTorch and `torch.compile`.

Target kernels (in order):
1. **Fused bias + GELU** (MLP `c_fc` bias + exact erf GELU), forward + backward
2. **Fused residual-add + LayerNorm** (`x = x + h; y = LN(x)`, returns both), forward, then backward

The point of the project is **measured, explainable results**. Correctness first, then speed.

## Hardware

- 2x NVIDIA RTX A4500, 20 GB GDDR6, Ampere **sm_86**, ~640 GB/s peak DRAM bandwidth
- bf16 supported (tensor cores). fp32 accumulate in all custom kernels.
- Benchmark on **one GPU only**: `CUDA_VISIBLE_DEVICES=0`. GPU 1 is for parallel dev/tests or the optional DDP stage.

## Repo layout

    nanogpt/            # vendored nanoGPT (model.py, train.py, configs). Minimal edits only.
    csrc/               # CUDA/C++ sources
      bias_gelu.cu
      residual_layernorm.cu
      bindings.cpp
    fused_ops/          # Python package: autograd.Functions + nn.Module wrappers
      __init__.py
      ops.py
    tests/              # pytest correctness tests
    bench/
      bench_kernels.py  # per-kernel time + achieved bandwidth (GB/s, % of 640)
      bench_e2e.py      # end-to-end step time / tokens/s: eager vs fused vs compile
    scripts/
      profile_nsys.sh
      profile_ncu.sh
    results/            # CSVs + plots (committed)
    profiles/           # .nsys-rep / .ncu-rep (gitignored — large)

## Environment

- Python env: `.venv` → symlink to `/data/vesaulov1/venvs/nanogpt-fusion` (root fs is ~full; venv lives on /data).
  System Python 3.10 + torch 2.14.1+cu126; nvcc 12.6 at `/usr/local/cuda-12.6` (note `/usr/local/cuda` → 12.2,
  and `~/local/bin/python3` has no ssl module — don't use it). For pip installs: `TMPDIR=/data/vesaulov1/tmp pip install --no-cache-dir ...`.
- No root for Claude: clocks cannot be locked (`clock_locked=no` in every row). ncu needs counters → the user runs
  `sudo scripts/profile_ncu_kernels.sh` (ncu at /usr/local/cuda-12.6/bin/ncu, not on PATH).
- The host is shared and often CPU-loaded (other users, `kcompactd`). The small shakespeare_char config is
  sensitive to host stalls (step time p10 ~35.5 ms is the GPU-bound floor; runs under load drift to 45+ ms).
  Protocol: pin to GPU0-local cores (`taskset -c 0,2,4,6,8,10`), ≥3 repeats interleaved across modes,
  report median-of-run-medians with min/max (`bench/summarize_e2e.py`). gpt2_124m is stable (±0.5%).
- Eager is NOT bit-reproducible by default (atomics in embedding/attention/cuBLAS backward). For loss-matching
  runs use `bench_e2e.py --deterministic` (bit-identical across runs, slower — never use for timing).
- gpt2_124m benchmarks use tiny-shakespeare with GPT-2 BPE (`nanogpt/data/shakespeare`), not OpenWebText.
  Both configs use bias=True, dropout=0.0, grad_accum=1 (see header of `bench/bench_e2e.py`).

## Commands

    # Data (once)
    (cd nanogpt/data/shakespeare_char && ../../../.venv/bin/python prepare.py)
    (cd nanogpt/data/shakespeare && ../../../.venv/bin/python prepare.py)

    # Summarize e2e results -> results/e2e_summary.md
    python bench/summarize_e2e.py

    # Build the extension (sm_86 only; ~3.5 min, no ninja). CUDA_HOME must be 12.6 (/usr/local/cuda is 12.2).
    # PyTorch 2.14 headers need C++20 (set in setup.py).
    CUDA_HOME=/usr/local/cuda-12.6 PATH=/usr/local/cuda-12.6/bin:$PATH TMPDIR=/data/vesaulov1/tmp \
      TORCH_CUDA_ARCH_LIST="8.6" .venv/bin/pip install --no-cache-dir -e . --no-build-isolation

    # Correctness
    pytest tests -q

    # Kernel microbenchmarks
    CUDA_VISIBLE_DEVICES=0 python bench/bench_kernels.py

    # End-to-end (mode: eager | fused | compile | fused+compile)
    CUDA_VISIBLE_DEVICES=0 python bench/bench_e2e.py --config shakespeare_char --mode fused --steps 200 --warmup 20
    CUDA_VISIBLE_DEVICES=0 python bench/bench_e2e.py --config gpt2_124m --mode fused --steps 200 --warmup 20

    # Nsight Systems timeline (~20 steps, NVTX ranges per step/phase)
    nsys profile -t cuda,nvtx,osrt --capture-range=cudaProfilerApi -o profiles/<name> \
      python bench/bench_e2e.py --config shakespeare_char --mode eager --steps 20 --profile

    # Nsight Compute — ALWAYS filter; unfiltered full-set profiling of a training step takes 10–30+ min
    ncu --set full -k regex:<kernel_name> --launch-skip 50 --launch-count 5 -o profiles/<name> \
      python bench/bench_e2e.py --config shakespeare_char --mode fused --steps 60

If `ncu` fails with `ERR_NVGPUCTRPERM`, profiling counters are restricted: run as root or set
driver option `NVreg_RestrictProfilingToAdminUsers=0`.

## Correctness rules (non-negotiable)

- Every op has tests vs. the PyTorch reference:
  - fp32: `torch.allclose(atol=1e-5, rtol=1e-5)` (loosen only with justification in the test)
  - bf16: compare against fp32 reference, `atol=1e-2, rtol=1e-2`
  - `torch.autograd.gradcheck` in fp64 on small shapes for every backward
- Test awkward shapes: hidden size not divisible by 4/8, a single row, non-power-of-2 rows, large rows (e.g. 4096).
- Before reporting any end-to-end result, the fused model must match eager loss within noise
  for the first ~50 steps with the same seed. Once, run Shakespeare-char to convergence both ways
  and plot the overlaid loss curves into `results/`.
- GELU is the **exact erf** form (`nn.GELU()` default), not the tanh approximation.
- nanoGPT LayerNorm may have `bias=False` — support both.

## Kernel conventions

- Vectorized loads (`float4`, `__nv_bfloat162`) with an alignment/size check and a scalar tail/fallback path.
- Coalesced access: consecutive threads → consecutive elements. Grid-stride loops for elementwise kernels.
- LayerNorm: one warp or block per row, warp-shuffle (`__shfl_xor_sync`) reductions, fp32 mean/var,
  Welford or two-pass — document which.
- Launch on `at::cuda::getCurrentCUDAStream()`; check with `C10_CUDA_KERNEL_LAUNCH_CHECK()`.
- Input checks in bindings: `is_cuda`, `is_contiguous`, dtype in {float32, bfloat16}.
- Keep a deliberately **naive** version of each kernel (`*_naive`) for before/after comparison in Nsight Compute.
- Save what forward needs for backward (e.g. mean/rstd for LN) rather than recomputing, unless recompute is measured faster.

## Integration with nanoGPT

- Fused path is behind a flag (`--fused` / config `use_fused_ops=True`). Eager path must stay exactly reproducible.
- Bias+GELU: `c_fc` matmul runs without bias (`F.linear(x, W)`), then `fused_bias_gelu(h, b)`.
- Residual+LN: in `Block.forward`, replace `x = x + attn(...)` followed by `ln_2(x)` with
  `x, y = fused_residual_ln(x, h, w, b)`.
- Don't touch attention (PyTorch SDPA already uses flash kernels on sm_86) or matmuls (cuBLAS).

## Benchmarking protocol

- Single GPU, warmup ≥ 20 steps, measure ≥ 200 steps, report mean ± std (or median + p10/p90).
- Time with CUDA events or `torch.cuda.synchronize()` around the timed region — never wall-clock without sync.
- If root is available, lock clocks (`nvidia-smi -lgc <freq>`) and note it. Note GPU temperature for long runs.
- `ncu` locks clocks to base by default → its kernel durations won't match wall-clock. Use ncu for
  throughput/bandwidth/occupancy metrics, CUDA events for timing. Never mix the two in one comparison.
- Kernel metric that matters: **achieved DRAM bandwidth (GB/s and % of 640)**. Compute bytes moved
  analytically and cross-check with ncu `dram__bytes`.
- Every row in `results/*.csv` records: git commit, config, mode, dtype, batch/seq, steps,
  mean/std step time, tokens/s, peak memory, GPU id, driver/CUDA/PyTorch versions, clock-lock yes/no.

## Honesty rule for results

Only report numbers that were actually measured by scripts in this repo and logged in `results/`.
No rounding up, no cherry-picked runs, no target numbers written in before measuring. If the fused
path is slower than `torch.compile`, say so in the README and explain why.

## Milestones

- [x] M0: nanoGPT runs on A4500; eager baseline logged for shakespeare_char and gpt2_124m (bf16)
- [x] M1: nsys timeline + top-kernel table (results/m1_*.md); ncu reports on the eager LN/GELU/bias-reduce kernels at training shapes (results/ncu_summary.md)
- [x] M2: bias+GELU fwd/bwd, naive + optimized, tests pass, kernel bench logged
- [x] M3: residual+LN forward (PyTorch backward), tests pass, kernel bench logged
- [x] M4: residual+LN backward, gradcheck passes
- [x] M5: end-to-end eager vs fused vs compile vs fused+compile; loss-curve overlay
      (50-step loss gate fails as literally specified on shakespeare_char; see README §3 / results/loss_match*.md)
- [x] M6: README with roofline plot, ncu before/after (results/ncu_summary.md, ncu_before_after.png; text details pages in results/ncu/ stand in for GUI screenshots), results tables
- [x] M7 (optional): 2-GPU DDP — nsys view of NCCL all-reduce overlap with backward;
      check `nvidia-smi topo -m` (NVLink vs PCIe)

## Working style for Claude

- Smallest change that moves a milestone forward; run `pytest tests -q` after every kernel change.
- When proposing an optimization, state the hypothesis (e.g. "uncoalesced stores, sectors/request
  well above ideal") and verify with ncu before/after.
- Don't add dependencies beyond PyTorch, numpy, pytest, matplotlib, pandas without asking.
- Don't commit `.nsys-rep` / `.ncu-rep` files; export summaries/screenshots to `results/` instead.
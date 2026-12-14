"""End-to-end training-step benchmark for nanoGPT: eager vs fused vs torch.compile.

Mirrors one nanoGPT train.py iteration (bf16 autocast, fused AdamW, grad clip 1.0,
cosine LR schedule), with gradient_accumulation_steps = 1 so that one "step" is one
forward + backward + optimizer update on a single micro-batch.

Timing: every step is bracketed by CUDA events on the current stream; the GPU time of
each step is read back after the loop. Warmup steps are excluded from statistics.

Usage:
    CUDA_VISIBLE_DEVICES=0 python bench/bench_e2e.py --config shakespeare_char --mode eager
    nsys profile -t cuda,nvtx,osrt --capture-range=cudaProfilerApi -o profiles/x \
        python bench/bench_e2e.py --config shakespeare_char --mode eager --steps 20 --profile

Data-parallel (M7): launch with torchrun; each rank trains on its own micro-batch of the config's
batch size (global batch = world_size x B), pinned to its GPU's NUMA-local cores:
    CUDA_VISIBLE_DEVICES=0,1 torchrun --standalone --nproc_per_node=2 bench/bench_e2e.py \
        --config gpt2_124m --mode fused --ddp-sync overlap
--ddp-sync: overlap = stock DDP (bucketed all-reduce launched during backward);
            after = same all-reduce volume, but one flat all-reduce after backward (no overlap);
            bf16 = stock DDP with the bf16_compress_hook (gradients all-reduced in bf16).
Only rank 0 writes the CSV row; step times are rank 0's (ranks are in lock-step via the all-reduce).
"""

import argparse
import contextlib
import csv
import datetime
import math
import os
import platform
import subprocess
import sys
import time

import numpy as np
import torch

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
NANOGPT_DIR = os.path.join(REPO, "nanogpt")
sys.path.insert(0, NANOGPT_DIR)
from model import GPT, GPTConfig  # noqa: E402

# Model / optimizer hyperparameters copied from nanogpt/config/train_*.py and train.py defaults.
# Deliberate deviations (recorded in every CSV row):
#   * bias=True for both: GPT-2 architecture; the fused bias+GELU target needs c_fc bias.
#     (train.py's default is bias=False.)
#   * dropout defaults to 0.0 (override with --dropout) so the benchmark measures the
#     ops we fuse, not RNG kernels.
#   * gradient_accumulation_steps = 1 (one micro-batch per step).
#   * gpt2_124m runs on tiny-shakespeare tokenized with GPT-2 BPE (data/shakespeare),
#     not OpenWebText: step time does not depend on which tokens are fed.
CONFIGS = {
    "shakespeare_char": dict(
        dataset="shakespeare_char", batch_size=64, block_size=256,
        n_layer=6, n_head=6, n_embd=384, vocab_size=None,  # from meta.pkl (65)
        learning_rate=1e-3, min_lr=1e-4, warmup_iters=100, lr_decay_iters=5000,
        beta1=0.9, beta2=0.99, weight_decay=1e-1,
    ),
    "gpt2_124m": dict(
        dataset="shakespeare", batch_size=12, block_size=1024,
        n_layer=12, n_head=12, n_embd=768, vocab_size=50304,
        learning_rate=6e-4, min_lr=6e-5, warmup_iters=2000, lr_decay_iters=600000,
        beta1=0.9, beta2=0.95, weight_decay=1e-1,
    ),
}
MODES = ["eager", "fused", "compile", "fused+compile"]
GRAD_CLIP = 1.0


def sh(cmd):
    try:
        return subprocess.check_output(cmd, shell=True, stderr=subprocess.DEVNULL, text=True).strip()
    except Exception:
        return ""


def git_commit():
    c = sh(f"git -C {REPO} rev-parse --short HEAD") or "nogit"
    # results/ is excluded: appending to results/e2e.csv must not mark later runs as dirty
    if sh(f"git -C {REPO} status --porcelain --untracked-files=no -- . ':!results'"):
        c += "-dirty"
    return c


def gpu_query(physical_id, fields):
    out = sh(f"nvidia-smi -i {physical_id} --query-gpu={fields} --format=csv,noheader,nounits")
    return [s.strip() for s in out.split(",")] if out else [""] * len(fields.split(","))


def physical_gpu_id(local_rank=0):
    vis = os.environ.get("CUDA_VISIBLE_DEVICES", "")
    return vis.split(",")[local_rank] if vis else str(local_rank)


def gpu_local_cpus(physical_id):
    """CPU cores on the GPU's NUMA node (sysfs local_cpulist of its PCI device)."""
    bus = sh(f"nvidia-smi -i {physical_id} --query-gpu=pci.bus_id --format=csv,noheader").lower()
    path = f"/sys/bus/pci/devices/{bus[4:] if bus.startswith('0000') else bus}/local_cpulist"
    try:
        cpus = set()
        for part in open(path).read().strip().split(","):
            a, _, b = part.partition("-")
            cpus.update(range(int(a), int(b or a) + 1))
        return cpus
    except OSError:
        return None


def get_lr(it, c):
    # identical to nanogpt/train.py get_lr
    if it < c["warmup_iters"]:
        return c["learning_rate"] * (it + 1) / (c["warmup_iters"] + 1)
    if it > c["lr_decay_iters"]:
        return c["min_lr"]
    ratio = (it - c["warmup_iters"]) / (c["lr_decay_iters"] - c["warmup_iters"])
    coeff = 0.5 * (1.0 + math.cos(math.pi * ratio))
    return c["min_lr"] + coeff * (c["learning_rate"] - c["min_lr"])


class Batches:
    """Random contiguous windows from train.bin, same sampling as train.py get_batch."""

    def __init__(self, dataset, batch_size, block_size, device, seed):
        self.path = os.path.join(NANOGPT_DIR, "data", dataset, "train.bin")
        if not os.path.exists(self.path):
            sys.exit(f"missing {self.path}: run prepare.py in nanogpt/data/{dataset}/")
        self.data = np.memmap(self.path, dtype=np.uint16, mode="r")
        self.B, self.T, self.device = batch_size, block_size, device
        self.gen = torch.Generator().manual_seed(seed)  # data order independent of model RNG

    def next(self):
        ix = torch.randint(len(self.data) - self.T, (self.B,), generator=self.gen)
        x = torch.stack([torch.from_numpy(self.data[i:i + self.T].astype(np.int64)) for i in ix])
        y = torch.stack([torch.from_numpy(self.data[i + 1:i + 1 + self.T].astype(np.int64)) for i in ix])
        return (x.pin_memory().to(self.device, non_blocking=True),
                y.pin_memory().to(self.device, non_blocking=True))


def build_model(c, args):
    vocab = c["vocab_size"]
    if vocab is None:
        import pickle
        with open(os.path.join(NANOGPT_DIR, "data", c["dataset"], "meta.pkl"), "rb") as f:
            vocab = pickle.load(f)["vocab_size"]
    gconf = GPTConfig(block_size=c["block_size"], vocab_size=vocab, n_layer=c["n_layer"],
                      n_head=c["n_head"], n_embd=c["n_embd"], dropout=args.dropout, bias=True)
    if args.mode.startswith("fused"):
        gconf.use_fused_ops = True
        gconf.fused_which = args.fused_which
    model = GPT(gconf).to("cuda")
    return model, vocab


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--config", choices=CONFIGS, default="shakespeare_char")
    p.add_argument("--mode", choices=MODES, default="eager")
    p.add_argument("--dtype", choices=["bfloat16", "float32"], default="bfloat16")
    p.add_argument("--steps", type=int, default=200, help="measured steps")
    p.add_argument("--warmup", type=int, default=20, help="unmeasured steps before timing")
    p.add_argument("--batch-size", type=int, default=None, help="override config batch size")
    p.add_argument("--dropout", type=float, default=0.0)
    p.add_argument("--seed", type=int, default=1337)
    p.add_argument("--profile", action="store_true",
                   help="cudaProfilerStart/Stop around measured steps (for nsys --capture-range)")
    p.add_argument("--clock-locked", default="no",
                   help="record whether SM clocks were locked (nvidia-smi -lgc), e.g. 'yes@1800MHz'")
    p.add_argument("--loss-log", default=None,
                   help="write per-step loss (warmup included) to this CSV")
    p.add_argument("--out", default=os.path.join(REPO, "results", "e2e.csv"))
    p.add_argument("--no-record", action="store_true", help="don't append to results CSV")
    p.add_argument("--note", default="")
    p.add_argument("--fused-which", default="ln+gelu", choices=["ln", "gelu", "ln+gelu"],
                   help="which fused ops the fused modes use")
    p.add_argument("--eval-interval", type=int, default=0,
                   help="if >0, every N steps estimate val loss on --eval-iters fixed val batches "
                        "(eval time is excluded from step timing)")
    p.add_argument("--eval-iters", type=int, default=20)
    p.add_argument("--ddp-sync", choices=["overlap", "after", "bf16"], default="overlap",
                   help="gradient synchronization under torchrun (see module docstring)")
    p.add_argument("--bucket-mb", type=int, default=25, help="DDP bucket_cap_mb")
    p.add_argument("--deterministic", action="store_true",
                   help="torch.use_deterministic_algorithms(True) for bit-reproducible loss "
                        "comparisons (sets CUBLAS_WORKSPACE_CONFIG); not for timing runs")
    args = p.parse_args()

    c = dict(CONFIGS[args.config])
    if args.batch_size:
        c["batch_size"] = args.batch_size
    if args.deterministic:
        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
        torch.use_deterministic_algorithms(True)
    world = int(os.environ.get("WORLD_SIZE", "1"))
    ddp = world > 1
    rank = local_rank = 0
    if ddp:
        import torch.distributed as dist
        from torch.nn.parallel import DistributedDataParallel as DDP
        dist.init_process_group("nccl")
        rank, local_rank = dist.get_rank(), int(os.environ["LOCAL_RANK"])
        torch.cuda.set_device(local_rank)
        cpus = gpu_local_cpus(physical_gpu_id(local_rank))
        if cpus:
            os.sched_setaffinity(0, cpus & os.sched_getaffinity(0) or cpus)
        if args.loss_log or args.eval_interval:
            sys.exit("--loss-log / --eval-interval are not supported under DDP")
    torch.manual_seed(args.seed)  # same init on every rank (DDP also broadcasts rank 0's weights)
    torch.cuda.manual_seed(args.seed)
    torch.backends.cuda.matmul.allow_tf32 = True  # as in train.py
    torch.backends.cudnn.allow_tf32 = True
    device = "cuda"

    model, vocab = build_model(c, args)
    optimizer = model.configure_optimizers(c["weight_decay"], c["learning_rate"],
                                           (c["beta1"], c["beta2"]), "cuda")
    if "compile" in args.mode:
        model = torch.compile(model)  # compile before the DDP wrap, as nanogpt/train.py does
    if ddp:
        model = DDP(model, device_ids=[local_rank], bucket_cap_mb=args.bucket_mb,
                    gradient_as_bucket_view=True)
        if args.ddp_sync == "bf16":
            from torch.distributed.algorithms.ddp_comm_hooks.default_hooks import bf16_compress_hook
            model.register_comm_hook(None, bf16_compress_hook)
        grads_after = args.ddp_sync == "after"
        params = [q for q in model.parameters() if q.requires_grad]

        def allreduce_after_backward():
            from torch._utils import _flatten_dense_tensors, _unflatten_dense_tensors
            gs = [q.grad for q in params]
            flat = _flatten_dense_tensors(gs)
            dist.all_reduce(flat)
            flat.div_(world)
            for g, f in zip(gs, _unflatten_dense_tensors(flat, gs)):
                g.copy_(f)
    amp = (torch.autocast(device_type="cuda", dtype=torch.bfloat16)
           if args.dtype == "bfloat16" else torch.autocast(device_type="cuda", enabled=False))
    batches = Batches(c["dataset"], c["batch_size"], c["block_size"], device, args.seed + rank)
    val_log = []
    if args.eval_interval:
        vb = Batches(c["dataset"], c["batch_size"], c["block_size"], device, args.seed + 1)
        vb.data = np.memmap(vb.path.replace("train.bin", "val.bin"), dtype=np.uint16, mode="r")
        val_batches = [vb.next() for _ in range(args.eval_iters)]

    def eval_val():
        model.eval()
        with torch.no_grad(), amp:
            v = torch.stack([model(xv, yv)[1] for xv, yv in val_batches]).mean().item()
        model.train()
        return v

    total = args.warmup + args.steps
    starts = [torch.cuda.Event(enable_timing=True) for _ in range(total)]
    ends = [torch.cuda.Event(enable_timing=True) for _ in range(total)]
    losses = []
    nvtx = torch.cuda.nvtx

    X, Y = batches.next()
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    t_wall0 = None
    for it in range(total):
        if it == args.warmup:
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
            t_wall0 = time.perf_counter()
            if args.profile:
                torch.cuda.profiler.start()
        lr = get_lr(it, c)
        for g in optimizer.param_groups:
            g["lr"] = lr
        nvtx.range_push(f"step {it}")
        starts[it].record()
        nvtx.range_push("forward")
        # sync=after: DDP decides in forward whether backward all-reduces, so forward must be
        # inside no_sync too (otherwise DDP's bucketed all-reduce still runs during backward)
        with amp, (model.no_sync() if ddp and grads_after else contextlib.nullcontext()):
            _, loss = model(X, Y)
        nvtx.range_pop()
        X, Y = batches.next()  # async prefetch while GPU runs, as in train.py
        nvtx.range_push("backward")
        if ddp and grads_after:
            with model.no_sync():
                loss.backward()
            nvtx.range_push("allreduce")
            allreduce_after_backward()
            nvtx.range_pop()
        else:
            loss.backward()
        nvtx.range_pop()
        nvtx.range_push("optimizer")
        torch.nn.utils.clip_grad_norm_(model.parameters(), GRAD_CLIP)
        optimizer.step()
        optimizer.zero_grad(set_to_none=True)
        nvtx.range_pop()
        ends[it].record()
        nvtx.range_pop()
        losses.append(loss.detach())
        if args.eval_interval and ((it + 1) % args.eval_interval == 0 or it + 1 == total):
            val_log.append((it, eval_val()))
    torch.cuda.synchronize()
    wall = time.perf_counter() - t_wall0
    if args.profile:
        torch.cuda.profiler.stop()

    ms = np.array([starts[i].elapsed_time(ends[i]) for i in range(args.warmup, total)])
    losses = [l.item() for l in losses]
    if not all(math.isfinite(l) for l in losses):
        sys.exit("non-finite loss encountered")
    tokens_per_step = c["batch_size"] * c["block_size"] * world  # global tokens per step
    peak_mb = torch.cuda.max_memory_allocated() / 2**20
    gid = physical_gpu_id(local_rank)
    if ddp:
        dist.barrier()
        dist.destroy_process_group()
        if rank != 0:
            return
    name, uuid, temp, sm_clk, drv = gpu_query(gid, "name,uuid,temperature.gpu,clocks.sm,driver_version")

    row = dict(
        timestamp=datetime.datetime.now().isoformat(timespec="seconds"),
        git_commit=git_commit(), config=args.config, mode=args.mode, dtype=args.dtype,
        batch_size=c["batch_size"], seq_len=c["block_size"], n_layer=c["n_layer"],
        n_embd=c["n_embd"], vocab_size=vocab, dropout=args.dropout, bias=True,
        warmup=args.warmup, steps=args.steps,
        step_ms_mean=round(ms.mean(), 4), step_ms_std=round(ms.std(ddof=1), 4),
        step_ms_median=round(float(np.median(ms)), 4),
        step_ms_p10=round(float(np.percentile(ms, 10)), 4),
        step_ms_p90=round(float(np.percentile(ms, 90)), 4),
        tokens_per_s=round(tokens_per_step / (ms.mean() / 1e3), 1),
        wall_s_measured=round(wall, 3),
        peak_mem_mb=round(peak_mb, 1),
        loss_first=round(losses[0], 5), loss_last=round(losses[-1], 5),
        gpu_id=",".join(physical_gpu_id(r) for r in range(world)) if ddp else gid, gpu_name=name, gpu_uuid=uuid, gpu_temp_end_c=temp, sm_clock_end_mhz=sm_clk,
        clock_locked=args.clock_locked, driver=drv, cuda=torch.version.cuda,
        torch=torch.__version__, python=platform.python_version(),
        host_loadavg_1m=round(os.getloadavg()[0], 2),
        profiled=args.profile, deterministic=args.deterministic,
        fused_which=args.fused_which if args.mode.startswith("fused") else "",
        eval_interval=args.eval_interval, world_size=world,
        ddp_sync=args.ddp_sync if ddp else "", bucket_mb=args.bucket_mb if ddp else "",
        note=args.note,
    )

    print(f"{args.config} | {args.mode} | {args.dtype} | B={c['batch_size']} T={c['block_size']}"
          + (f" | DDP x{world} sync={args.ddp_sync}" if ddp else ""))
    print(f"step time: {row['step_ms_mean']:.3f} ± {row['step_ms_std']:.3f} ms "
          f"(median {row['step_ms_median']:.3f}, p10 {row['step_ms_p10']:.3f}, p90 {row['step_ms_p90']:.3f})")
    print(f"tokens/s: {row['tokens_per_s']:.0f} | peak mem {peak_mb:.0f} MiB | "
          f"loss {losses[0]:.4f} -> {losses[-1]:.4f} | GPU {gid} {temp}C {sm_clk}MHz")

    if args.loss_log:
        os.makedirs(os.path.dirname(os.path.abspath(args.loss_log)), exist_ok=True)
        with open(args.loss_log, "w", newline="") as f:
            w = csv.writer(f)
            vals = dict(val_log)
            w.writerow(["step", "loss", "val_loss"])
            w.writerows((i, l, vals.get(i, "")) for i, l in enumerate(losses))

    if not args.no_record and not args.profile:
        os.makedirs(os.path.dirname(args.out), exist_ok=True)
        rows, fields = [], list(row)
        if os.path.exists(args.out):  # merge headers if columns were added since
            with open(args.out, newline="") as f:
                r = csv.DictReader(f)
                rows = list(r)
                fields = list(r.fieldnames) + [k for k in row if k not in r.fieldnames]
        rows.append(row)
        with open(args.out, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=fields, restval="")
            w.writeheader()
            w.writerows(rows)
        print(f"appended to {args.out}")


if __name__ == "__main__":
    main()

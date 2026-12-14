"""NCCL all-reduce bandwidth between the GPUs (what DDP's gradient sync can get on this machine).

  NCCL_DEBUG=INFO torchrun --standalone --nproc_per_node=2 bench/bench_allreduce.py
  -> results/allreduce.csv (+ prints algbw / busbw per size; NCCL's chosen transport is in the
     NCCL_DEBUG log: "via P2P/..." or "via SHM/..." lines)

algbw = bytes / time; busbw = algbw * 2 (n - 1) / n (nccl-tests convention: the per-link traffic
of a ring all-reduce, comparable to link bandwidth).
"""
import csv
import datetime
import os
import sys

import numpy as np
import torch
import torch.distributed as dist

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(REPO, "bench"))
from bench_e2e import git_commit  # noqa: E402


def main():
    dist.init_process_group("nccl")
    rank, world = dist.get_rank(), dist.get_world_size()
    local = int(os.environ["LOCAL_RANK"])
    torch.cuda.set_device(local)
    rows = []
    for mb in (1, 4, 16, 64, 128, 256, 512):
        n = mb * 2**20 // 4
        t = torch.ones(n, device="cuda", dtype=torch.float32)
        for _ in range(5):
            dist.all_reduce(t)
        torch.cuda.synchronize()
        times = []
        for _ in range(20):
            s, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            dist.barrier()
            s.record()
            dist.all_reduce(t)
            e.record()
            torch.cuda.synchronize()
            times.append(s.elapsed_time(e))
        ms = float(np.median(times))
        algbw = n * 4 / (ms / 1e3) / 1e9
        busbw = algbw * 2 * (world - 1) / world
        if rank == 0:
            print(f"{mb:4d} MiB fp32: {ms:8.3f} ms  algbw {algbw:6.2f} GB/s  busbw {busbw:6.2f} GB/s", flush=True)
        rows.append(dict(timestamp=datetime.datetime.now().isoformat(timespec="seconds"), git_commit=git_commit(),
                         world=world, mib=mb, median_ms=round(ms, 4), algbw_gbps=round(algbw, 3),
                         busbw_gbps=round(busbw, 3), torch=torch.__version__,
                         nccl=".".join(map(str, torch.cuda.nccl.version())),
                         nccl_p2p_level=os.environ.get("NCCL_P2P_LEVEL", ""),
                         nccl_p2p_disable=os.environ.get("NCCL_P2P_DISABLE", ""),
                         nccl_shm_disable=os.environ.get("NCCL_SHM_DISABLE", ""),
                         p2p_access=torch.cuda.can_device_access_peer(0, 1) if torch.cuda.device_count() > 1 else ""))
    if rank == 0:
        out = os.path.join(REPO, "results", "allreduce.csv")
        new = not os.path.exists(out)
        with open(out, "a", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]))
            if new:
                w.writeheader()
            w.writerows(rows)
    dist.destroy_process_group()


if __name__ == "__main__":
    main()

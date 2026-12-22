"""All-reduce benchmark (Problem distributed_communication_single_node).

Sweeps backend x world size x tensor size on ONE node and records how long a
single all_reduce takes. Supersedes distributed_hello_world.py.

    # CPU / Gloo (works on any machine)
    uv run python -m cs336_systems.allreduce_benchmark --backend gloo --world-sizes 2 4 6
    # GPU / NCCL (needs >= world_size GPUs; larger world sizes are skipped)
    uv run python -m cs336_systems.allreduce_benchmark --backend nccl --world-sizes 2 4 6
    # Plot everything collected so far
    uv run python -m cs336_systems.allreduce_benchmark --plot

Results are appended to reports/allreduce.csv (one row per setting), so runs
on different machines (laptop gloo, cloud nccl) end up in one table.
"""

import argparse
import csv
import datetime
import os
import socket
import statistics
import time

import torch
import torch.distributed as dist
import torch.multiprocessing as mp

CSV_PATH = "reports/allreduce.csv"
FIELDS = ["backend", "device", "world_size", "size_mb", "iters",
          "median_ms", "max_rank_mean_ms", "min_rank_mean_ms",
          "algbw_gbps", "busbw_gbps", "host", "gpu", "date"]


def free_port():
    # Each mp.spawn gets a fresh port: reusing 29500 right after the previous
    # group shut down can hit "address already in use" (socket TIME_WAIT).
    with socket.socket() as s:
        s.bind(("", 0))
        return s.getsockname()[1]


def setup(rank, world_size, backend, port):
    os.environ["MASTER_ADDR"] = "localhost"
    os.environ["MASTER_PORT"] = str(port)
    if backend == "nccl":
        # One process <-> one GPU. Without this every rank would use cuda:0
        # and NCCL fails ("duplicate GPU") or silently serializes.
        torch.cuda.set_device(rank)
    dist.init_process_group(backend, rank=rank, world_size=world_size)


def sync(device):
    # CUDA ops (incl. NCCL collectives) are async: the Python call returns
    # before the GPU finishes. Without a sync you time the *launch*, not the work.
    if device.type == "cuda":
        torch.cuda.synchronize()


def worker(rank, world_size, backend, port, sizes_mb, warmup, iters, out_path):
    setup(rank, world_size, backend, port)
    device = torch.device(f"cuda:{rank}" if backend == "nccl" else "cpu")

    for size_mb in sizes_mb:
        numel = size_mb * 1024 ** 2 // 4  # float32 = 4 bytes
        data = torch.rand(numel, dtype=torch.float32, device=device)

        # Warmup: first collectives pay for connection setup / NCCL comm init /
        # buffer allocation. We don't want that in the steady-state number.
        for _ in range(warmup):
            dist.all_reduce(data)
        sync(device)

        times = []
        for _ in range(iters):
            dist.barrier()          # start every iteration together
            sync(device)
            t0 = time.perf_counter()
            dist.all_reduce(data)
            sync(device)
            times.append(time.perf_counter() - t0)

        # Each rank measured its own view. A collective is only done when the
        # slowest rank is done, so gather all ranks and report the max.
        per_rank = [None] * world_size
        dist.all_gather_object(per_rank, times)

        if rank == 0:
            means = [statistics.mean(t) for t in per_rank]
            # per-iteration max over ranks, then median over iterations
            per_iter_max = [max(ts) for ts in zip(*per_rank)]
            med = statistics.median(per_iter_max)
            nbytes = numel * 4
            algbw = nbytes / med / 1e9
            # Ring all-reduce moves 2(n-1)/n of the data per rank; "bus bandwidth"
            # normalizes that away so different world sizes are comparable to
            # the link's hardware bandwidth (same convention as nccl-tests).
            busbw = algbw * 2 * (world_size - 1) / world_size
            row = {
                "backend": backend, "device": device.type, "world_size": world_size,
                "size_mb": size_mb, "iters": iters,
                "median_ms": f"{med * 1e3:.3f}",
                "max_rank_mean_ms": f"{max(means) * 1e3:.3f}",
                "min_rank_mean_ms": f"{min(means) * 1e3:.3f}",
                "algbw_gbps": f"{algbw:.2f}", "busbw_gbps": f"{busbw:.2f}",
                "host": socket.gethostname(),
                "gpu": torch.cuda.get_device_name(0) if device.type == "cuda" else "",
                "date": datetime.datetime.now().isoformat(timespec="seconds"),
            }
            new = not os.path.exists(out_path)
            with open(out_path, "a", newline="") as f:
                w = csv.DictWriter(f, fieldnames=FIELDS)
                if new:
                    w.writeheader()
                w.writerow(row)
            print(f"{backend} ws={world_size} {size_mb}MB: {row['median_ms']} ms, "
                  f"busbw {row['busbw_gbps']} GB/s", flush=True)
        del data

    dist.barrier()
    dist.destroy_process_group()


def plot(csv_path):
    import matplotlib.pyplot as plt
    import pandas as pd

    df = pd.read_csv(csv_path)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    for (backend, ws), g in df.groupby(["backend", "world_size"]):
        g = g.sort_values("size_mb")
        label = f"{backend} x{ws}"
        axes[0].plot(g["size_mb"], g["median_ms"], marker="o", label=label)
        axes[1].plot(g["size_mb"], g["busbw_gbps"], marker="o", label=label)
    for ax, ylabel in zip(axes, ["latency (ms, median)", "bus bandwidth (GB/s)"]):
        ax.set_xscale("log")
        ax.set_xlabel("tensor size (MB, float32)")
        ax.set_ylabel(ylabel)
        ax.grid(alpha=0.3)
    axes[0].set_yscale("log")
    axes[1].legend()
    fig.suptitle("Single-node all-reduce")
    fig.tight_layout()
    out = csv_path.replace(".csv", ".png")
    fig.savefig(out, dpi=150)
    print("wrote", out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--backend", choices=["gloo", "nccl"], default="gloo")
    ap.add_argument("--world-sizes", type=int, nargs="+", default=[2, 4, 6])
    ap.add_argument("--sizes-mb", type=int, nargs="+", default=[1, 10, 100, 1024])
    ap.add_argument("--warmup", type=int, default=5)
    ap.add_argument("--iters", type=int, default=20)
    ap.add_argument("--out", default=CSV_PATH)
    ap.add_argument("--plot", action="store_true", help="only plot the existing CSV")
    args = ap.parse_args()

    if args.plot:
        plot(args.out)
        return

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    for ws in args.world_sizes:
        if args.backend == "nccl" and ws > torch.cuda.device_count():
            print(f"skip world_size={ws}: only {torch.cuda.device_count()} GPU(s)")
            continue
        mp.spawn(worker, nprocs=ws, join=True,
                 args=(ws, args.backend, free_port(), args.sizes_mb,
                       args.warmup, args.iters, args.out))


if __name__ == "__main__":
    main()

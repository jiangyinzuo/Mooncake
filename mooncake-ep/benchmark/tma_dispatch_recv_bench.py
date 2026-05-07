#!/usr/bin/env python3
"""Benchmark the experimental Hopper TMA dispatch receive-copy path.

Example:
  torchrun --standalone --nproc_per_node=2 \
    mooncake-ep/benchmark/tma_dispatch_recv_bench.py --compare-disable-tma

The default run uses Mooncake EP's automatic policy. On Hopper, BF16/FP8
dispatch receive packing may use TMA unless MC_EP_DISABLE_TMA=1 is set.
"""

from __future__ import annotations

import argparse
import os
from contextlib import contextmanager

import torch
import torch.distributed as dist

from mooncake.mooncake_ep_buffer import Buffer


@contextmanager
def temporary_env(name: str, value: str | None):
    old_value = os.environ.get(name)
    if value is None:
        os.environ.pop(name, None)
    else:
        os.environ[name] = value
    try:
        yield
    finally:
        if old_value is None:
            os.environ.pop(name, None)
        else:
            os.environ[name] = old_value


def init_dist():
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    rank = int(os.environ.get("RANK", "0"))
    world_size = int(os.environ.get("WORLD_SIZE", "1"))

    torch.cuda.set_device(local_rank)
    dist.init_process_group(backend="mooncake")
    group = dist.new_group(list(range(world_size)))
    return local_rank, rank, world_size, group


def make_inputs(args, rank: int, world_size: int):
    torch.manual_seed(args.seed + rank)
    x = torch.randn(
        (args.tokens, args.hidden), dtype=torch.bfloat16, device="cuda"
    )
    scores = torch.randn(
        (args.tokens, args.experts), dtype=torch.float32, device="cuda"
    )
    topk_idx = torch.topk(scores, args.topk, dim=-1, largest=True, sorted=True)[1]
    active_ranks = torch.ones((world_size,), dtype=torch.int32, device="cuda")
    return x, topk_idx, active_ranks


def run_dispatch(buffer: Buffer, x, topk_idx, active_ranks, args):
    packed_recv_x, packed_recv_count, handle, event, hook = buffer.dispatch(
        x,
        topk_idx,
        active_ranks,
        args.tokens,
        args.experts,
        args.timeout_us,
        use_fp8=args.use_fp8,
        async_finish=True,
        return_recv_hook=False,
    )
    event.current_stream_wait()
    return packed_recv_x, packed_recv_count


def benchmark_one(
    label: str, disable_tma: bool, args, rank: int, world_size: int, group
):
    env_value = "1" if disable_tma else None
    with temporary_env("MC_EP_DISABLE_TMA", env_value):
        ep_buffer_bytes = Buffer.get_ep_buffer_size_hint(
            args.tokens, args.hidden, world_size, args.experts
        )
        buffer = Buffer(group, num_ep_buffer_bytes=ep_buffer_bytes)
        if buffer._use_fallback:
            if rank == 0:
                print(f"{label}: skipped because EP fast path is unavailable")
            return

        x, topk_idx, active_ranks = make_inputs(args, rank, world_size)
        dist.barrier()

        for _ in range(args.warmup):
            run_dispatch(buffer, x, topk_idx, active_ranks, args)
        torch.cuda.synchronize()

        start_events = [
            torch.cuda.Event(enable_timing=True) for _ in range(args.iters)
        ]
        end_events = [
            torch.cuda.Event(enable_timing=True) for _ in range(args.iters)
        ]
        last_count = None
        for i in range(args.iters):
            start_events[i].record()
            _, last_count = run_dispatch(buffer, x, topk_idx, active_ranks, args)
            end_events[i].record()
        torch.cuda.synchronize()

        times_us = torch.tensor(
            [
                start.elapsed_time(end) * 1000.0
                for start, end in zip(start_events, end_events)
            ],
            dtype=torch.float64,
            device="cuda",
        )
        bytes_per_token = args.hidden
        if args.use_fp8:
            bytes_per_token += (args.hidden // 128) * 4
        else:
            bytes_per_token *= 2
        local_recv_bytes = (
            last_count.sum().to(torch.float64) * bytes_per_token
            if last_count is not None
            else torch.tensor(0.0, dtype=torch.float64, device="cuda")
        )

        stats = torch.tensor(
            [
                times_us.mean().item(),
                times_us.min().item(),
                times_us.max().item(),
                local_recv_bytes.item(),
            ],
            dtype=torch.float64,
            device="cuda",
        )
        gathered = [torch.empty_like(stats) for _ in range(world_size)]
        dist.all_gather(gathered, stats)

        if rank == 0:
            avg_us = sum(item[0].item() for item in gathered) / world_size
            min_us = min(item[1].item() for item in gathered)
            max_us = max(item[2].item() for item in gathered)
            recv_gb = sum(item[3].item() for item in gathered) / 1e9
            recv_gbps = recv_gb / (avg_us / 1e6) if avg_us > 0 else 0.0
            print(
                f"{label}: avg={avg_us:.2f} us, min={min_us:.2f} us, "
                f"max={max_us:.2f} us, recv-pack-bytes={recv_gb:.4f} GB, "
                f"approx-recv-pack-bw={recv_gbps:.2f} GB/s",
                flush=True,
            )


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--tokens", type=int, default=128)
    parser.add_argument("--hidden", type=int, default=7168)
    parser.add_argument("--experts", type=int, default=288)
    parser.add_argument("--topk", type=int, default=8)
    parser.add_argument("--warmup", type=int, default=20)
    parser.add_argument("--iters", type=int, default=50)
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--timeout-us", type=int, default=-1)
    parser.add_argument("--use-fp8", action="store_true")
    parser.add_argument("--disable-tma", action="store_true")
    parser.add_argument("--compare-disable-tma", action="store_true")
    return parser.parse_args()


def main():
    args = parse_args()
    local_rank, rank, world_size, group = init_dist()
    del local_rank

    if args.experts % world_size != 0:
        raise ValueError("--experts must be divisible by WORLD_SIZE")

    try:
        if args.compare_disable_tma:
            benchmark_one("auto", False, args, rank, world_size, group)
            benchmark_one("disabled", True, args, rank, world_size, group)
        else:
            benchmark_one(
                "disabled" if args.disable_tma else "auto",
                args.disable_tma,
                args,
                rank,
                world_size,
                group,
            )
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()

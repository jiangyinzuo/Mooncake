# Mooncake EP Benchmarks

## Hopper TMA Dispatch Receive Copy

`tma_dispatch_recv_bench.py` measures BF16 or FP8 `dispatch` with the
experimental Hopper TMA receive-packing path enabled automatically when
supported. Use `--compare-disable-tma` to run the default path and then run
again with `MC_EP_DISABLE_TMA=1`.

```bash
torchrun --standalone --nproc_per_node=2 \
  mooncake-ep/benchmark/tma_dispatch_recv_bench.py \
  --compare-disable-tma
```

Add `--use-fp8` to benchmark the FP8 dispatch receive-packing path.

The benchmark reports full dispatch kernel latency and an approximate receive
packing bandwidth based on the number of locally packed tokens.

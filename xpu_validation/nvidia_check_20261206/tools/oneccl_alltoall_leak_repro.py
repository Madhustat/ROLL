"""2 ranks, one per XPU. Each iteration all_to_all_single's a fresh buffer with uneven splits (as MoE expert parallel
does), frees it and empties the cache; prints device memory in use since start. Growth per iteration = leak."""
import os
import sys

import torch
import torch.distributed as dist
import torch.multiprocessing as mp

MIB, ITERS = int(os.environ.get("MIB", 64)), int(os.environ.get("ITERS", 15))


def run(rank):
    os.environ.update(MASTER_ADDR="127.0.0.1", MASTER_PORT="29641")
    torch.xpu.set_device(rank)
    dist.init_process_group("xccl", rank=rank, world_size=2, device_id=torch.device(f"xpu:{rank}"))
    n = MIB * 2**20 // 2
    a, b = n // 3, n - n // 3
    in_splits = [a, b] if rank == 0 else [b, a]
    out_splits = [a, b] if rank == 0 else [b, a]
    free0, _ = torch.xpu.mem_get_info(rank)
    for i in range(ITERS):
        x = torch.full((n,), float(rank + 1), dtype=torch.bfloat16, device=f"xpu:{rank}")
        y = torch.empty(sum(out_splits), dtype=torch.bfloat16, device=f"xpu:{rank}")
        dist.all_to_all_single(y, x, out_splits, in_splits)
        ok = bool((y[: out_splits[0]] == 1).all()) and bool((y[out_splits[0]:] == 2).all())
        del x, y
        torch.xpu.synchronize()
        torch.xpu.empty_cache()
        dist.barrier()
        free, _ = torch.xpu.mem_get_info(rank)
        print(f"rank {rank} iter {i:2d} exact={ok}: in use +{(free0 - free) / 2**20:7.0f} MiB", flush=True)
    dist.destroy_process_group()


if __name__ == "__main__":
    print({k: v for k, v in os.environ.items() if k.startswith("CCL_")}, file=sys.stderr)
    mp.spawn(run, nprocs=2)

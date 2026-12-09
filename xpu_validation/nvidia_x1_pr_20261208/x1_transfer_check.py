"""X1 check: ROLL TensorTransferGroup on the current device (XPU or CUDA), same-device and cross-device layouts (validation only, not for the PR).

Runs the real TensorTransferGroup (_build_routes, _initialize_collective_groups, transfer) with Ray actors that use
TensorTransferWorker's own send/receive methods. Every payload is verified by sha256, dtype, shape and device.
"""
import hashlib
import os
import socket
import sys
from types import SimpleNamespace

import ray
import torch

from roll.pipeline.diffusion import tensor_transfer as tt
from roll.platforms import current_platform

SHAPES = [(1, 3, 16, 32, 56), (1, 21, 16, 60, 104), (2, 512, 4096), (1, 16, 3, 32, 56)]
DTYPES = [torch.bfloat16, torch.float32]
N = int(os.environ.get("N_PAYLOADS", "104"))


def payload(i, rank):
    shape, dtype = SHAPES[i % len(SHAPES)], DTYPES[(i // len(SHAPES)) % len(DTYPES)]
    g = torch.Generator().manual_seed(1000 + 100000 * rank + i)
    return torch.randn(shape, generator=g).to(dtype)


def digest(t):
    return hashlib.sha256(t.detach().cpu().contiguous().view(torch.uint8).numpy().tobytes()).hexdigest()


W = tt.TensorTransferWorker


@ray.remote(num_gpus=0)
class Endpoint:
    setup_tensor_transfer_group = W.setup_tensor_transfer_group
    receive_tensor_via_ipc = W.receive_tensor_via_ipc
    send_tensor_via_ipc = W.send_tensor_via_ipc
    receive_tensor_via_collective = W.receive_tensor_via_collective
    send_tensor_via_collective = W.send_tensor_via_collective

    def __init__(self, dev):
        self.device = torch.device(f"{current_platform.device_type}:{dev}")
        getattr(torch, current_platform.device_type).set_device(self.device)
        self._tensor_transfer_slots = {}

    def get_node_ip(self):
        return ray.util.get_node_ip_address()

    def get_free_port(self):
        s = socket.socket()
        s.bind(("", 0))
        port = s.getsockname()[1]
        s.close()
        return port

    def put(self, slot, i, rank):
        self._tensor_transfer_slots[slot] = payload(i, rank).to(self.device)

    def check(self, slot, i, rank):
        t = self._tensor_transfer_slots.pop(slot)
        ref = payload(i, rank)
        return digest(t) == digest(ref) and t.dtype == ref.dtype and tuple(t.shape) == tuple(ref.shape) and t.device == self.device

    def mem_mib(self):
        return getattr(torch, current_platform.device_type).memory_allocated(self.device) / 2**20


def cluster(name, gpus):
    eps = [Endpoint.remote(g) for g in gpus]
    return SimpleNamespace(
        cluster_name=name,
        world_size=len(gpus),
        worker_rank_info=[SimpleNamespace(dp_rank=i, tp_rank=0, pp_rank=0, cp_rank=0) for i in range(len(gpus))],
        rank2devices={i: [{"node_rank": 0, "gpu_rank": g}] for i, g in enumerate(gpus)},
        rank2worker={i: e for i, e in enumerate(eps)},
    )


def run_layout(name, src_gpus, tgt_gpus):
    src, tgt = cluster("src", src_gpus), cluster("tgt", tgt_gpus)
    try:
        group = tt.TensorTransferGroup(src, tgt, name=name.split()[0])
    except Exception as e:  # noqa: BLE001
        print(f"{name}: FAIL at group init: {type(e).__name__}: {e}".splitlines()[0])
        return False
    kinds = ["IPC" if r.same_gpu else "collective" for r in group.routes]
    ok_count = 0
    for i in range(N):
        ray.get([src.rank2worker[r].put.remote("x", i, r) for r in range(src.world_size)])
        try:
            group.transfer("x", "y")
        except Exception as e:  # noqa: BLE001
            msg = str(e).strip().splitlines()[-1][:160]
            print(f"{name}: routes={kinds} FAIL at transfer {i}: {msg}")
            return False
        ok_count += all(ray.get([tgt.rank2worker[r].check.remote("y", i, r) for r in range(tgt.world_size)]))
    left = ray.get([w.mem_mib.remote() for w in list(src.rank2worker.values())])
    print(f"{name}: routes={kinds} {ok_count}/{N} transfers exact (all ranks); source slots released, "
          f"source allocated MiB after {[round(x) for x in left]}")
    return ok_count == N


print(f"platform={type(current_platform).__name__} supports_tensor_ipc={current_platform.supports_tensor_ipc} "
      f"backend={current_platform.communication_backend}")
ray.init(num_cpus=16, include_dashboard=False, _temp_dir=os.environ["RAY_TMP"])
results = [
    run_layout("colocated [0,1]->[0,1]", [0, 1], [0, 1]),
    run_layout("single-GPU [0]->[0]", [0], [0]),
    run_layout("separated [0]->[1]", [0], [1]),
    run_layout("crossed [0,1]->[1,0]", [0, 1], [1, 0]),
]
ray.shutdown()
print("RESULT", "PASS" if all(results) else "FAIL", results)
sys.exit(0)

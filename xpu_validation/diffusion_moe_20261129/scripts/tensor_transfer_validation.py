"""Validation of ROLL diffusion tensor-transfer routes (device-neutral; not part of any PR)."""
import hashlib
import os
import shutil
import sys
from types import SimpleNamespace

import torch

from roll.pipeline.diffusion import tensor_transfer as tt
from roll.platforms import current_platform

# Part 1: route selection with mocked clusters (no devices).


def cluster(name, gpus, node=0):
    return SimpleNamespace(
        cluster_name=name,
        world_size=len(gpus),
        worker_rank_info=[SimpleNamespace(dp_rank=i, tp_rank=0, pp_rank=0, cp_rank=0) for i in range(len(gpus))],
        rank2devices={i: [{"node_rank": node, "gpu_rank": g}] for i, g in enumerate(gpus)},
    )


def routes(src, tgt):
    g = tt.TensorTransferGroup.__new__(tt.TensorTransferGroup)
    g.src_cluster, g.tgt_cluster, g.name = src, tgt, "t"
    return ["IPC" if r.same_gpu else "collective" for r in g._build_routes()]


cases = {
    "colocated [0,1]->[0,1]": (cluster("a", [0, 1]), cluster("b", [0, 1])),
    "separated [0]->[1]": (cluster("a", [0]), cluster("b", [1])),
    "mixed [0,1]->[0,2]": (cluster("a", [0, 1]), cluster("b", [0, 2])),
    "crossed [0,1]->[1,0]": (cluster("a", [0, 1]), cluster("b", [1, 0])),
}
cls = type(current_platform)
orig = getattr(cls, "supports_tensor_ipc", None)
print(f"platform={cls.__name__} supports_tensor_ipc={orig} (None = attribute absent, treated as True)")
for ipc in (True, False):
    cls.supports_tensor_ipc = ipc
    for name, (s, t) in cases.items():
        err = tt.TensorTransferGroup.compatibility_error(s, t)
        print(f"  supports_tensor_ipc={ipc!s:5} {name:24} routes={routes(s, t)} -> "
              f"{'direct' if err is None else 'CPU fallback: ' + err}")
if orig is None:
    del cls.supports_tensor_ipc
else:
    cls.supports_tensor_ipc = orig
if len(sys.argv) > 1 and sys.argv[1] == "cpu-only":
    raise SystemExit(0)

# Part 2: real routes on XPU under Ray.
import psutil  # noqa: E402
import ray  # noqa: E402

SHAPES = [(1, 3, 16, 32, 56), (1, 21, 16, 60, 104), (2, 512, 4096), (1, 16, 3, 32, 56)]
DTYPES = [torch.bfloat16, torch.float32]
N = int(os.environ.get("N_PAYLOADS", "104"))


def payload(i):
    shape, dtype = SHAPES[i % len(SHAPES)], DTYPES[(i // len(SHAPES)) % len(DTYPES)]
    g = torch.Generator().manual_seed(1000 + i)
    return torch.randn(shape, generator=g).to(dtype)


def digest(t):
    return hashlib.sha256(t.detach().cpu().contiguous().view(torch.uint8).numpy().tobytes()).hexdigest()


def shm_used():
    u = shutil.disk_usage("/dev/shm")
    return u.used


@ray.remote
class Endpoint:
    def __init__(self, dev):
        import torch as t

        self.dev = t.device(f"{current_platform.device_type}:{dev}")
        current_platform.set_device(self.dev)

    def ip_port(self):
        import socket

        s = socket.socket()
        s.bind(("", 0))
        p = s.getsockname()[1]
        s.close()
        return ray.util.get_node_ip_address(), p

    def init_group(self, rank, addr, port, name):
        from roll.utils.collective import collective

        collective.init_collective_group(world_size=2, rank=rank, master_addr=addr, master_port=port, group_name=name)
        collective.allreduce(torch.zeros(1, device=self.dev), group_name=name)
        return current_platform.communication_backend

    def rss(self):
        return psutil.Process().memory_info().rss

    def send_collective(self, i, name):
        from roll.utils.collective import collective

        t = payload(i).to(self.dev)
        collective.broadcast(t, src_rank=0, group_name=name)
        current_platform.synchronize()
        return digest(t)

    def recv_collective(self, i, name):
        from roll.utils.collective import collective

        ref = payload(i)
        t = torch.empty(ref.shape, dtype=ref.dtype, device=self.dev)
        collective.broadcast(t, src_rank=0, group_name=name)
        current_platform.synchronize()
        out = (digest(t), str(t.dtype), tuple(t.shape), str(t.device))
        del t
        return out

    def make_cpu(self, i):
        return payload(i).to(self.dev).detach().cpu()

    def take_cpu(self, cpu_tensor):
        t = cpu_tensor.to(self.dev)
        current_platform.synchronize()
        out = (digest(t), str(t.dtype), tuple(t.shape), str(t.device))
        del t
        return out

    def make_ipc(self, i):
        from roll.utils.cuda_ipc_utils import MultiprocessingSerializer

        self._keep = payload(i).to(self.dev)
        current_platform.synchronize()
        return MultiprocessingSerializer.serialize(self._keep)

    def take_ipc(self, handle):
        from roll.utils.cuda_ipc_utils import MultiprocessingSerializer

        t = MultiprocessingSerializer.deserialize(handle).clone()
        current_platform.synchronize()
        out = (digest(t), str(t.dtype), tuple(t.shape), str(t.device))
        del t
        return out

    def try_ipc(self):
        from roll.utils.cuda_ipc_utils import MultiprocessingSerializer

        try:
            MultiprocessingSerializer.serialize(torch.ones(4, device=self.dev))
            return "serialized"
        except Exception as e:  # noqa: BLE001
            return f"{type(e).__name__}: {e}"


ray.init(num_cpus=8, include_dashboard=False, _temp_dir=os.environ.get("RAY_TMP", "/tmp/ray_tt"))
a, b, c = Endpoint.remote(0), Endpoint.remote(1), Endpoint.remote(0)
(addr, port) = ray.get(a.ip_port.remote())
backends = ray.get([a.init_group.remote(0, addr, port, "tt_cross"), b.init_group.remote(1, addr, port, "tt_cross")])
print(f"cross-device group backend: {backends}")
print(f"IPC serialize of a {current_platform.device_type} tensor: {ray.get(a.try_ipc.remote())}")

D = current_platform.device_type
same = "IPC" if getattr(type(current_platform), "supports_tensor_ipc", True) else "CPU fallback"
for route in (f"collective {D}:0 -> {D}:1", f"{same} {D}:0 -> {D}:0 (other process)"):
    shm0, rss0 = shm_used(), ray.get((b if route.startswith("collective") else c).rss.remote())
    bad = 0
    for i in range(N):
        want = digest(payload(i))
        if route.startswith("collective"):
            s, r = ray.get([a.send_collective.remote(i, "tt_cross"), b.recv_collective.remote(i, "tt_cross")])
            dst = f"{D}:1"
        elif route.startswith("IPC"):
            s = want
            r = ray.get(c.take_ipc.remote(a.make_ipc.remote(i)))
            dst = f"{D}:0"
        else:
            s = want
            r = ray.get(c.take_cpu.remote(a.make_cpu.remote(i)))
            dst = f"{D}:0"
        ref = payload(i)
        ok = s == want and r[0] == want and r[1] == str(ref.dtype) and r[2] == tuple(ref.shape) and r[3] == dst
        bad += not ok
    rss1 = ray.get((b if route.startswith("collective") else c).rss.remote())
    print(f"{route}: {N - bad}/{N} payloads exact (sha256, dtype, shape, device); "
          f"receiver RSS {rss0 / 2**20:.0f} -> {rss1 / 2**20:.0f} MiB; /dev/shm used {shm0 / 2**20:.0f} -> "
          f"{shm_used() / 2**20:.0f} MiB")
import gc, time  # noqa: E401,E402
gc.collect(); time.sleep(5)
print(f"after releasing references (+5 s): /dev/shm used {shm_used() / 2**20:.0f} MiB; "
      f"object store used {(ray.cluster_resources()['object_store_memory'] - ray.available_resources().get('object_store_memory', 0)) / 2**20:.0f} MiB")
print("dtypes covered:", sorted({str(payload(i).dtype) for i in range(N)}), "shapes:", sorted({tuple(payload(i).shape) for i in range(N)}))
ray.shutdown()

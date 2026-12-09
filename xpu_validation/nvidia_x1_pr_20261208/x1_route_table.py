"""Route selection per layout for supports_tensor_ipc True (CUDA) and False (XPU), using ROLL's _build_routes."""
from types import SimpleNamespace
from roll.pipeline.diffusion import tensor_transfer as tt
from roll.platforms import current_platform


def cluster(name, gpus):
    return SimpleNamespace(cluster_name=name, world_size=len(gpus),
                           worker_rank_info=[SimpleNamespace(dp_rank=i, tp_rank=0, pp_rank=0, cp_rank=0) for i in range(len(gpus))],
                           rank2devices={i: [{"node_rank": 0, "gpu_rank": g}] for i, g in enumerate(gpus)})


cls = type(current_platform)
for ipc in (True, False):
    cls.supports_tensor_ipc = ipc
    for name, s, t in [("colocated [0,1]->[0,1]", [0, 1], [0, 1]), ("separated [0]->[1]", [0], [1]),
                       ("mixed [0,1]->[0,2]", [0, 1], [0, 2]), ("crossed [0,1]->[1,0]", [0, 1], [1, 0])]:
        g = tt.TensorTransferGroup.__new__(tt.TensorTransferGroup)
        g.src_cluster, g.tgt_cluster, g.name = cluster("a", s), cluster("b", t), "t"
        print(f"supports_tensor_ipc={ipc!s:5} {name:24} {['IPC' if r.same_gpu else 'collective' for r in g._build_routes()]}")

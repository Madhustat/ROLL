"""Call ROLL's real VeOmni init on CPU (2 gloo ranks, Ulysses 2) and the registry import PR A changes."""
import os, sys, traceback
import torch.multiprocessing as mp

def rank_main(rank, port, out):
    os.environ.update(MASTER_ADDR="127.0.0.1", MASTER_PORT=str(port), RANK=str(rank), WORLD_SIZE="2", LOCAL_RANK=str(rank))
    from types import SimpleNamespace
    import torch.distributed as dist
    import roll.distributed.strategy.veomni_strategy as vs
    vs.current_platform = SimpleNamespace(device_type="cpu", communication_backend="gloo")
    try:
        ns = vs._initialize_veomni_parallel_state({"ulysses_parallel_size": 2})
        msg = f"OK world={ns.world_size} dp={ns.dp_size} ulysses={ns.ulysses_size} ulysses_rank={ns.ulysses_rank} sp={ns.sp_enabled} dp_mode={ns.dp_mode}"
    except Exception as e:
        msg = f"FAIL {type(e).__name__}: {str(e)[:120]}"
    finally:
        if dist.is_initialized(): dist.destroy_process_group()
    out[rank] = msg

if __name__ == "__main__":
    import veomni
    print("veomni:", os.path.dirname(veomni.__file__))
    mgr = mp.Manager(); out = mgr.dict()
    mp.spawn(rank_main, args=(29500 + os.getpid() % 1000, out), nprocs=2, join=True)
    print("init  rank0:", out[0]); print("init  rank1:", out[1])
    # the registry import used by VeOmniInferStrategy (main imports only from veomni.models.loader)
    import inspect, roll.distributed.strategy.veomni_strategy as vs
    src = inspect.getsource(vs.VeOmniInferStrategy)
    uses_fallback = "from veomni.models import MODEL_CONFIG_REGISTRY" in src
    try:
        if uses_fallback:
            try:
                from veomni.models import MODEL_CONFIG_REGISTRY, MODELING_REGISTRY
                how = "veomni.models"
            except ImportError:
                from veomni.models.loader import MODEL_CONFIG_REGISTRY, MODELING_REGISTRY
                how = "veomni.models.loader (fallback)"
        else:
            from veomni.models.loader import MODEL_CONFIG_REGISTRY, MODELING_REGISTRY
            how = "veomni.models.loader"
        print(f"registry: OK via {how}; wan condition registered: {'wan_condition' in str(list(MODEL_CONFIG_REGISTRY.keys()) if hasattr(MODEL_CONFIG_REGISTRY,'keys') else MODEL_CONFIG_REGISTRY)}")
    except Exception as e:
        print(f"registry: FAIL {type(e).__name__}: {str(e)[:120]}")

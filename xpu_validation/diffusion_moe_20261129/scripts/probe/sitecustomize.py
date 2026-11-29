"""Read-only per-process probe for validation runs (memory peaks, MoE routing/expert stats, EP dispatch, load_states).

Active only when MEMPROBE_DIR is set; MOE_TRACE, EP_TRACE and LOADSTATES_TRACE enable the hooks. It never imports
torch itself and does not change any computation.
"""
import os
import sys
import threading
import time

_DIR = os.environ.get("MEMPROBE_DIR")


def _acc(torch):
    if hasattr(torch, "cuda") and torch.cuda.is_available():
        return "cuda", torch.cuda
    return "xpu", torch.xpu


_patched = False


def _patch_load_states():
    global _patched
    mod = sys.modules.get("roll.distributed.strategy.fsdp2_strategy")
    if _patched or mod is None or not hasattr(mod, "FSDP2StrategyBase"):
        return
    cls = mod.FSDP2StrategyBase
    orig = cls.load_states

    def traced(self, *args, **kwargs):
        import torch

        def mem():
            acc = _acc(torch)[1]
            return (acc.memory_allocated() / 2**30, acc.memory_reserved() / 2**30)

        before = mem()
        try:
            return orig(self, *args, **kwargs)
        finally:
            after = mem()
            with open(os.path.join(_DIR, f"load_states_{os.getpid()}.txt"), "a") as f:
                f.write(f"{time.strftime('%T')} pid {os.getpid()} cpu_offload={getattr(self, 'cpu_offload_enabled', None)} "
                        f"include={kwargs.get('include', args[0] if args else None)} allocated {before[0]:.2f}->{after[0]:.2f} GiB "
                        f"reserved {before[1]:.2f}->{after[1]:.2f} GiB peak_alloc {_acc(torch)[1].max_memory_allocated() / 2**30:.2f} GiB\n")

    cls.load_states = traced
    _patched = True


_ep_patched = False
_ep = {"dispatch": 0, "combine": 0, "tokens": None, "in_splits": [0, 0], "out_splits": [0, 0], "combine_bad": 0,
       "hist_sum_ok": 0, "params": [], "mesh": None, "local_experts": None}


def _ep_dump():
    import json

    with open(os.path.join(_DIR, f"ep_{os.getpid()}.json"), "w") as f:
        json.dump(_ep, f)


def _patch_ep():
    global _ep_patched
    mod = sys.modules.get("roll.distributed.strategy.fsdp2_strategy")
    if _ep_patched or mod is None or not hasattr(mod, "ExpertParallel"):
        return
    import torch
    import torch.distributed as dist

    orig_mesh = mod.create_device_mesh_with_ep

    def mesh_traced(*a, **k):
        dm, moe = orig_mesh(*a, **k)
        info = {"rank": dist.get_rank(), "fsdp_mesh": [dm.mesh.tolist(), list(dm.mesh_dim_names)]}
        if moe is not None:
            info["moe_mesh"] = [moe.mesh.tolist(), list(moe.mesh_dim_names)]
            info["ep_group_ranks"] = dist.get_process_group_ranks(moe["ep"].get_group())
        _ep["mesh"] = info
        _ep_dump()
        return dm, moe

    mod.create_device_mesh_with_ep = mesh_traced
    cls = mod.ExpertParallel
    o_part, o_disp, o_comb = cls._partition_fn, cls._token_dispatch, cls._token_combine

    def part(self, name, m, device_mesh):
        o_part(self, name, m, device_mesh)
        for pn, prm in m.named_parameters(recurse=False):
            loc = prm.to_local() if hasattr(prm, "to_local") else prm
            _ep["params"].append({"param": f"{name}.{pn}", "global": list(prm.shape), "local": list(loc.shape),
                                  "placements": str(getattr(prm, "placements", None)), "device": str(loc.device)})
        _ep_dump()

    def disp(self, m, inputs, device_mesh):
        out = o_disp(self, m, inputs, device_mesh)
        x, sel, top = inputs
        hist = torch.bincount(sel.view(-1), minlength=self.num_experts).tolist()
        _ep["tokens"] = [a + b for a, b in zip(_ep["tokens"] or [0] * len(hist), hist)]
        _ep["in_splits"] = [a + b for a, b in zip(_ep["in_splits"], self.input_splits)]
        _ep["out_splits"] = [a + b for a, b in zip(_ep["out_splits"], self.output_splits)]
        _ep["hist_sum_ok"] += int(sum(hist) == x.shape[0] * top.shape[-1] == sum(self.input_splits))
        _ep["local_experts"] = self.num_experts // device_mesh.shape[0]
        _ep["dispatch"] += 1
        if _ep["dispatch"] % 50 == 1:
            _ep_dump()
        return out

    def comb(self, m, routed_output, device_mesh):
        out = o_comb(self, m, routed_output, device_mesh)
        _ep["combine"] += 1
        _ep["combine_bad"] += int(tuple(out.shape) != (self.bs_slen, self.dim) or not torch.isfinite(out).all().item())
        if _ep["combine"] % 50 == 1:
            _ep_dump()
        return out

    cls._partition_fn, cls._token_dispatch, cls._token_combine = part, disp, comb
    import atexit

    atexit.register(_ep_dump)
    _ep_patched = True


_moe_patched = False
_moe = {"router_counts": {}, "logits0": None, "opt_steps": 0, "expert_grad": [], "expert_delta": [], "dense_grad": [], "nonfinite": 0}


def _moe_dump():
    import json

    with open(os.path.join(_DIR, f"moe_{os.getpid()}.json"), "w") as f:
        json.dump(_moe, f)


def _patch_moe():
    global _moe_patched
    if _moe_patched or "transformers.models.qwen3_moe.modeling_qwen3_moe" not in sys.modules:
        return
    import torch
    from torch.optim.optimizer import register_optimizer_step_post_hook, register_optimizer_step_pre_hook

    mm = sys.modules["transformers.models.qwen3_moe.modeling_qwen3_moe"]
    step = {"n": 0}

    def router_hook(mod, inp, out):
        idx = out[2]
        c = torch.bincount(idx.reshape(-1), minlength=mod.num_experts).tolist()
        key = str(step["n"])
        prev = _moe["router_counts"].get(key, [0] * len(c))
        _moe["router_counts"][key] = [a + b for a, b in zip(prev, c)]

    def global_hook(mod, inp, out):
        name = type(mod).__name__
        if name == "Qwen3MoeTopKRouter":
            router_hook(mod, inp, out)
        elif isinstance(mod, torch.nn.Linear) and getattr(mod, "out_features", 0) >= 32000 and _moe["logits0"] is None:
            o = out.detach().float()
            o = o.to_local() if hasattr(o, "to_local") else o
            _moe["logits0"] = {"grad": torch.is_grad_enabled(), "shape": list(o.shape), "mean": o.mean().item(),
                               "absmax": o.abs().max().item(), "first_row_head": o.reshape(-1, o.shape[-1])[0, :8].tolist()}
            _moe_dump()

    torch.nn.modules.module.register_module_forward_hook(global_hook)

    def local(t):
        return t.to_local() if hasattr(t, "to_local") else t

    snap = {}

    def pre(opt, args, kwargs):
        if step["n"] >= 5:
            return
        eg, dg = [], 0.0
        for g in opt.param_groups:
            for prm in g["params"]:
                if prm.grad is None:
                    continue
                gr = local(prm.grad).float()
                _moe["nonfinite"] += int((~torch.isfinite(gr)).sum().item())
                if gr.dim() == 3:
                    eg.append([round(x, 6) for x in gr.flatten(1).norm(dim=1).tolist()])
                    snap[id(prm)] = local(prm.data).float().clone()
                else:
                    dg += gr.norm().item() ** 2
        _moe["expert_grad"].append(eg)
        _moe["dense_grad"].append(dg ** 0.5)

    def post(opt, args, kwargs):
        if step["n"] < 5:
            ed = []
            for g in opt.param_groups:
                for prm in g["params"]:
                    if id(prm) in snap:
                        ed.append([round(x, 7) for x in (local(prm.data).float() - snap.pop(id(prm))).flatten(1).norm(dim=1).tolist()])
            _moe["expert_delta"].append(ed)
        step["n"] += 1
        _moe["opt_steps"] = step["n"]
        _moe_dump()

    register_optimizer_step_pre_hook(pre)
    register_optimizer_step_post_hook(post)
    _moe_patched = True


def _loop():
    path = os.path.join(_DIR, f"mem_{os.getpid()}.txt")
    while True:
        time.sleep(0.05 if ((os.environ.get("EP_TRACE") and not _ep_patched) or (os.environ.get("MOE_TRACE") and not _moe_patched)) else 3)
        if os.environ.get("MOE_TRACE"):
            try:
                _patch_moe()
            except Exception as e:
                with open(os.path.join(_DIR, f"moe_patch_error_{os.getpid()}.txt"), "w") as f:
                    f.write(repr(e))
        if os.environ.get("EP_TRACE"):
            try:
                _patch_ep()
            except Exception as e:
                with open(os.path.join(_DIR, f"ep_patch_error_{os.getpid()}.txt"), "w") as f:
                    f.write(repr(e))
        if os.environ.get("LOADSTATES_TRACE"):
            try:
                _patch_load_states()
            except Exception:
                pass
        torch = sys.modules.get("torch")
        try:
            if torch is None:
                continue
            name, acc = _acc(torch)
            if not acc.is_initialized():
                continue
            stats = [(d, acc.max_memory_allocated(d), acc.max_memory_reserved(d)) for d in range(acc.device_count())]
            d, a, r = max(stats, key=lambda x: x[2])
            line = (f"{os.getpid()} {name}{d} max_alloc_GiB={a / 2**30:.2f} "
                    f"max_reserved_GiB={r / 2**30:.2f} argv={' '.join(sys.argv)[:80]}\n")
            with open(path + ".tmp", "w") as f:
                f.write(line)
            os.replace(path + ".tmp", path)
        except Exception:
            pass


if _DIR:
    threading.Thread(target=_loop, daemon=True).start()

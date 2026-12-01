"""Report optimizer (Adam) state stored in ROLL FSDP2 DCP checkpoints.

usage: adam_state.py <checkpoint dir> [<other checkpoint dir>]
Finds every `dcp/` folder below each checkpoint (SFT: <ckpt>/dcp, RLVR: <ckpt>/<role>/dcp), prints the Adam step
values, the number of optimizer-state entries and the global exp_avg / exp_avg_sq norms; with two checkpoints it also
prints the relative difference of the moments for each role.
"""
import os
import sys
import tempfile
from pathlib import Path

import torch
from torch.distributed.checkpoint.format_utils import dcp_to_torch_save


def load(ckpt):
    out = {}
    for d in sorted(Path(ckpt).rglob("dcp")):
        if not (d / ".metadata").exists():
            continue
        role = str(d.parent.relative_to(ckpt)) or "."
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "s.pt")
            dcp_to_torch_save(str(d), path)
            sd = torch.load(path, weights_only=False)
        out[role] = sd.get("optimizer", {}).get("state", {})
    if not out:
        raise SystemExit(f"no dcp checkpoint below {ckpt}")
    return out


def summary(state):
    steps = sorted({float(v["step"]) for v in state.values() if "step" in v})
    norm = lambda key: sum((v[key].float() ** 2).sum().item() for v in state.values() if key in v) ** 0.5
    return steps, len(state), norm("exp_avg"), norm("exp_avg_sq")


a = load(sys.argv[1])
b = load(sys.argv[2]) if len(sys.argv) > 2 else None
for role, state in a.items():
    steps, n, m1, m2 = summary(state)
    print(f"{sys.argv[1]} [{role}]: Adam step {steps}, entries {n}, |exp_avg| {m1:.6g}, |exp_avg_sq| {m2:.6g}")
    if b is not None and role in b:
        other = b[role]
        s2, n2, _, _ = summary(other)
        rel = {}
        for key in ("exp_avg", "exp_avg_sq"):
            common = [i for i in state if i in other and key in state[i]]
            num = sum(((state[i][key].float() - other[i][key].float()) ** 2).sum().item() for i in common)
            den = sum((state[i][key].float() ** 2).sum().item() for i in common)
            rel[key] = (num / den) ** 0.5 if den else float("nan")
        print(f"  vs {sys.argv[2]} [{role}]: Adam step {s2}, entries {n2}; moments rel diff exp_avg {rel['exp_avg']:.4f}, "
              f"exp_avg_sq {rel['exp_avg_sq']:.4f}")

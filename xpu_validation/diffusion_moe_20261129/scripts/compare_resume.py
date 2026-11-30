"""Compare an uninterrupted run (A) with a run resumed from A's checkpoint-63 (B).

usage: RUNS=<runs dir> compare_resume.py <name> [final checkpoint step]; logs in $RUNS/r_<name>{A,B}/run.log,
checkpoints in $RUNS/<name>{A,B}/ckpt/<timestamp>/checkpoint-N (exactly one timestamp folder each).
"""
import glob
import os
import re
import sys

import torch
from safetensors.torch import load_file
from torch.distributed.checkpoint.format_utils import dcp_to_torch_save

W = os.environ["RUNS"]
n = sys.argv[1]
END = sys.argv[2] if len(sys.argv) > 2 else "126"


def one(pat):
    m = glob.glob(pat)
    if len(m) != 1:
        raise SystemExit(f"expected exactly one match for {pat}, found {m}")
    return m[0]


def losses(tag):
    log = re.sub(r"\x1b\[[0-9;]*m", "", open(f"{W}/{tag}/run.log", errors="replace").read())
    return dict((int(s), float(v)) for v, s in re.findall(r"loss=([0-9.]+), step=(\d+)/", log))


la, lb = losses(f"r_{n}A"), losses(f"r_{n}B")
first_b = min(lb)
print(f"{n}: resumed run first step {first_b}; loss A vs B at steps {first_b}-{first_b + 4}: "
      + ", ".join(f"{la[s]:.4f}/{lb[s]:.4f}" for s in range(first_b, first_b + 5)) + f"; final {la[max(la)]:.4f}/{lb[max(lb)]:.4f}")


def opt(ck):
    p = one(f"{ck}/dcp")
    out = f"/tmp/{abs(hash(p))}.pt"
    dcp_to_torch_save(p, out)
    return torch.load(out, weights_only=False)


a66, b66 = opt(one(f"{W}/{n}A/ckpt/*/checkpoint-66")), opt(one(f"{W}/{n}B/ckpt/*/checkpoint-66"))
sa, sb = a66["optimizer"]["state"], b66["optimizer"]["state"]
steps_a, steps_b = {float(v["step"]) for v in sa.values()}, {float(v["step"]) for v in sb.values()}
rel = {}
for key in ("exp_avg", "exp_avg_sq"):
    num = sum(((sa[i][key].float() - sb[i][key].float()) ** 2).sum().item() for i in sa)
    den = sum((sa[i][key].float() ** 2).sum().item() for i in sa)
    rel[key] = (num / den) ** 0.5
print(f"checkpoint-66: optimizer entries A {len(sa)} B {len(sb)}; Adam step A {sorted(steps_a)} B {sorted(steps_b)}; "
      f"scheduler last_epoch A {a66['scheduler']['last_epoch']} B {b66['scheduler']['last_epoch']}; "
      f"moments rel diff B vs A: exp_avg {rel['exp_avg']:.4f}, exp_avg_sq {rel['exp_avg_sq']:.4f}")
g = lambda pat: load_file(one(pat))
a63, a126, b126 = (g(f"{W}/{n}A/ckpt/*/checkpoint-63/model.safetensors"), g(f"{W}/{n}A/ckpt/*/checkpoint-{END}/model.safetensors"),
                   g(f"{W}/{n}B/ckpt/*/checkpoint-{END}/model.safetensors"))
d = lambda x, y, ks: sum(((x[k].float() - y[k].float()) ** 2).sum().item() for k in ks) ** 0.5
groups = {"experts": [k for k in a126 if ".experts." in k], "router": [k for k in a126 if k.endswith("mlp.gate.weight")]}
groups["dense"] = [k for k in a126 if k not in groups["experts"] and k not in groups["router"]]
print(f"step-{END} weights, ||B-A|| / ||A_END-A63||: " + "; ".join(f"{k} {d(b126, a126, v) / d(a126, a63, v):.4f}" for k, v in groups.items() if v)
      + f"; non-finite in B {sum((~torch.isfinite(t.float())).sum().item() for t in b126.values())}")

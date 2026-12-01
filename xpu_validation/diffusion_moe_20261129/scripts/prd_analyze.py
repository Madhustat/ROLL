"""Analyze a clean PR D case: A (uninterrupted) vs resumed variants (e.g. B0 main, B1 fix C only, B2 fix C + D).

usage: PRD_RUNS=<dir with <case><variant>/ckpt> PRD_LOGS=<dir with prd_<case><variant>/run.log> \
       prd_analyze.py <case> <checkpoint after resume> <final checkpoint> <variant> [<variant> ...]
(SFT cases: checkpoint-66 checkpoint-126; RLVR: use adam_state.py on checkpoint-3 instead, rollouts are sampled.)
"""
import glob
import os
import re
import sys
import tempfile

import torch
from safetensors.torch import load_file
from torch.distributed.checkpoint.format_utils import dcp_to_torch_save

P = os.environ["PRD_RUNS"]
LOGS = os.environ["PRD_LOGS"]
case, mid, end = sys.argv[1], sys.argv[2], sys.argv[3]
VARIANTS = sys.argv[4:]


def log(v):
    return re.sub(r"\x1b\[[0-9;]*m", "", open(f"{LOGS}/prd_{case}{v}/run.log", errors="replace").read())


def losses(v):
    return {int(s): float(x) for x, s in re.findall(r"loss=([0-9.]+), step=(\d+)/", log(v))}


def one(pat):
    m = glob.glob(pat)
    if len(m) != 1:
        raise SystemExit(f"expected one match for {pat}: {m}")
    return m[0]


def opt(v, ck):
    with tempfile.TemporaryDirectory() as t:
        dcp_to_torch_save(one(f"{P}/{case}{v}/ckpt/*/{ck}/dcp"), f"{t}/s.pt")
        return torch.load(f"{t}/s.pt", weights_only=False)


L = {v: losses(v) for v in ["A"] + VARIANTS}
first = min(L[VARIANTS[0]])
print(f"{case}: resumed runs start at step " + ", ".join(f"{min(L[v])} ({v})" for v in VARIANTS))
for v in VARIANTS:
    d = [abs(L[v][s] - L["A"][s]) for s in sorted(L[v]) if s in L["A"]]
    print(f"  loss {v} vs A: steps {first}-{first + 3}: " + ", ".join(f"{L['A'][s]:.4f}/{L[v][s]:.4f}" for s in range(first, first + 4))
          + f"; max |diff| over {len(d)} steps {max(d):.4f}; final {L['A'][max(L['A'])]:.4f}/{L[v][max(L[v])]:.4f}")
sa = opt("A", mid)
for v in VARIANTS:
    sv = opt(v, mid)
    oa, ob = sa["optimizer"]["state"], sv["optimizer"]["state"]
    steps = lambda o: sorted({float(x["step"]) for x in o.values()})
    rel = lambda k: (sum(((oa[i][k].float() - ob[i][k].float()) ** 2).sum().item() for i in oa)
                     / sum((oa[i][k].float() ** 2).sum().item() for i in oa)) ** 0.5
    print(f"  {mid} {v}: Adam step A {steps(oa)} vs {v} {steps(ob)}; scheduler last_epoch A {sa['scheduler']['last_epoch']} vs "
          f"{sv['scheduler']['last_epoch']}; moments rel diff exp_avg {rel('exp_avg'):.4f}, exp_avg_sq {rel('exp_avg_sq'):.4f}")
w = lambda v, ck: load_file(one(f"{P}/{case}{v}/ckpt/*/{ck}/model.safetensors"))
a0, a1 = w("A", "checkpoint-63"), w("A", end)
dist = lambda x, y: sum(((x[k].float() - y[k].float()) ** 2).sum().item() for k in a1) ** 0.5
upd = dist(a1, a0)
for v in VARIANTS:
    b1 = w(v, end)
    print(f"  {end} weights {v} vs A: ||B-A|| / ||A_end - A_63|| = {dist(b1, a1) / upd:.4f}; bit-identical tensors "
          f"{sum(torch.equal(a1[k], b1[k]) for k in a1)}/{len(a1)}")

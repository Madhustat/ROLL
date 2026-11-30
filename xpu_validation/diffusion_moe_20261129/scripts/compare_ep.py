"""Scratch: compare EP1 vs EP2 SFT runs (same weights, same batches) from logs and probe traces."""
"""Compare an EP1 and an EP2 SFT run (same weights, same batches) from run.log and the probe traces.

usage: RUNS=<runs dir> compare_ep.py <EP1 case> <EP2 case>   (each case dir holds run.log and memprobe/)
"""
import json
import os
import re
import sys
from pathlib import Path

W = Path(os.environ["RUNS"])


def load(tag):
    log = re.sub(r"\x1b\[[0-9;]*m", "", (W / tag / "run.log").read_text(errors="replace"))
    pid_rank = {pid: int(r) for r, pid in re.findall(r"\(SFTWorker\(sft_train-(\d)-G\d\) pid=(\d+)[,)]", log)}
    losses = [float(x) for x in re.findall(r"'sft_train/loss@sum': ([0-9.]+)", log)]
    gnorm = [float(x) for x in re.findall(r"'sft_train/grad_norm': ([0-9.]+)", log)]
    moe = {}
    for f in (W / tag / "memprobe").glob("moe_*.json"):
        pid = f.stem.split("_")[1]
        if pid in pid_rank:
            moe[pid_rank[pid]] = json.loads(f.read_text())
    ep = {}
    for f in (W / tag / "memprobe").glob("ep_*.json"):
        pid = f.stem.split("_")[1]
        if pid in pid_rank:
            ep[pid_rank[pid]] = json.loads(f.read_text())
    return dict(losses=losses, gnorm=gnorm, moe=moe, ep=ep, complete="pipeline complete!" in log)


a, b = load(sys.argv[1]), load(sys.argv[2])
print(f"complete: EP1 {a['complete']} EP2 {b['complete']}; steps logged {len(a['losses'])} / {len(b['losses'])}")
print("loss steps 0-9  EP1:", [round(x, 4) for x in a["losses"][:10]])
print("loss steps 0-9  EP2:", [round(x, 4) for x in b["losses"][:10]])
d = [abs(x - y) for x, y in zip(a["losses"], b["losses"])]
print(f"|loss EP1-EP2|: steps 0-4 max {max(d[:5]):.2e}; all 128 max {max(d):.3f}, mean {sum(d) / len(d):.4f}; final {a['losses'][-1]:.4f} / {b['losses'][-1]:.4f}")
g = [abs(x - y) / x for x, y in zip(a["gnorm"], b["gnorm"])]
print(f"grad norm rel diff steps 0-4: {[round(x, 5) for x in g[:5]]}; all-steps max {max(g):.4f}")
for r in (0, 1):
    la, lb = a["moe"][r]["logits0"], b["moe"][r]["logits0"]
    print(f"rank {r} step-0 logits: EP1 mean {la['mean']:.6f} absmax {la['absmax']:.4f} | EP2 mean {lb['mean']:.6f} absmax {lb['absmax']:.4f} | "
          f"first-row head max abs diff {max(abs(x - y) for x, y in zip(la['first_row_head'], lb['first_row_head'])):.2e}")
for r in (0, 1):
    ca, cb = a["moe"][r]["router_counts"], b["moe"][r]["router_counts"]
    same = sum(ca[k] == cb.get(k) for k in ca)
    ne = len(ca['0'])
    tot_a = [sum(c[i] for c in ca.values()) for i in range(ne)]
    print(f"rank {r} router counts per step identical EP1 vs EP2: {same}/{len(ca)} steps; step-0 EP1 {ca['0']}; total EP1 {tot_a}")
    print(f"        min/max expert share over run: {min(tot_a) / sum(tot_a) * ne:.2f}x / {max(tot_a) / sum(tot_a) * ne:.2f}x of uniform")
for r in (0, 1):
    ma, mb = a["moe"][r], b["moe"][r]
    rel = []
    for sa, sb in zip(ma["expert_grad"], mb["expert_grad"]):
        for pa, pb in zip(sa, sb):
            for x, y in zip(pa, pb):
                rel.append(abs(x - y) / max(x, 1e-12))
    dl = []
    for sa, sb in zip(ma["expert_delta"], mb["expert_delta"]):
        for pa, pb in zip(sa, sb):
            for x, y in zip(pa, pb):
                dl.append(abs(x - y) / max(x, 1e-12))
    dd = [abs(x - y) / x for x, y in zip(ma["dense_grad"], mb["dense_grad"])]
    print(f"rank {r}: expert grad-norm rel diff (5 steps x {len(ma['expert_grad'][0])} tensors x 8 local experts) median {sorted(rel)[len(rel) // 2]:.2e} max {max(rel):.2e}; "
          f"expert update rel diff median {sorted(dl)[len(dl) // 2]:.2e} max {max(dl):.2e}; dense grad rel diff {[round(x, 5) for x in dd]}; "
          f"non-finite grads EP1 {ma['nonfinite']} EP2 {mb['nonfinite']}; step-0 expert grad norms rank{r} EP2 tensor0 {mb['expert_grad'][0][0]}")
for r in (0, 1):
    e = b["ep"].get(r, {})
    m = e.get("mesh") or {}
    print(f"EP2 rank {r}: moe mesh {m.get('moe_mesh')} ep group {m.get('ep_group_ranks')}; local experts {e.get('local_experts')}; "
          f"dispatch {e.get('dispatch')} combine {e.get('combine')} bad {e.get('combine_bad')} count-checks ok {e.get('hist_sum_ok')}; "
          f"params {[(p['param'], p['global'], p['local'], p['placements']) for p in e.get('params', [])[:2]]}")

# dispatched tokens: what each rank sends must equal what the peer receives (no drop, no duplication)
if b["ep"]:
    s0, s1 = b["ep"][0], b["ep"][1]
    ok = s0["in_splits"][1] == s1["out_splits"][0] and s1["in_splits"][0] == s0["out_splits"][1]
    ok &= s0["in_splits"][0] == s0["out_splits"][0] and s1["in_splits"][1] == s1["out_splits"][1]
    print(f"EP2 all-to-all accounting consistent across ranks (no drop/duplication): {ok}; rank0 send {s0['in_splits']} recv {s0['out_splits']}; rank1 send {s1['in_splits']} recv {s1['out_splits']}")

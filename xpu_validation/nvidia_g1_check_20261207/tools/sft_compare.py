"""Compare two SFT run logs: per-step train loss and val loss. Usage: python sft_compare.py <run.log A> <run.log B>"""
import ast, re, sys


def parse(p):
    rows = []
    for line in open(p, errors="ignore"):
        m = re.search(r"\] metrics: (\{.*\})\s*$", line)
        if m:
            try:
                rows.append(ast.literal_eval(m.group(1)))
            except Exception:
                pass
    tr = [r for r in rows if any(k.startswith("sft_train/loss") for k in r)]
    lk = next((k for k in (tr[0] if tr else {}) if k.startswith("sft_train/loss")), None)
    return [r[lk] for r in tr], [r["sft_train/val_loss"] for r in rows if "sft_train/val_loss" in r]


(la, va), (lb, vb) = parse(sys.argv[1]), parse(sys.argv[2])
dl = max((abs(a - b) for a, b in zip(la, lb)), default=float("nan"))
dv = max((abs(a - b) for a, b in zip(va, vb)), default=float("nan"))
print(f"steps A={len(la)} B={len(lb)}  max train-loss diff={dl:.6f}  val evals A={len(va)} B={len(vb)}  max val diff={dv:.6f}")
print("identical train losses:", la == lb, " identical val losses:", va == vb)

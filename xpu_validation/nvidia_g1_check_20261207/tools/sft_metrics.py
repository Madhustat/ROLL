import ast, re, sys
for p in sys.argv[1:]:
    rows = []
    for l in open(p, errors="ignore"):
        m = re.search(r"\] metrics: (\{.*\})\s*$", l)
        if m:
            try: rows.append(ast.literal_eval(m.group(1)))
            except Exception: pass
    tr = [r for r in rows if any(k.startswith("sft_train/loss") for k in r)]
    va = [r["sft_train/val_loss"] for r in rows if "sft_train/val_loss" in r]
    lk = next((k for k in (tr[0] if tr else {}) if k.startswith("sft_train/loss")), None)
    tk = [k for k in (tr[0] if tr else {}) if k.startswith("time/") and "step" in k]
    print(p.split("/")[-2], "steps", len(tr), "loss", [round(r[lk], 4) for r in tr], "val", [round(v, 4) for v in va])
    for k in tk[:3]: print("   ", k, [round(r[k], 2) for r in tr])

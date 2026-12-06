"""Print per-step training evidence from a ROLL run.log (metrics_tag lines)."""
import json, re, sys
KEYS = ("samples_used", "final_mask_sum_eq_0", "critic/score/mean", "critic/score/std", "critic/advantages/max",
        "actor/pg_loss", "actor_train/grad_norm", "actor/approxkl", "actor/ratio_mean", "actor/train_infer_kl",
        "actor/train_infer_ratio_token_mean", "val_correct/all/mean", "critic/entropy/mean", "actor/entropy_loss")
for line in open(sys.argv[1], errors="replace"):
    line = re.sub(r"\x1b\[[0-9;]*m", "", line)
    if "metrics_tag" not in line:
        continue
    j = json.loads(line[line.index("{"):])
    m = j["metrics"]
    print("step", j["step"], {k.split("/")[-1] if k.count("/") > 1 else k: round(v, 5)
                              for k, v in m.items() if isinstance(v, (int, float)) and any(k.endswith(x) for x in KEYS)})

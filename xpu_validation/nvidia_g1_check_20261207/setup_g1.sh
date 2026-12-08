#!/bin/bash
# Usage: bash setup_g1.sh <ROLL clone on validation/nvidia-check-20261206> <WORK dir>
# Creates WORK/wt/main (upstream cbc9af84) and WORK/wt/main_G1 (cbc9af84 + 1ee1b188 only), with the same example configs in both,
# copies data/tools to WORK, builds the shrunk all-sparse MoE models and rewrites the XPU paths in the configs to WORK.
set -e
R=$(cd "$1" && pwd); WORK=$(mkdir -p "$2" && cd "$2" && pwd); B=$(git -C "$R" rev-parse HEAD)
KIT=$R/xpu_validation/nvidia_g1_check_20261207; OLDKIT=$R/xpu_validation/nvidia_check_20261206
XPU=/madhu_Roll/roll_xpu_fsdp2_moe_diff_20261204
git -C "$R" worktree add -q --detach "$WORK/wt/main" cbc9af84
git -C "$R" worktree add -q --detach "$WORK/wt/main_G1" cbc9af84
git -C "$WORK/wt/main_G1" -c user.name=kit -c user.email=kit@localhost cherry-pick 1ee1b188 >/dev/null
for d in main main_G1; do
  git -C "$R" archive $B examples/xpu_reduced_1204 | tar -x -C "$WORK/wt/$d"
  C=$WORK/wt/$d/examples/xpu_reduced_1204
  sed -e 's/ep_size: 2/ep_size: 1/' -e 's/moe_use_grouped_mm: false/moe_use_grouped_mm: true/' \
      -e 's#output/real_moe_sft_ep2#output/g1_dense_first_gmm_ep1#g' $C/real_moe_sft_ep2.yaml > $C/g1_dense_first_gmm_ep1.yaml
done
mkdir -p "$WORK/moe/data" "$WORK/moe/models" "$WORK/models_dl" "$WORK/tools" "$WORK/runs" "$WORK/cfg_src"
cp -r "$OLDKIT/data/." "$WORK/moe/data/"; cp "$KIT/data/"*.json "$WORK/moe/data/"
cp -r "$OLDKIT/tools/." "$WORK/tools/"; cp "$KIT/tools/"*.py "$WORK/tools/"
for m in Qwen/Qwen3.5-35B-A3B:Qwen3.5-35B-A3B-shrunk-4l-8e:4 Qwen/Qwen3-30B-A3B-Base:Qwen3-30B-A3B-Base-shrunk-2l-8e:2; do
  IFS=: read -r id out n <<< "$m"
  [ -f "$WORK/moe/models/$out/config.json" ] && continue
  hf download "$id" --include "*.json" --include "*.txt" --include "*.jinja" --exclude "*.safetensors*" --local-dir "$WORK/cfg_src/$out" >/dev/null
  python "$KIT/build_shrunk_moe.py" "$WORK/cfg_src/$out" "$WORK/moe/models/$out" "$n"
done
grep -rl "$XPU" "$WORK"/wt/*/examples | xargs -r sed -i "s#$XPU#$WORK#g"
echo "main_G1 vs main code diff: $(git -C "$WORK/wt/main_G1" diff --stat cbc9af84 -- roll | tail -1)"
git -C "$WORK/wt/main_G1" diff cbc9af84 --name-only -- roll tests
diff -r "$WORK/wt/main/examples/xpu_reduced_1204" "$WORK/wt/main_G1/examples/xpu_reduced_1204" >/dev/null && echo "configs identical on both sides"
echo "g1_dense_first_gmm_ep1 vs real_moe_sft_ep2:"; diff "$WORK/wt/main/examples/xpu_reduced_1204/real_moe_sft_ep2.yaml" "$WORK/wt/main/examples/xpu_reduced_1204/g1_dense_first_gmm_ep1.yaml" || true
echo "XPU paths left in configs: $(grep -rl "$XPU" "$WORK"/wt/*/examples | wc -l)"

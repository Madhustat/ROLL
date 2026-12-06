#!/bin/bash
# Usage: bash setup.sh <ROLL clone on validation/nvidia-check-20261206> <WORK dir>
# Creates WORK/wt/{fix,main,no_*}: fix = all fixes, main = upstream cbc9af84, no_* = one fix reverted (configs kept),
# adds examples/xpu_wan_ref (Wan configs) to every worktree, copies data/tools to WORK and rewrites the XPU paths in the example configs to WORK.
set -e
R=$(cd "$1" && pwd); WORK=$(mkdir -p "$2" && cd "$2" && pwd); B=$(git -C "$R" rev-parse HEAD)
KIT=$R/xpu_validation/nvidia_check_20261206; OLDKIT=$R/xpu_validation/fsdp2_moe_diffusion_20261204
XPU=/madhu_Roll/roll_xpu_fsdp2_moe_diff_20261204
git -C "$R" worktree add -q --detach "$WORK/wt/fix" $B
git -C "$R" worktree add -q --detach "$WORK/wt/main" cbc9af84
cp -r "$WORK/wt/fix/examples/xpu_reduced_1204" "$WORK/wt/fix/examples/xpu_qwen_image_2xpu" "$WORK/wt/main/examples/"
mk() {
  local name=$1; shift
  git -C "$R" worktree add -q --detach "$WORK/wt/$name" $B
  git -C "$WORK/wt/$name" revert --no-commit "$@"
  git -C "$WORK/wt/$name" checkout $B -- examples
  git -C "$WORK/wt/$name" -c user.name=kit -c user.email=kit@localhost commit -q -m "revert $*"
}
mk no_G1 1ee1b188
mk no_G8 7cb2bd17
mk no_cpu_transport 42bc42bc
mk no_veomni_init 57eb87da f8eb9eb8
mk no_veomni_gated_mlp 3e459903
mk no_wan_per_sample d84f743f
mk no_alloc_factory eac60954
mk no_omni031_port eac60954 64bcc27a
mkdir -p "$WORK/moe/data" "$WORK/models_dl" "$WORK/models" "$WORK/tools" "$WORK/runs"
cp -r "$KIT/data/." "$WORK/moe/data/"; cp -r "$KIT/tools/." "$WORK/tools/"
for d in "$WORK"/wt/*/; do  # Wan reference configs -> examples/xpu_wan_ref (no XPU attention ops on CUDA)
  mkdir -p "$d/examples/xpu_wan_ref"
  for f in "$OLDKIT"/reference_xpu_configs/*.yaml; do
    sed -e "s#__WORK__#$WORK#g" "$f" | awk '/^ *ops_implementation:/{n=match($0,/[^ ]/);skip=1;next} skip{m=match($0,/[^ ]/); if(m>n)next; skip=0} {print}' \
      > "$d/examples/xpu_wan_ref/$(basename $f)"
  done
done
grep -rl "$XPU" "$WORK"/wt/*/examples | xargs -r sed -i "s#$XPU#$WORK#g"
for d in "$WORK"/wt/*/; do
  printf '%-20s %s  code diff vs fix: %s\n' "$(basename $d)" "$(git -C $d log --format=%h -1)" \
    "$(git -C $d diff --shortstat $B -- roll tests)"
done
echo "XPU paths left in configs: $(grep -rl "$XPU" "$WORK"/wt/*/examples | wc -l)"

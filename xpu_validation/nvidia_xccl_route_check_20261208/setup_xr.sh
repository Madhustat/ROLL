#!/bin/bash
# Usage: bash setup_xr.sh <ROLL clone on validation/nvidia-xccl-route-20261208> <WORK dir>
# Creates WORK/wt/base and WORK/wt/xccl_route from HEAD. The only code difference: base has upstream cbc9af84's
# roll/pipeline/diffusion/tensor_transfer.py, xccl_route has this branch's. Adds the Wan configs as examples/xpu_wan_ref.
set -e
R=$(cd "$1" && pwd); WORK=$(mkdir -p "$2" && cd "$2" && pwd); B=$(git -C "$R" rev-parse HEAD)
OLDKIT=$R/xpu_validation/fsdp2_moe_diffusion_20261204; KIT12=$R/xpu_validation/nvidia_check_20261206
F=roll/pipeline/diffusion/tensor_transfer.py
git -C "$R" worktree add -q --detach "$WORK/wt/xccl_route" $B
git -C "$R" worktree add -q --detach "$WORK/wt/base" $B
git -C "$WORK/wt/base" checkout cbc9af84 -- $F
git -C "$WORK/wt/base" -c user.name=kit -c user.email=kit@localhost commit -q -m "base: upstream $F"
mkdir -p "$WORK/models" "$WORK/tools" "$WORK/runs" "$WORK/moe/data"
cp -r "$KIT12/tools/." "$WORK/tools/"; cp -r "$KIT12/data/." "$WORK/moe/data/"
for d in "$WORK"/wt/*/; do
  mkdir -p "$d/examples/xpu_wan_ref"
  for f in dmd_wan_2xpu ode_wan_2xpu ode_wan_2xpu_split; do
    sed -e "s#__WORK__#$WORK#g" "$OLDKIT/reference_xpu_configs/$f.yaml" | awk '/^ *ops_implementation:/{n=match($0,/[^ ]/);skip=1;next} skip{m=match($0,/[^ ]/); if(m>n)next; skip=0} {print}' \
      > "$d/examples/xpu_wan_ref/$f.yaml"
  done
done
echo "code diff xccl_route vs base:"; git -C "$WORK/wt/xccl_route" diff "$(git -C "$WORK/wt/base" rev-parse HEAD)" --stat -- roll tests | tail -2
git -C "$WORK/wt/xccl_route" diff "$(git -C "$WORK/wt/base" rev-parse HEAD)" -- roll
diff -r "$WORK/wt/base/examples/xpu_wan_ref" "$WORK/wt/xccl_route/examples/xpu_wan_ref" >/dev/null && echo "configs identical on both sides"

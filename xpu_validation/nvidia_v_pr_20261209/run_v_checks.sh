#!/usr/bin/env bash
# usage: run_v_checks.sh <roll worktree> <side: main|pr> <veomni dir from setup_veomni.sh> <out dir>
# The 3 Python checks run on CPU (GPUs hidden); pytest sees the GPUs.
R=$1 SIDE=$2 VD=$3 O=$4; K=$(cd "$(dirname "$0")" && pwd); mkdir -p $O; cd $O
for vo in v0.1.12 v0.1.14 main; do tag=${SIDE}_veomni-$vo; VO=$VD/$vo
  for s in real_init_check ops_check; do
    CUDA_VISIBLE_DEVICES= PYTHONPATH=$VO:$R timeout 600 python $K/$s.py > ${s}_$tag.log 2>&1; done
  CUDA_VISIBLE_DEVICES= PYTHONPATH=$VO:$R timeout 600 python $K/wan_forward_check.py $O/wan_$tag.pt > wan_forward_check_$tag.log 2>&1
  (cd $R && PYTHONPATH=$VO:$R timeout 1800 python -m pytest -q -p no:cacheprovider tests/distributed/strategy/test_veomni_strategy.py \
     tests/pipeline/test_dmd_pipeline.py tests/pipeline/test_ode_distillation.py) > pytest_$tag.log 2>&1
  echo "== $tag"; grep -hE "^(init  rank0|registry|forward_step|extract_features|ops):" real_init_check_$tag.log ops_check_$tag.log wan_forward_check_$tag.log | cut -c1-160
  tail -1 pytest_$tag.log
done

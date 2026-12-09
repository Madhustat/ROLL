#!/usr/bin/env bash
# usage: run_x1_nvidia.sh <roll_worktree> <tag>   Runs the 3 X1 checks on one side; output in $WORK/x1_out_<tag>/.
set -u; R=$1; TAG=$2; K=$(cd "$(dirname "$0")" && pwd); O=$WORK/x1_out_$TAG; mkdir -p $O
echo "ROLL $(git -C $R log --oneline -1)" > $O/meta.txt
( cd $R && PYTHONPATH=$R python -m pytest -q -p no:cacheprovider tests/pipeline/test_dmd_pipeline.py tests/pipeline/test_ode_distillation.py ) > $O/pytest.txt 2>&1
( cd $O && PYTHONPATH=$R python $K/x1_route_table.py ) > $O/route_table.txt 2>&1
( cd $O && PYTHONPATH=$R RAY_TMP=${RAY_TMPDIR:-/tmp/ray_x1_$USER} timeout 900 python $K/x1_transfer_check.py ) > $O/transfer.log 2>&1
rm -rf $R/output $O/output
echo "$TAG pytest: $(tail -1 $O/pytest.txt | sed 's/\x1b\[[0-9;]*m//g')"
echo "$TAG transfer: $(grep -a RESULT $O/transfer.log)"

#!/usr/bin/env bash
# usage: run_v_dmd.sh <roll worktree> <tag> <veomni dir, e.g. $VD/v0.1.14> <Wan2.1-T2V-1.3B-Diffusers path> <out dir>
# Starts and stops a private Ray head (port 6411, own temp dir). `ray stop` stops every Ray process of your user.
R=$1 TAG=$2 VO=$3 M=$4 O=$5; K=$(cd "$(dirname "$0")" && pwd); mkdir -p $O $R/examples/v_check
sed "s#WAN_MODEL_PATH#$M#" $K/dmd_wan_2gpu.yaml > $R/examples/v_check/dmd_wan_2gpu.yaml
RT=${RAY_TMPDIR:-/tmp/rv_$USER}; rm -rf $R/output
PYTHONPATH=$VO:$R python -c "import veomni, os; print('veomni used:', os.path.dirname(veomni.__file__))" > $O/dmd_$TAG.log 2>&1
ray start --head --port 6411 --num-gpus 2 --include-dashboard=false --disable-usage-stats --temp-dir $RT >/dev/null
(cd $R && RAY_ADDRESS=127.0.0.1:6411 PYTHONPATH=$VO:$R timeout 3600 python examples/start_dmd_pipeline.py \
   --config_path v_check --config_name dmd_wan_2gpu) >> $O/dmd_$TAG.log 2>&1; echo "rc=$?" >> $O/dmd_$TAG.log
ray stop >/dev/null 2>&1; rm -rf $R/output $R/examples/v_check
echo "== dmd_$TAG"; grep -m1 "veomni used" $O/dmd_$TAG.log; grep -oE "generator/loss = [0-9.e-]+" $O/dmd_$TAG.log | tr '\n' ' '; echo
grep -m1 -B1 -E "^[A-Za-z]*Error" $O/dmd_$TAG.log; grep -E "DMD pipeline complete|^rc=" $O/dmd_$TAG.log

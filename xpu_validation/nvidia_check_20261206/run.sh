#!/bin/bash
# Usage: bash run.sh <worktree name> <launcher> <config dir> <config name> <tag> [timeout s, default 3600]
# Runs one case from WORK/wt/<worktree>, logs to WORK/runs/<tag>/ (outputs go to WORK/output/<config name>), samples nvidia-smi memory every 5 s, cleans up after.
W=${WORK:?set WORK}; WT=$W/wt/$1; T=$W/runs/$5; LIM=${6:-3600}
mkdir -p $T; rm -rf $W/output/$4
git -C $WT log --format='%h %s' -1 > $T/meta.txt; echo "launcher=$2 config=$3/$4 timeout=$LIM" >> $T/meta.txt
( while sleep 5; do nvidia-smi --query-gpu=index,memory.used --format=csv,noheader,nounits | tr '\n' ' '; echo; done ) > $T/gpumem.txt &
S=$!; t0=$(date +%s)
( cd $WT && PYTHONPATH=$WT:$W/tools${EXTRA_PYTHONPATH:+:$EXTRA_PYTHONPATH} timeout $LIM python examples/$2 --config_path $3 --config_name $4 ) > $T/run.log 2>&1
rc=$?; kill $S 2>/dev/null; ray stop --force >/dev/null 2>&1; pkill -f "VLLM::EngineCore" 2>/dev/null; sleep 5
peak=$(awk '{for(i=1;i<=NF;i+=2){g=$i; sub(",","",g); v=$(i+1); if(v>p[g])p[g]=v}} END{for(g in p)printf "gpu%s:%sMiB ",g,p[g]}' $T/gpumem.txt)
echo "$(date '+%F %T') $5 wt=$1 rc=$rc secs=$(( $(date +%s)-t0 )) peak=[$peak] first_error=[$(grep -m1 -E 'Error|Traceback' $T/run.log | cut -c1-200)]" | tee -a $W/runs/results.log
rm -rf $W/output/$4/ckpt 2>/dev/null

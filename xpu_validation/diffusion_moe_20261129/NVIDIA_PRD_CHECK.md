# NVIDIA check: FSDP2 optimizer-state restore on resume (PR D) - complete instructions (2026-11-30)

## Goal
Confirm on 2 NVIDIA GPUs that, when ROLL resumes FSDP2 training from a checkpoint:
- upstream `main` and the candidate without PR D do **not** restore Adam optimizer state (step count and moments), and
- the candidate with PR D restores it.

Cases: dense FSDP2 SFT, MoE EP2 FSDP2 SFT, RLVR GRPO actor (FSDP2). Report numbers and log lines. Do not change ROLL
source, test expectations, configs (beyond the placeholder rendering below) or scripts. Do not commit, push or open PRs.

## Same code and tests as the XPU run (for a direct comparison)
- Code: `roll_cand` HEAD has exactly the `roll/` code of the XPU A/B2 tree (`73551fce`; later commits change only test
  files), and `roll_c_only` (`bf3294ce`) is the XPU B1 tree. B0 (`main`) is NVIDIA-only (main cannot run on XPU).
- Configs: `prd_configs/*.yaml` are the XPU configs with paths replaced by `__WORK__` / `__DATA__`; nothing else differs.
- Scripts: the same `prd_analyze.py` and `adam_state.py` produced the XPU numbers in section 6.
- Same models (tiny dense / tiny MoE built by the same script and seed; Qwen2.5-0.5B-Instruct), same data, same
  2-device layout. Expect identical behaviour (Adam step counts exactly; moments/weights within run-to-run noise).

## 0. Safety rules
- Use only a throwaway virtual environment (section 2). Do not modify existing Python environments, system Python,
  CUDA/NCCL/drivers, shared model caches, or tracked files in any checkout.
- Use exactly 2 GPUs that nobody else is using, the same pair for every run:
  `export CUDA_VISIBLE_DEVICES=<gpuX>,<gpuY>` (record the physical IDs/UUIDs). Every config uses 2 devices
  (`num_gpus_per_node: 2`; SFT `device_mapping: list(range(0,2))`; RLVR actor/reference on device 0, vLLM on device 1).
  Before every run: record the timestamp and `nvidia-smi`; confirm both GPUs are
  free and healthy. After every run: record `nvidia-smi`, confirm your own Ray/Python processes exited, and check
  `dmesg | grep -i xid` for new Xid errors.
- Stop only Ray processes you started (each run uses its own `RAY_TMPDIR`). Never use a global kill on a shared machine.
- One run at a time; a hard timeout per run (`timeout 3600`); keep every log.

## 1. Code under test
```bash
export WORK=/path/to/isolated/work            # all checkouts, models, data, runs live here
mkdir -p $WORK && cd $WORK
git clone https://github.com/alibaba/ROLL.git roll_main && git -C roll_main checkout 601c24422668167398de317ab48019e50faaf6ec
git clone -b validation/diffusion-moe-20261129 https://github.com/Madhustat/ROLL.git roll_cand
git -C roll_cand worktree add $WORK/roll_c_only bf3294ce
git -C roll_main rev-parse HEAD; git -C roll_cand rev-parse HEAD; git -C roll_c_only rev-parse HEAD
git -C roll_cand diff bf3294ce HEAD --stat -- roll     # must show only roll/distributed/strategy/fsdp2_strategy.py | 4
for d in roll_main roll_cand roll_c_only; do git -C $d status --short; done   # must be empty
```
| Variant | Tree | Meaning |
|---|---|---|
| A (uninterrupted reference) | `roll_cand` | no resume, so PR C / PR D do not apply |
| B0 (resume) | `roll_main` (`601c2442`) | upstream: SFT never loads the checkpoint (bug C) and FSDP2 drops Adam state (bug D); the RLVR actor loads the model, so only bug D applies |
| B1 (resume) | `roll_c_only` (`bf3294ce`) | fix C only |
| B2 (resume) | `roll_cand` HEAD | fix C + D |
Record the three exact commits in the report.

## 2. Environment
Use the ROLL CUDA image / environment you normally use for ROLL, with a throwaway venv on top:
```bash
python -m venv --system-site-packages $WORK/venv_prd && source $WORK/venv_prd/bin/activate
python -c "import torch, transformers, ray, vllm; print(torch.__version__, torch.version.cuda, torch.cuda.nccl.version(), transformers.__version__, ray.__version__, vllm.__version__)"
pip freeze > $WORK/pip_freeze.txt; pip check > $WORK/pip_check.txt 2>&1; nvidia-smi -L > $WORK/gpus.txt
```
Install nothing unless an import fails; if something must be installed, install only into `venv_prd` and record it.
If Ray workers do not see the venv packages, add the venv `site-packages` to `PYTHONPATH` and record that.

## 3. Assets (outside all checkouts)
```bash
export MODELS=$WORK/models DATA=$WORK/data ASSETS=$WORK/assets
mkdir -p $MODELS $DATA $ASSETS $WORK/moe/models $WORK/moe/data $WORK/runs $WORK/runs_prd
hf download Qwen/Qwen2.5-0.5B-Instruct --local-dir $MODELS/Qwen2.5-0.5B-Instruct
hf download Qwen/Qwen3-0.6B --local-dir $MODELS/Qwen3-0.6B
hf download sahil2801/CodeAlpaca-20k --repo-type dataset --local-dir $DATA/codealpaca
cp roll_main/data/math_deepmath_deal.jsonl $DATA/
K=$WORK/roll_cand/xpu_validation/diffusion_moe_20261129
cp $K/scripts/build_tiny_models_and_data.py $K/scripts/prd_analyze.py $K/scripts/adam_state.py $ASSETS/
python $ASSETS/build_tiny_models_and_data.py $WORK/moe $MODELS/Qwen3-0.6B $DATA/codealpaca/code_alpaca_20k.json
```
This writes `$WORK/moe/models/tiny-qwen3-dense-2l-256h`, `$WORK/moe/models/tiny-qwen3-moe-2l-256h-4e-top2` and
`$WORK/moe/data/code_alpaca_256.json`. The RLVR configs expect Qwen2.5-0.5B-Instruct at `$WORK/models/...` (as above).
Record snapshot revisions and SHA-256 of `code_alpaca_256.json`, the two generated `config.json` files and the scripts.

Render the 12 configs once (identical files for every tree):
```bash
mkdir -p $ASSETS/nv_prd
for f in $K/prd_configs/*.yaml; do sed -e "s#__WORK__#$WORK#g" -e "s#__DATA__#$DATA#g" $f > $ASSETS/nv_prd/$(basename $f); done
grep -l '__WORK__\|__DATA__' $ASSETS/nv_prd/*.yaml   # must print nothing
sha256sum $ASSETS/nv_prd/*.yaml > $WORK/rendered_yaml.sha256
```
No CUDA adaptation is needed (the configs contain no device-specific settings).

## 4. Run helper
```bash
run() {  # run <tree dir> <launcher> <config name>
  local tree=$1 launch=$2 cfg=$3 out=$WORK/runs/$3
  rm -rf $out && mkdir -p $out
  cp -r $ASSETS/nv_prd $tree/examples/nv_prd                       # temporary, untracked
  date -Is > $out/start; nvidia-smi > $out/nvidia_smi_before.txt
  ( cd $tree && PYTHONPATH=$tree RAY_TMPDIR=/tmp/ray_prd_$$ python - <<'PY' > $out/imports.txt
import inspect, roll, roll.distributed.strategy.fsdp2_strategy as f, roll.pipeline.sft.sft_worker as s
for m in (roll, f, s): print(m.__name__, inspect.getfile(m))
PY
    PYTHONPATH=$tree RAY_TMPDIR=/tmp/ray_prd_$$ timeout 3600 python examples/$launch --config_path nv_prd --config_name $cfg ) > $out/run.log 2>&1
  echo $? > $out/exit_code; date -Is > $out/end; nvidia-smi > $out/nvidia_smi_after.txt
  rm -rf $tree/examples/nv_prd $tree/output $tree/output_sft; git -C $tree status --short > $out/git_status_after.txt
}
```
Check `imports.txt` after every run: all `roll` modules must come from the tree that was run. A run counts only if
`exit_code` is 0, the log contains `pipeline complete`, and there is no traceback.

## 5. Procedure (repeat for case = dense, moe, rlvr)
| case | launcher | resume source | analysis |
|---|---|---|---|
| dense | `start_sft_pipeline.py` | `checkpoint-63` | `prd_analyze.py` |
| moe | `start_sft_pipeline.py` | `checkpoint-63` | `prd_analyze.py` |
| rlvr | `start_rlvr_pipeline.py` | `checkpoint-2` | `adam_state.py` |

```bash
case=dense; L=start_sft_pipeline.py; CK=checkpoint-63          # rlvr: L=start_rlvr_pipeline.py; CK=checkpoint-2
rm -rf $WORK/runs_prd/${case}A $WORK/runs_prd/${case}B0 $WORK/runs_prd/${case}B1 $WORK/runs_prd/${case}B2 $WORK/runs_prd/src_${case}B*
run $WORK/roll_cand $L prd_${case}A
ls -d $WORK/runs_prd/${case}A/ckpt/*/                          # must be exactly ONE timestamp folder
SRC=$(ls -d $WORK/runs_prd/${case}A/ckpt/*/)$CK               # record this exact path
cat $SRC/pipeline/worker_state_pipeline.json | python -c "import json,sys; print('step', json.load(sys.stdin)['step'])"   # 63 (sft) / 2 (rlvr)
find $SRC -name .metadata                                      # dcp metadata present
for b in B0 B1 B2; do mkdir -p $WORK/runs_prd/src_${case}$b && cp -a $SRC $WORK/runs_prd/src_${case}$b/; done
run $WORK/roll_main    $L prd_${case}B0
run $WORK/roll_c_only  $L prd_${case}B1
run $WORK/roll_cand    $L prd_${case}B2
```
Analysis:
```bash
# dense and moe
PRD_RUNS=$WORK/runs_prd PRD_LOGS=$WORK/runs python $ASSETS/prd_analyze.py $case checkpoint-66 checkpoint-126 B0 B1 B2
# rlvr
A3=$(ls -d $WORK/runs_prd/rlvrA/ckpt/*/)checkpoint-3
python $ASSETS/adam_state.py $(ls -d $WORK/runs_prd/rlvrA/ckpt/*/)checkpoint-2
for b in B0 B1 B2; do python $ASSETS/adam_state.py $A3 $(ls -d $WORK/runs_prd/rlvr$b/ckpt/*/)checkpoint-3; done
```
Notes: the SFT pipeline runs the whole epoch (128 steps) and saves every 3 steps; that is expected. If a resumed run
fails to start because it cannot find the resume folder, report it (do not edit the config).

## 6. Expected (XPU results 2026-11-30, for comparison; report your own numbers)
| Case | A | B1 (fix C only) | B2 (fix C + D) |
|---|---|---|---|
| dense SFT | Adam step 67 at checkpoint-66 | Adam step 3; moments rel diff exp_avg 0.73 / exp_avg_sq 0.96; final weights 0.19 of the update away | Adam step 67; moments 0.0000 / 0.0000; losses identical at steps 64-67; final weights 0.0008 |
| MoE EP2 SFT | 67 | 3; 0.75 / 0.96; 0.19 | 67; 0.0000 / 0.0000; final loss identical; 0.0016 |
| RLVR actor (GRPO, Qwen2.5-0.5B) | Adam step 12 at checkpoint-2, 16 at checkpoint-3 | 4 at checkpoint-3 | 16 at checkpoint-3 |
B0 (main): SFT also restarts from the base model (bug C), so its losses after resume start near the initial value;
RLVR B0 is expected to behave like B1 (Adam step 4 at checkpoint-3). For RLVR the moments after the resumed step are not
comparable (new sampled rollouts); the Adam step count is the evidence.

## 7. Report
Create `NVIDIA_PRD_RESULTS.md` with:
- the three commits, environment versions, GPU names/UUIDs, asset hashes, rendered-config hashes;
- per run: case, variant, tree, exact command, start/end time, exit code, completion marker, final step, imports check,
  nvidia-smi before/after, new Xid count, peak GPU memory if logged, any traceback;
- the analysis output for each case;
- a final table:

| Case | A Adam step | B0 (main) | B1 (C only) | B2 (C + D) | Bug D reproduced? | PR D fixes it? |
|---|---|---|---|---|---|---|

  and a side-by-side table with the XPU results of section 6:

| Case / variant | Metric | XPU | NVIDIA |
|---|---|---|---|
| dense B1 / B2 | Adam step at checkpoint-66; moments rel diff; final-weight distance | 3 / 67; 0.73,0.96 / 0,0; 0.19 / 0.0008 | |
| moe B1 / B2 | same | 3 / 67; 0.75,0.96 / 0,0; 0.19 / 0.0016 | |
| rlvr B1 / B2 | Adam step at checkpoint-3 (A = 16) | 4 / 16 | |

- one conclusion line for PR D, and any deviation from these instructions.

## 8. Cleanup
Stop only your own Ray processes; remove the temporary `examples/nv_prd` folders (the helper does it); confirm
`git status --short` is empty in all three trees; keep `$WORK/runs`, `$WORK/runs_prd` (or delete checkpoints if disk
space requires, after the analysis) and the venv only if the machine owner allows.

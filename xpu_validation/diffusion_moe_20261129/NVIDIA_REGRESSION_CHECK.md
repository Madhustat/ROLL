# NVIDIA no-regression check: diffusion and FSDP2 MoE changes (validation branch, 2026-11-29)

Compare upstream `main` with the validation branch on 2 NVIDIA GPUs. Report numbers and log lines; do not fix
anything, do not edit ROLL source.

| Side | Repository | Ref |
|---|---|---|
| baseline | `https://github.com/alibaba/ROLL.git` | `main` @ `601c2442` |
| candidate | `https://github.com/Madhustat/ROLL.git` | `validation/diffusion-moe-20261129` |

The candidate is `main` + the open XPU PRs (#524, #526, #527, #530) + the async partial-rollout fix + these changes:

| Commit subject | File | What to look for on NVIDIA |
|---|---|---|
| fix(diffusion): fall back to CPU transport when tensor IPC is unavailable | `roll/pipeline/diffusion/tensor_transfer.py` | nothing changes: CUDA has tensor IPC |
| fix(veomni): support the VeOmni 0.1.14 parallel-state initializer | `roll/distributed/strategy/veomni_strategy.py` | works with VeOmni 0.1.12 and current VeOmni |
| fix(diffusion): pass per-sample inputs to the VeOmni Wan forward | `roll/pipeline/diffusion/models/wan/wan_adapter.py` | same DMD results with VeOmni 0.1.12 |
| fix(sft): load the model checkpoint when resuming | `roll/pipeline/sft/sft_worker.py` | resumed SFT continues from the checkpoint |
| fix(fsdp2): restore optimizer state on DCP load | `roll/distributed/strategy/fsdp2_strategy.py` | resumed run restores Adam state |
| test(veomni): patch init_parallel_state even when VeOmni no longer defines it | `tests/distributed/strategy/test_veomni_strategy.py` | test passes on both VeOmni versions |
| test: 2-GPU diffusion and MoE validation configs | `examples/xpu_diffusion_2xpu/`, `examples/xpu_moe_2xpu/`, this folder | configs and scripts for this check |

## 0. Environment
- Do not modify the existing NVIDIA environment. Create throwaway venvs (copy of the ROLL CUDA environment, or a new
  venv with ROLL's CUDA stack) and install only into them; remove them afterwards if the machine owner requires it.
- venv `old`: `requirements_diffusion.txt` from the candidate checkout, with `veomni==0.1.12` (skip `ml_tracker`, not
  on PyPI; tracker tensorboard). venv `new`: same, but VeOmni from
  `git+https://github.com/ByteDance-Seed/VeOmni.git@438772d727629b5381210de838862ec6193c1162` (no `gpu` extra unless
  your CUDA stack matches it).
- Record per venv: Python, torch, CUDA, NCCL (`torch.cuda.nccl.version()`), GPU model, transformers, diffusers,
  veomni; save `pip freeze` and `pip check`.
- Before every run: stop only your own Ray (own `--temp-dir`), check both GPUs are free (`nvidia-smi`), delete the
  previous `output/`. One run at a time. Keep every `run.log`.

## 1. Setup
```bash
export WORK=/path/to/work   # models, data, runs
git clone https://github.com/alibaba/ROLL.git $WORK/roll_main && git -C $WORK/roll_main checkout 601c2442
git clone -b validation/diffusion-moe-20261129 https://github.com/Madhustat/ROLL.git $WORK/roll_val
K=$WORK/roll_val/xpu_validation/diffusion_moe_20261129
mkdir -p $WORK/models $WORK/moe/models $WORK/moe/data $WORK/runs
hf download Wan-AI/Wan2.1-T2V-1.3B-Diffusers --local-dir $WORK/models/Wan2.1-T2V-1.3B-Diffusers
hf download Qwen/Qwen3-0.6B --local-dir $WORK/models/Qwen3-0.6B
hf download sahil2801/CodeAlpaca-20k --repo-type dataset --local-dir $WORK/moe/data/codealpaca
hf download Jackmin108/debug-moe-0.5B --local-dir $WORK/moe/models/debug-moe-0.5B
python $K/scripts/build_tiny_models_and_data.py $WORK/moe $WORK/models/Qwen3-0.6B $WORK/moe/data/codealpaca/code_alpaca_20k.json
python $K/scripts/prepare_public_moe.py $WORK/moe/models/debug-moe-0.5B $WORK/moe/models
```
Configs: copy `examples/xpu_diffusion_2xpu/` and `examples/xpu_moe_2xpu/` from `roll_val` into `roll_main/examples/`
too, then in both checkouts `sed -i "s#__WORK__#$WORK#g" examples/xpu_*_2xpu/*.yaml`. Wan model path in the DMD/ODE
configs: `__WORK__/models/Wan2.1-T2V-1.3B-Diffusers` (adjust if different).
CUDA adaptation of the DMD/ODE configs (both checkouts): delete every `ops_implementation:` block (two lines each; they
select the XPU Hub FlashAttention build); keep upstream `attn_implementation: fa2`. Nothing else changes.
Launch from the checkout root, e.g. `python examples/start_dmd_pipeline.py --config_path xpu_diffusion_2xpu --config_name dmd_wan_2xpu`
and `python examples/start_sft_pipeline.py --config_path xpu_moe_2xpu --config_name sft_moe_ep2`.

## 2. Checks (run each on main and on the candidate unless noted)
| # | What | venv | Expected main | Expected candidate |
|---|---|---|---|---|
| 1 | `pytest -q tests/distributed/strategy/test_veomni_strategy.py tests/pipeline/test_dmd_pipeline.py` | old | pass | pass (XPU: 21 passed) |
| 2 | same tests | new | 1 failure in `test_async_ulysses_is_passed_to_parallel_state` | pass |
| 3 | `PYTHONPATH=$PWD python $K/scripts/tensor_transfer_validation.py` | old | route rows all `-> direct`; collective cuda:0 -> cuda:1 104/104 exact; IPC cuda:0 -> cuda:0 104/104 exact; backend nccl | identical |
| 4 | DMD colocated `dmd_wan_2xpu` (6 steps) | old | `DMD pipeline complete!`; every pair `2 CUDA IPC routes and 0 NCCL routes`; no `direct GPU tensor transfer is unavailable` | identical routes; step losses within run-to-run noise |
| 5 | DMD separated `dmd_wan_2xpu_separated` (6 steps) | old | every pair `0 CUDA IPC routes and 1 NCCL routes`; no fallback warning (report if `mixed_precision: false` is needed; XPU needed it for single-rank VeOmni roles) | identical |
| 6 | DMD colocated, 6 steps | new | fails with `AttributeError ... init_parallel_state` | passes |
| 7 | SFT dense control `sft_dense_control` (128 steps) | old | complete | same loss curve within noise |
| 8 | SFT MoE `sft_moe_ep1` and `sft_moe_ep2` (128 steps each) | old | complete | same; EP1 vs EP2 step-0 loss identical (XPU: 12.1090) |
| 9 | Resume pair, dense: run `dense_ckptA`, copy `$(ls -d $WORK/runs/denseA/ckpt/*)/checkpoint-63` to `$WORK/runs/dense_resume_src/run/`, run `dense_ckptB`, then `WORK=$WORK python $K/scripts/compare_resume.py dense` | old | bug: resumed step-64 loss far from the uninterrupted value (near the initial ~11.9); Adam step at checkpoint-66 not 67 | step-64 loss identical; Adam step 67 / 67; moments equal; weights ~0 of the update apart (XPU: 0.0007) |
| 10 | Resume pair, MoE EP2: `sft_moe_ep2_ckptA` / `_ckptB` (copy checkpoint-63 to `$WORK/runs/moe_resume_src/run/`) | old | same bug | as #9 |
| 11 | Public-structure MoE EP1 vs EP2 `sft_pubmoeX_ep1` / `sft_pubmoeX_ep2` | old | complete | complete; losses EP1 vs EP2 steps 0-4 within ~2e-3 (XPU) |
Note for #9/#10: configs `*_ckptA/B.yaml` write to `__WORK__/runs/<name>{A,B}`; delete those folders before a rerun.
Also confirm in the candidate logs that no XPU code path runs (no `xpu`, `ZE_AFFINITY_MASK` or `xccl` in the logs).

## 3. Report
Per run: side (main/candidate), commit, venv, command, pass/fail, the expected log lines above, step lines, peak memory,
tracebacks. Summarize as a table with one row per check.

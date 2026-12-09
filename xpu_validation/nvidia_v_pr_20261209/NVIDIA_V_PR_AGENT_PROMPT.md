# Task: NVIDIA check for one ROLL PR (VeOmni API compatibility, "V")

You are on an NVIDIA machine with at least 2 free GPUs. Compare **upstream ROLL main** with **this PR** on two VeOmni
releases and return one short report (format at the end).

## The change
- PR branch: `Madhustat/ROLL` `fix/veomni-latest-api-compat`, head `6ca9d979`. Base: upstream main `cbc9af84`.
- 3 files, +21/-13: `roll/distributed/strategy/veomni_strategy.py`, `roll/pipeline/diffusion/models/wan/wan_adapter.py`,
  `tests/distributed/strategy/test_veomni_strategy.py` (one word: `raising=False`).
- ROLL requires `veomni>=0.1.11`; the latest release, 0.1.14, renamed or moved four APIs that ROLL main uses:

| ROLL main uses | VeOmni 0.1.14 | PR |
|---|---|---|
| `parallel_state.init_parallel_state` | renamed `_init_parallel_state` (since 0.1.13) | uses whichever exists |
| `veomni.models.loader.MODEL_CONFIG_REGISTRY` / `MODELING_REGISTRY` | moved to `veomni.models` | tries `veomni.models`, falls back |
| `OpsImplementationConfig(swiglu_mlp_implementation=...)` | renamed `gated_mlp_implementation` | passes the new key when it exists |
| Wan forward with a batched tensor | a non-list tensor is one sample | passes one list entry per sample |

- **Questions:** (1) On VeOmni 0.1.12, does the PR change anything on NVIDIA? Expected: no. (2) On VeOmni 0.1.14, does
  main fail and the PR work? Expected: yes.

## Hard rules
- Do not edit any ROLL or VeOmni source file. Do not push anything; do not open issues or PRs.
- Both sides use the same environment and GPUs; only the ROLL worktree (`main` vs `pr`) and the VeOmni tree change.
- VeOmni is used from source trees via `PYTHONPATH` (nothing installed). If your environment already has `veomni`
  installed, that is fine: `PYTHONPATH` comes first; every log prints the VeOmni path that was used.
- Before each GPU run, check with `nvidia-smi` that 2 GPUs are free and export `CUDA_VISIBLE_DEVICES` with them. Use a
  private `RAY_TMPDIR`. `run_v_dmd.sh` runs `ray stop`, which stops every Ray process of **your** user: do not run it
  while you have other Ray jobs. Never stop other users' processes.
- If something fails, record the first error line and the first traceback (file:line), then move on. Do not fix it.

## 1. Setup
Any working ROLL CUDA environment with the diffusion requirements (torch CUDA, ray, pytest, diffusers, flash-attn) is
fine. The venv from the 2026-12-06 / 12-08 checks works.

```bash
export WORK=<disk with >= 30 GB free>/nv_v_pr && mkdir -p $WORK && cd $WORK
git clone -b validation/nvidia-v-pr-20261209 https://github.com/Madhustat/ROLL.git ROLL
git -C ROLL worktree add $WORK/main cbc9af84
git -C ROLL worktree add $WORK/pr   6ca9d979
git -C ROLL diff --stat cbc9af84 6ca9d979      # must be: 3 files changed, 21 insertions(+), 13 deletions(-)
KIT=$WORK/ROLL/xpu_validation/nvidia_v_pr_20261209
bash $KIT/setup_veomni.sh $WORK/veomni      # PyPI wheels 0.1.12 + 0.1.14, VeOmni main 77da9cf8 (12-04)
hf download Wan-AI/Wan2.1-T2V-1.3B-Diffusers --local-dir $WORK/models/Wan2.1-T2V-1.3B-Diffusers   # if not present
export RAY_TMPDIR=/tmp/rv_$USER
```

## 2. Checks without a model (both sides)
```bash
bash $KIT/run_v_checks.sh $WORK/main main $WORK/veomni $WORK/out
bash $KIT/run_v_checks.sh $WORK/pr   pr   $WORK/veomni $WORK/out
python $KIT/compare_wan.py $WORK/out
```
For each side and each VeOmni tree (0.1.12, 0.1.14, main) this runs:
1. `real_init_check.py`: ROLL's real `_initialize_veomni_parallel_state` (2 gloo ranks, Ulysses 2) and the registry import
   (CPU).
2. `ops_check.py`: ROLL's real `VeOmniInferStrategy._build_diffusion_model` up to the model build; reports whether
   `OpsImplementationConfig` accepts the ops keys (CPU).
3. `wan_forward_check.py`: ROLL's `WanDiffusionAdapter` on VeOmni's real Wan forward with a tiny seeded model, compared
   with a per-sample diffusers reference (CPU).
4. pytest: `tests/distributed/strategy/test_veomni_strategy.py`, `tests/pipeline/test_dmd_pipeline.py`,
   `tests/pipeline/test_ode_distillation.py` (GPUs visible).

`compare_wan.py` compares the PR's Wan outputs on every VeOmni tree with ROLL main on 0.1.12.

## 3. Wan DMD end to end (2 GPUs colocated, 6 steps, `fa2`, Ulysses 2)
```bash
M=$WORK/models/Wan2.1-T2V-1.3B-Diffusers
bash $KIT/run_v_dmd.sh $WORK/main main_0112 $WORK/veomni/v0.1.12 $M $WORK/out
bash $KIT/run_v_dmd.sh $WORK/pr   pr_0112   $WORK/veomni/v0.1.12 $M $WORK/out
bash $KIT/run_v_dmd.sh $WORK/main main_0114 $WORK/veomni/v0.1.14 $M $WORK/out
bash $KIT/run_v_dmd.sh $WORK/pr   pr_0114   $WORK/veomni/v0.1.14 $M $WORK/out
```
The config is `dmd_wan_2gpu.yaml` (a 2-GPU reduction of `examples/cicd_pipelines/dmd_wan2_1.yaml`).

## 4. Expected results
| Check | main, 0.1.12 | pr, 0.1.12 | main, 0.1.14 / VeOmni main | pr, 0.1.14 / VeOmni main |
|---|---|---|---|---|
| init | OK | OK | `AttributeError ... init_parallel_state` | OK |
| registry | OK | OK | `ImportError ... MODEL_CONFIG_REGISTRY` | OK |
| ops | OK | OK | `TypeError ... swiglu_mlp_implementation` | OK (`gated_mlp_implementation`) |
| Wan forward | OK | OK, bit-identical to main 0.1.12 | `ValueError: too many values to unpack` | OK, bit-identical to main 0.1.12 |
| pytest | all pass | all pass | 1 failure: `test_async_ulysses_is_passed_to_parallel_state` | all pass |
| DMD 6 steps | `DMD pipeline complete!` | complete | fails at VeOmni strategy init | complete |

On XPU (CPU checks with GPUs hidden), one more test, `test_dmd_checkpoint_roundtrip_restores_training_and_rng_state`,
failed on every side with `No XPU devices are available`; on NVIDIA with GPUs visible it is expected to pass.

## 5. Report (one markdown file)
1. Environment: python, torch, CUDA, NCCL, GPU model and memory, ray, transformers, diffusers, flash-attn; the VeOmni
   path printed in each log.
2. `git diff --stat` output.
3. One table like section 4 with the measured result per cell; say **as expected** or **differs** (quote it).
4. `compare_wan.py` output.
5. For the four DMD runs: `rc`, `DMD pipeline complete!` yes/no, the `generator/loss` values, peak GPU memory if
   available, first error + traceback for failures.
6. Anything unexpected, quoted from the logs.

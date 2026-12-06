# Task: check ROLL fixes on NVIDIA. Prove the generic bugs, check regressions, answer the open questions

You are on an NVIDIA machine with at least 2 free GPUs. The fixes below were found and tested on Intel XPU (2x 32 GB). Run
the cases below and return one report (format at the end). XPU results to compare against are in
`STUDY_XPU_REAL_MODEL_VALIDATION_20261206.md` in this folder.

## Hard rules
- Do not edit any ROLL or VeOmni source file. Code differences come only from the worktrees that `setup.sh` creates.
- Do not push anything, anywhere. Do not open issues or PRs.
- In an A/B pair, use the same config file, seed, GPUs and environment on both sides. Change only the worktree. If you must
  change a config (paths, `device_mapping`, `gpu_memory_utilization`, resolution), make the same change on both sides and
  record it.
- Use 2 GPUs, one run at a time. Before every run, check with `nvidia-smi` that both GPUs are free, and export
  `CUDA_VISIBLE_DEVICES` to them. Use your own Ray temp dir (`export RAY_TMPDIR=$WORK/ray`). Never stop other users' processes.
- Do not set any `CCL_*` variables. They are Intel-only.
- A run passes only if all of these hold. rc=0 alone is not a pass:
  - training-step metrics appear for every planned step
  - `samples_used > 0` where the pipeline logs it
  - `grad_norm > 0` (unless the case says otherwise)
  - the evidence the case asks for
- If a case fails, record the first error line and the first traceback (file:line), then move on. Do not try to fix it.
- Install packages only into the new venvs below.

## 1. Setup
```bash
export WORK=<a disk with >= 200 GB free>/nv_fixcheck_20261206 && mkdir -p $WORK && cd $WORK
git clone -b validation/nvidia-check-20261206 https://github.com/Madhustat/ROLL.git ROLL
git -C ROLL fetch https://github.com/alibaba/ROLL.git cbc9af84   # only if `git -C ROLL cat-file -t cbc9af84` fails
KIT=$WORK/ROLL/xpu_validation/nvidia_check_20261206
bash $KIT/setup.sh $WORK/ROLL $WORK
```
`setup.sh` prints one line per worktree and its code diff against `fix`. Expected:
- `fix`: empty diff
- `main`: about 28 files
- every `no_*`: only the files of its own fix

The last line must say `XPU paths left in configs: 0`. Put the whole output in the report.

| Worktree | Code | Fix being tested | Class |
|---|---|---|---|
| `fix` | all fixes (HEAD) | - | - |
| `main` | upstream `alibaba/ROLL` `cbc9af84` | - | baseline |
| `no_G1` | revert 1ee1b188 | MoE expert-parallel/grouped_mm reads `layers[0].mlp.experts`; fix uses the first layer that has experts | generic bug |
| `no_G8` | revert 7cb2bd17 | FSDP2 with tied embedding/lm_head and `wrap_embeddings`/`wrap_lm_output: true`; fix leaves both to the root wrap | generic bug |
| `no_veomni_init` | revert f8eb9eb8 + 57eb87da | current VeOmni renamed `init_parallel_state` and moved the model registries | generic (library API) |
| `no_veomni_gated_mlp` | revert 3e459903 | current VeOmni renamed `swiglu_mlp_implementation` to `gated_mlp_implementation` | generic (library API) |
| `no_wan_per_sample` | revert d84f743f | current VeOmni Wan forward expects one list entry per sample | generic (library API) |
| `no_cpu_transport` | revert 42bc42bc | CPU transport when the device has no tensor IPC | Intel-only: must change nothing on CUDA |
| `no_alloc_factory` | revert eac60954 | vllm_omni sleep-mode allocator via vLLM's platform factory | Intel-only: must change nothing on CUDA |
| `no_omni031_port` | revert eac60954 + 64bcc27a | vllm_omni 0.31 / diffusers 0.43 / Pillow 13 port | generic (library API) |

**Models.** Download each with `hf download <id> --local-dir <dir>`. Download the weights, not only the configs.

| Model | Directory |
|---|---|
| `PrimeIntellect/qwen3-moe-tiny` | `$WORK/models_dl/qwen3-moe-tiny` |
| `Qwen/Qwen2.5-0.5B-Instruct` | `$WORK/models_dl/Qwen2.5-0.5B-Instruct` |
| `Qwen/Qwen-Image` (54 GB) | `$WORK/models_dl/Qwen-Image` |
| `Qwen/Qwen3-VL-8B-Instruct` | `$WORK/models_dl/Qwen3-VL-8B-Instruct` |
| `Wan-AI/Wan2.1-T2V-1.3B-Diffusers` | `$WORK/models/Wan2.1-T2V-1.3B-Diffusers` |

Shrunk Qwen-Image, used by the wiring cases:
```bash
python $WORK/tools/make_shrunk_qwen_image.py --src_image $WORK/models_dl/Qwen-Image --src_judge $WORK/models_dl/Qwen3-VL-8B-Instruct \
  --dst_image $WORK/models_dl/Qwen-Image-shrunk-2l --dst_judge $WORK/models_dl/Qwen3-VL-8B-shrunk-2l
```

**venv A (MoE + Wan).**
- Packages: torch (CUDA), vLLM 0.31.x, transformers 5.17.0, diffusers 0.43.0, flash-attn 2.
- `pip install -r $WORK/ROLL/requirements_diffusion.txt`, plus ROLL's CUDA requirements. Skip `ml_tracker`.
- VeOmni:
  ```bash
  bash $WORK/ROLL/xpu_validation/fsdp2_moe_diffusion_20261204/build_veomni_combined.sh $WORK/VeOmni
  pip install -e $WORK/VeOmni --no-deps
  ```
  The script's last line must print tree `7e3589709fc439e40755f400c2d12fa238a5f19e`.
- Do **not** `pip install -e` ROLL. `run.sh` puts the worktree first on `PYTHONPATH`.

**venv B (Qwen-Image).** Clone venv A, then add `vllm-omni==0.31.0rc1` and `peft==0.18.1`. Also add the packages in
`$KIT/xpu_pip_overlay_omni031_port.txt` that are not device-specific: skip torch/xpu/oneccl/intel and vllm, and keep the
venv A versions of those. `$KIT/xpu_pip_freeze_venv_full.txt` has the XPU base versions.

Check that the code comes from the worktree:
```bash
cd $WORK/wt/no_G1 && PYTHONPATH=$PWD python -c "import roll; print(roll.__file__)"
```
It must print a path inside `wt/no_G1`. Record python, torch, CUDA, NCCL, the GPU model and its memory, and the versions of vllm,
vllm-omni, transformers, diffusers and veomni. Save `pip freeze` for each venv.

**Running a case.** Activate the venv, export `WORK` and `CUDA_VISIBLE_DEVICES`, then:
```bash
bash $KIT/run.sh <worktree> <launcher> <config dir> <config name> <tag> [timeout_s]
# example
bash $KIT/run.sh no_G1 start_rlvr_pipeline.py xpu_reduced_1204 real_moe_rlvr_ep2 P1-G1-base
```
`run.sh` writes `runs/<tag>/run.log`, `meta.txt` (the commit that ran) and `gpumem.txt`, and appends one line to
`runs/results.log`. Read per-step metrics with `python $WORK/tools/step_metrics.py $WORK/runs/<tag>/run.log`. If that prints
nothing for a pipeline, grep the log for the metric names.

Config dirs: `xpu_reduced_1204` (MoE, 0.5B), `xpu_qwen_image_2xpu` (Qwen-Image), `xpu_wan_ref` (Wan; `dmd_wan_2xpu`,
`ode_wan_2xpu`, `ode_wan_2xpu_split`).

## 2. Cases, in priority order
Run Part 1 first, then Part 2, then Part 3. If time runs out, report what you have.

### Part 1: generic bugs. The base must fail, `fix` must pass
| Tag | venv | Base / fix | Launcher, dir, config, timeout | Expected on base | `fix` must show |
|---|---|---|---|---|---|
| P1-G1 | A | `no_G1` / `fix`, then `main` | `start_rlvr_pipeline.py xpu_reduced_1204 real_moe_rlvr_ep2` | `AttributeError: 'Qwen3MoeMLP' object has no attribute 'experts'` (measured on XPU) | 8/8 steps, grad_norm ~2.8-3.3, train_infer_kl ~1e-4. **Per-step GPU memory flat** (XPU 24 GB); report any growth |
| P1-G8 | A | `no_G8` / `fix` | `start_agentic_pipeline.py xpu_reduced_1204 dense05_agentic_wrap` | `... shared with a parameter already managed by another FSDP group` (measured on XPU) | 3/3 steps, no error (XPU grad 2.73) |
| P1-V1 | A | `no_veomni_init` / `fix` | `start_dmd_pipeline.py xpu_wan_ref dmd_wan_2xpu` | error at `init_parallel_state` (from code) | 6/6 steps, finite non-zero losses and grads |
| P1-V2 | A | `no_veomni_gated_mlp` / `fix` | same | error on `swiglu_mlp_implementation` (from code) | 6/6 |
| P1-V3 | A | `no_wan_per_sample` / `fix` | same, then `start_ode_distillation_pipeline.py xpu_wan_ref ode_wan_2xpu` | shape or unpack error in the Wan forward (from code) | DMD 6/6, ODE 4/4 |
| P1-P | B | `no_omni031_port` / `fix` | `start_diffusion_rollout_pipeline.py xpu_qwen_image_2xpu qwen_image_rollout_2xpu 900`, then `start_diffusion_pipeline.py xpu_qwen_image_2xpu diff_nft_qwen_image_2xpu 900` | hangs in generate() without an error (a timeout counts as the expected failure), or a load/LoRA error (from XPU) | rollout finishes with scores logged; diff_nft 3/3 steps with `add_lora` at every step |

For every base side, record the error type, the message, and the first ROLL file:line in the traceback. If a base side
**passes** on NVIDIA, record "not reproduced" and still compare its metrics with `fix`.

### Part 2: regressions. `fix` must equal the base wherever both run
Pass rule per pair:
- SFT: every train loss and val loss equal within 1e-3.
- RL: step-0 `grad_norm` within 2%, and all metrics in the same range over all steps.
- Diffusion: step-0 losses within 2%, the same number of steps, and LoRA loaded every step.
- Wall time within 10%.

| Tag | venv | Pair | Configs (dir `xpu_reduced_1204` unless shown) | What it shows |
|---|---|---|---|---|
| R1 | A | `main` / `fix` | `start_rlvr_pipeline.py real_moe_rlvr`; `start_sft_pipeline.py real_moe_sft_ep1`; `start_agentic_pipeline.py real_moe_agentic` | the whole branch (7 merged Madhustat PRs + all fixes) changes no NVIDIA result |
| R2 | A | `no_G1` / `fix` | `real_moe_rlvr`, `real_moe_sft_ep1` | G1 is a no-op when expert parallel and grouped_mm are off |
| R3 | A | `no_G8` / `fix` | `real_moe_sft_ep2` (untied model); `dense05_agentic_u1` (tied, both wraps off) | G8 is a no-op unless the weights are tied **and** a wrap is on |
| R4 | A, B | `no_cpu_transport` / `fix` | `dmd_wan_2xpu` and `ode_wan_2xpu_split` (dir `xpu_wan_ref`); `flow_grpo_qwen_image_2xpu` (dir `xpu_qwen_image_2xpu`, venv B) | the new check runs only when the platform has no tensor IPC. The log lines `Tensor transfer '<name>' initialized with N CUDA IPC routes and M NCCL routes` must be identical on both sides |
| R5 | B | `no_alloc_factory` / `fix` | `diff_nft_qwen_image_2xpu`, `qwen_image_rollout_2xpu` (dir `xpu_qwen_image_2xpu`) | same allocator on CUDA, same results |

Also run once on `fix` and compare with the XPU numbers:
- `real_moe_rlvr_learn`, 24 steps. XPU score mean 0.257 over the first 8 steps, 0.274 over the last 8.
- `real_moe_sft_ep2`. Must match `real_moe_sft_ep1` within 0.001 at every eval.

### Part 3: open questions (`fix` only)
| Tag | venv | Config | Question, and what to report |
|---|---|---|---|
| O-G6 | A | `real_moe_agentic` vs `real_moe_agentic_t1` | On XPU, multi-turn train_infer_kl is 0.014-0.057 and single-turn is 1.2e-4. Report the per-step KL for both. If multi-turn is ~1e-4 on NVIDIA, the gap is Intel-side; if ~0.03, it is a ROLL bug candidate |
| O-G7 | A | `real_moe_agentic_sdpa` | sdpa with `use_remove_padding: true`. On XPU, KL is 0.33-0.54 (silently wrong log-probs?). Report the KL |
| O-G5 | A | from the R1 `real_moe_sft_ep1` log | the config has `max_steps: 40`, but XPU ran 200 steps (one epoch). Report the step count on NVIDIA and the log line that sets it |
| O-05B | A | `dense05_agentic_u1`, then `dense05_agentic` (Ulysses 2), 20 steps each | score mean, grad_norm and GPU memory per step. On XPU, Ulysses 2 grew ~1 GB/step (Intel oneCCL leak) and Ulysses 1 stayed flat. On NCCL both should be flat. Does the score rise? |
| O-QI | B | `start_diffusion_rollout_pipeline.py xpu_qwen_image_2xpu real_qi_rollout`, then `start_diffusion_pipeline.py xpu_qwen_image_2xpu real_qi_nft` with `max_steps: 10` | real Qwen-Image 20B + real Qwen3-VL-8B OCR judge. Rollout: every `"score"` (XPU: 4 of 8 = 1.0). diff_nft did not fit on XPU. Placement and what to report are below |

O-QI placement for `real_qi_nft`:
- On GPUs with >= 80 GB, set `device_mapping: list(range(0,2))` and `tensor_parallel_size: 1`, remove `enable_layerwise_offload`, and set the judge to `gpu_memory_utilization: 0.3`.
- Report: score mean per step, grad_norm, LoRA loaded at each step, and peak host RAM.

## 3. Report (one markdown file, plus `runs/results.log`)
1. Environment: versions, GPUs, the `setup.sh` output, `pip freeze` per venv (attached).
2. Part 1 table: tag; base rc; base first error + file:line; `fix` rc; `fix` steps and key metrics; verdict (**generic bug confirmed** / not reproduced).
3. Part 2 table: tag; config; base vs `fix` metrics side by side; peak MiB per GPU; wall time; verdict (same / differs, and how).
4. Part 3 table with the numbers asked for.
5. Every config change you made, with the reason, applied to both sides.
6. Anything unexpected, quoted from the logs.

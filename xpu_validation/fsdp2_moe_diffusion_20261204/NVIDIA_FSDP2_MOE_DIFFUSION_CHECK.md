# NVIDIA check: ROLL FSDP2 MoE + diffusion (VeOmni) workloads, reduced size, 2 GPUs

## Goal
Run the ROLL FSDP2-MoE and diffusion examples (and their unit tests) on NVIDIA with the SAME code and the SAME reduced
configs that will run on Intel XPU (2 x 32 GB). NVIDIA is the reference: for every case report pass/fail, the step lines
and peak memory per GPU. The reduced configs you create are reused unchanged on XPU, so return them.

Rules:
- Do not fix ROLL or VeOmni code. If something fails, record the error and the first traceback, and move on.
- Configs: change only size knobs (steps, frames/resolution, sequence length, model size, batch, device mapping, data path).
  Write down every change per config.
- Use exactly 2 GPUs (`CUDA_VISIBLE_DEVICES=0,1`), one run at a time. Check `nvidia-smi` is free before each run. Use your own
  Ray temp dir; never stop other users' Ray or processes.
- New throwaway venv(s) only; do not modify existing environments. Delete each run's checkpoints after reading the results.

## Code
| Repo | Source | Content |
|---|---|---|
| ROLL | branch `validation/fsdp2-moe-diffusion-20261204` of https://github.com/Madhustat/ROLL | upstream main `cbc9af84` + PRs #524 #526 #527 #530 #536 #538 #541 (merged, no conflicts) + local VeOmni-compat fix (3 commits) + tensor-transfer CPU fallback (1 commit) = code commit `42bc42bc`, + 1 commit adding this kit (`xpu_validation/fsdp2_moe_diffusion_20261204/`, no code) |
| VeOmni | built by `build_veomni_combined.sh` from public GitHub | upstream main `964a761d` + PR #1387 (merged) + the FlashAttention-2 commits of PR #1461 (doc-file conflicts resolved to main's text; no code conflicts) |

```bash
export WORK=$PWD/nv_check_20261204 && mkdir -p $WORK && cd $WORK
git clone -b validation/fsdp2-moe-diffusion-20261204 https://github.com/Madhustat/ROLL.git ROLL
git -C ROLL log --oneline -2          # HEAD = kit commit, HEAD~1 = 42bc42bc
git -C ROLL diff --stat 42bc42bc HEAD # only xpu_validation/fsdp2_moe_diffusion_20261204/
KIT=$WORK/ROLL/xpu_validation/fsdp2_moe_diffusion_20261204
bash $KIT/build_veomni_combined.sh $WORK/VeOmni   # last line: tree 7e3589709fc439e40755f400c2d12fa238a5f19e (must match)
```

## Environment
- venv A (ROLL + VeOmni): ROLL CUDA requirements + `requirements_diffusion.txt` (skip `ml_tracker`, not on PyPI; tracker =
  tensorboard), then `pip install -e $WORK/VeOmni` (no extras unless they match your CUDA stack), then `pip install -e $WORK/ROLL`.
- venv B (Qwen-Image only): `requirements_omni.txt` (`vllm_omni==0.18.0` needs `vllm==0.17.1`).
- Record per venv: python, torch, CUDA, NCCL, GPU model + memory, transformers, diffusers, vllm, veomni; save `pip freeze`.
- Models: `hf download Wan-AI/Wan2.1-T2V-1.3B-Diffusers --local-dir $WORK/models/Wan2.1-T2V-1.3B-Diffusers`.
- Data: upstream DMD/ODE configs point to `data/vidprom_filtered_extended.txt`, which is not in the repo -> use
  `data/dmd_wan2_1_cicd_prompts.txt` for all Wan cases.

## Reference configs already run on XPU (`$KIT/reference_xpu_configs/`)
`dmd_wan_2xpu.yaml` (Wan DMD, 6 steps, 9 frames 256x448, Ulysses 2), `ode_wan_2xpu.yaml` / `ode_wan_2xpu_split.yaml` (ODE,
4 steps, latent [3,16,32,56]), `sft_moe_ep2.yaml` (tiny Qwen3-MoE EP2). Replace `__WORK__` with `$WORK`. Remove the
`ops_implementation:` blocks (XPU Hub FlashAttention); on CUDA keep `attn_implementation: fa2`.
Use these as the pattern for the new reduced configs below. `$KIT/build_tiny_models_and_data.py` builds the tiny Qwen3-MoE
used by `sft_moe_ep2.yaml` and the 256-row CodeAlpaca subset (`hf download sahil2801/CodeAlpaca-20k --repo-type dataset`).

## Cases
Reduction targets: 2 GPUs; Wan = real 1.3B weights, 9 frames 256x448 (ODE latent [3,16,32,56]), 6 steps (+ one 20-step run
for DMD); MoE = same architecture as the example's model, shrunk and random-initialised (keep the public `config.json`, set
`num_hidden_layers` = 2 (Qwen3.5: 4, so the linear/full attention pattern stays), `num_experts` = 8, `num_experts_per_tok` = 2,
keep hidden size/heads), sequence length 1024, `ep_size` 2, 6-10 steps. Put new configs in `examples/nv_reduced/`.

| # | Case | Source | What to run |
|---|---|---|---|
| 1 | ROLL VeOmni unit tests | `tests/distributed/strategy/test_veomni_strategy.py`, `tests/pipeline/test_dmd_pipeline.py`, `tests/pipeline/test_ode_distillation.py` | `pytest -q` on all three |
| 2 | VeOmni Wan / parallel-state / attention tests | VeOmni `tests/models/diffusers/test_wan_t2v.py`, `tests/models/transformers/test_wan.py`, `tests/parallel/ulysses/test_wan_*.py`, `tests/parallel/test_parallel_state_registry.py`, `tests/ops/attention/flash/test_flash_attention.py` | `pytest -q` (use VeOmni's own launcher if a test needs 2 ranks) |
| 3 | Wan DMD, CI config | `examples/cicd_pipelines/dmd_wan2_1.yaml` | via `reference_xpu_configs/dmd_wan_2xpu.yaml`, 6 steps, then 20 steps |
| 4 | Wan DMD | `examples/wan2_1-1.3B_dmd/dmd_config.yaml` | reduced to 2 GPUs (Ulysses 2) |
| 5 | Wan self-forcing DMD | `examples/wan2_1-1.3B_dmd/dmd_self_forcing_config.yaml` | reduced to 2 GPUs |
| 6 | Wan DMD + GAN | `examples/wan2_1-1.3B_dmd/dmd_gan_config.yaml` | needs `DMD_GAN_DATA_PATH` real latents; if no documented way to produce them, report "data-blocked" and how upstream expects them |
| 7 | Wan ODE distillation | `examples/wan2_1-1.3B_ode_distillation/ode_distillation_config.yaml` | via `reference_xpu_configs/ode_wan_2xpu.yaml` (colocated) and `_split` |
| 8 | Qwen3-30B-A3B SFT | `examples/qwen3-30BA3B-sft_fsdp2/sft_config.yaml` and `sft_config_ep.yaml` | shrunk model, ep 1 and ep 2 |
| 9 | Qwen3.5-35B-A3B SFT | `examples/qwen3.5-35BA3-sft_fsdp2/sft_config.yaml` and `sft_config_ep.yaml` | shrunk model (4 layers), ep 1 and ep 2 |
| 10 | Qwen3-30B-A3B RLVR | `examples/qwen3-30BA3B-rlvr_fsdp2/rlvr_config_ep.yaml` | shrunk model, actor ep 2, vLLM TP 1 |
| 11 | Qwen3-30B-A3B agentic (Sokoban) | `examples/qwen3-30BA3B-agentic_fsdp2/agentic_val_sokoban_30a3.yaml` | shrunk model, 2 GPUs |
| 12 | Qwen-Image FlowGRPO / DiffNFT | `examples/cicd_pipelines/flow_grpo_qwen_image.yaml`, `diff_nft_qwen_image.yaml` | venv B. First: does `import vllm_omni` work and does the unmodified CI config start? Then try a 2-GPU reduction (fewer layers in the transformer, small resolution); report what blocks it |

Pass = finishes, every loss / grad norm finite, last checkpoint saved, pipeline-complete line printed.
For 8 and 9 also compare ep 1 vs ep 2 losses on the same seed and data (report max abs difference over the steps).

## Report (one table + one folder)
Per case: config file + every size change, venv, command, PASS / FAIL / BLOCKED (reason), step lines (loss, grad norm),
peak memory per GPU (`torch.cuda.max_memory_allocated` from the logs, or `nvidia-smi` max), wall time per step, first
traceback for failures. Flag every case whose peak memory is above 30 GB per GPU (will not fit on XPU).
Return: the report, `examples/nv_reduced/` configs, any model-shrink script you wrote, `pip freeze` per venv, and the run logs.

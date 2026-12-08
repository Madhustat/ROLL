# Task: NVIDIA check for ROLL fix G1 (`1ee1b188`, "fix(fsdp2): find MoE experts in the first sparse layer")

You are on an NVIDIA machine with at least 2 free GPUs. Run the cases below and return one report (format at the end).

## What G1 changes
`roll/distributed/strategy/fsdp2_strategy.py`, 1 file, +3/-2. Upstream reads `layers[0].mlp.experts` in two places:
- line 1227: sets `_experts_implementation` when `moe_use_grouped_mm` or expert parallel is on
- line 1433: reads `num_experts` in `apply_moe_ep`

On MoE models whose first layer is dense, layer 0 has no `experts`, so upstream raises `AttributeError`. Examples are
DeepSeek-V3, Kimi K2, GLM-4.5, and Qwen3-MoE with `mlp_only_layers`. G1 uses the first layer that has experts. On models
where every layer is sparse, G1 picks the same module as before.

The question you answer: **does G1 fix the crash on NVIDIA, on both code paths, and change nothing on all-sparse models?**
A ROLL maintainer reviewing the PR is most likely to ask about the all-sparse case: ROLL's own Qwen3-30B-A3B and Qwen3.5
expert-parallel examples.

XPU results to compare against: `XPU_RESULTS_G1_20261207.md` in this folder.

## Hard rules
- Do not edit any ROLL source file. The only code difference between the two sides is G1, and it comes from `setup_g1.sh`.
- Do not push anything, anywhere. Do not open issues or PRs.
- In each pair, use the same config, seed, GPUs and environment on both sides. Change only the worktree (`main` vs
  `main_G1`). If you must change a config, make the same change on both sides and record it.
- Use 2 GPUs, one run at a time. Before every run, check with `nvidia-smi` that both GPUs are free, and export
  `CUDA_VISIBLE_DEVICES` to them. Use your own Ray temp dir (`export RAY_TMPDIR=$WORK/ray`). Never stop other users'
  processes.
- Do not set any `CCL_*` variables. They are Intel-only.
- A run passes only if all of these hold. rc=0 alone is not a pass:
  - training-step metrics appear for every step
  - losses are finite
  - for RLVR, `grad_norm > 0`
- If a case fails, record the first error line and the first traceback (file:line), then move on. Do not try to fix it.

## 1. Setup
Use **venv A** from the 2026-12-06 check (torch CUDA, vLLM 0.31.x, transformers 5.17.0, flash-attn 2,
flash-linear-attention). If you no longer have it, rebuild it as described in
`xpu_validation/nvidia_check_20261206/NVIDIA_AGENT_PROMPT.md`, section 1. You do not need VeOmni or venv B.

```bash
export WORK=<a disk with >= 50 GB free>/nv_g1check_20261207 && mkdir -p $WORK && cd $WORK
git clone -b validation/nvidia-check-20261206 https://github.com/Madhustat/ROLL.git ROLL
git -C ROLL fetch https://github.com/alibaba/ROLL.git cbc9af84   # only if `git -C ROLL cat-file -t cbc9af84` fails
KIT=$WORK/ROLL/xpu_validation/nvidia_g1_check_20261207
RUN=$WORK/ROLL/xpu_validation/nvidia_check_20261206/run.sh
hf download PrimeIntellect/qwen3-moe-tiny --local-dir $WORK/models_dl/qwen3-moe-tiny   # or symlink it from the 12-06 WORK
bash $KIT/setup_g1.sh $WORK/ROLL $WORK
```

`setup_g1.sh` builds the two shrunk all-sparse models. It downloads only their public `config.json` and tokenizer files,
no weights. The models are random-init with seed 0; on XPU they came out byte-identical to the ones used there. The script
must print:
- `main_G1 vs main code diff:  1 file changed, 3 insertions(+), 2 deletions(-)`, and only
  `roll/distributed/strategy/fsdp2_strategy.py`
- `configs identical on both sides`
- the `g1_dense_first_gmm_ep1` diff: it differs from `real_moe_sft_ep2` only in `ep_size: 1`, `moe_use_grouped_mm: true`
  and the output/logging dir
- `XPU paths left in configs: 0`

Put the whole output in the report. Check that the code comes from the worktree:
```bash
cd $WORK/wt/main_G1 && PYTHONPATH=$PWD python -c "import roll; print(roll.__file__)"   # must be inside wt/main_G1
```
Record python, torch, CUDA, NCCL, the GPU model and its memory, and the versions of vllm and transformers.

**Running a case.** `bash $RUN <worktree> <launcher> xpu_reduced_1204 <config> <tag> [timeout_s]`. It writes
`runs/<tag>/run.log`, `meta.txt` (the commit that ran) and `gpumem.txt`, and appends one line to `runs/results.log`.
- SFT metrics: `python $WORK/tools/sft_metrics.py $WORK/runs/<tag>/run.log`
- compare two SFT runs: `python $WORK/tools/sft_compare.py $WORK/runs/<A>/run.log $WORK/runs/<B>/run.log`
- RLVR metrics: `python $WORK/tools/step_metrics.py $WORK/runs/<tag>/run.log`

## 2. Cases (run in this order; each row is one `main` run and one `main_G1` run)
| # | Config | Launcher | Model | What it covers | Expected on `main` | Expected on `main_G1` |
|---|---|---|---|---|---|---|
| A | `real_moe_rlvr_ep2` | `start_rlvr_pipeline.py` | qwen3-moe-tiny (layer 0 dense) | expert parallel 2, the PR's exact code | `AttributeError: 'Qwen3MoeMLP' object has no attribute 'experts'` | 8/8 steps, grad_norm ~2.7-3.0, `train_infer_kl` ~1e-4 (12-06 NVIDIA run with all fixes: 2.69-3.03) |
| B | `g1_dense_first_gmm_ep1` | `start_sft_pipeline.py` | qwen3-moe-tiny | grouped_mm without expert parallel (line 1227) | `AttributeError` at `fsdp2_strategy.py:1227` | every step passes; val loss close to `real_moe_sft_ep1` (XPU: 2.9919 -> 2.8489, and 2.8495 for the non-grouped_mm run) |
| C1 | `q3_sft_ep2` | `start_sft_pipeline.py` | Qwen3-30B-A3B-Base shrunk (2 layers, 8 experts, all sparse) | expert parallel 2, ROLL's Qwen3-30B-A3B example layout | pass | **same losses as `main`** |
| C2 | `q35_sft_ep2` | `start_sft_pipeline.py` | Qwen3.5-35B-A3B shrunk (4 layers, 8 experts, all sparse) | expert parallel 2 + grouped_mm, ROLL's Qwen3.5 example layout | pass | **same losses as `main`** (XPU: all 10 identical) |
| C3 | `q35_sft_ep1` | `start_sft_pipeline.py` | Qwen3.5-35B-A3B shrunk | grouped_mm only | pass | **same losses as `main`** (XPU: all 10 identical) |

Tags: `<#>-main` and `<#>-G1`, e.g. `A-main`, `A-G1`. Timeout 3600 s each.

For case B, also run `real_moe_sft_ep1` once on `main_G1` (tag `B-ref`). It is the non-grouped_mm reference for the val
loss.

**Rules for C1-C3.**
- Pass when `sft_compare.py` shows identical losses, or a max diff within the noise floor. To measure the noise floor,
  run C2 on `main` a second time (tag `C2-main-b`) and compare it with `C2-main`.
- `torch._grouped_mm` may not be supported on every GPU generation. If B, C2 or C3 fail on **both** `main` and `main_G1`
  with the same grouped_mm or kernel error, record it as a hardware or library limit, **not a G1 issue**. Report the
  error, and still report case A and C1.

## 3. Report (one markdown file, plus `runs/results.log`)
1. Environment: versions, GPUs, and the whole `setup_g1.sh` output.
2. One table row per case:
   - tag pair
   - `main` rc and its first error + file:line
   - `main_G1` rc and its steps
   - key metrics (losses or grad_norm/KL)
   - `sft_compare.py` output for C1-C3
   - peak MiB per GPU, wall time
   - verdict: **crash fixed** / **identical** / differs, and how
3. The noise floor from `C2-main` vs `C2-main-b`.
4. Every config change you made, with the reason, applied to both sides.
5. Anything unexpected, quoted from the logs.

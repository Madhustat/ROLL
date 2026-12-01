# NVIDIA focused check: FSDP2 optimizer-state restore on resume (PR D), 2026-11-30

Purpose: confirm on NVIDIA, in a clean focused run, that ROLL's FSDP2 checkpoint load does not restore Adam state on
upstream `main`, and that the PR D change restores it. Same rules as `NVIDIA_DIFFUSION_CHECKS.md` sections 0-5
(throwaway venv, test-owned Ray only, imported-source check before every run, assets outside the checkouts, exact
checkpoint paths, no edits to tracked files, no commit/push). Report numbers and log lines; do not fix anything.
Use `venv_old` from the previous check (VeOmni is not involved here).

## Code under test (record the exact commits)
| Variant | Tree | What it has |
|---|---|---|
| A (uninterrupted reference) | candidate `validation/diffusion-moe-20261129` HEAD | no resume, so C/D do not apply |
| B0 (resume) | `alibaba/ROLL` `601c2442` (main) | SFT does not load the checkpoint (bug C) and FSDP2 drops Adam state (bug D); RLVR actor loads the model, so only D applies |
| B1 (resume) | candidate commit `bf3294ce` ("fix(sft): load the model checkpoint when resuming") | fix C only |
| B2 (resume) | candidate HEAD (includes "fix(fsdp2): restore optimizer state on DCP load") | fix C + D |
`git -C <candidate> diff bf3294ce HEAD --stat -- roll` must show only `roll/distributed/strategy/fsdp2_strategy.py | 4`.
Check out `bf3294ce` in a separate worktree (`git worktree add $WORK/roll_c_only bf3294ce`).

## Assets
- Tiny dense and MoE models + `code_alpaca_256.json`: reuse from the previous check (`build_tiny_models_and_data.py`).
- `Qwen/Qwen2.5-0.5B-Instruct` into `$WORK/models/Qwen2.5-0.5B-Instruct` (record the snapshot revision).
- RLVR data: `data/math_deepmath_deal.jsonl` from the main checkout, copied to `$DATA/`.
- Configs: `xpu_validation/diffusion_moe_20261129/prd_configs/*.yaml`; render `__WORK__` -> `$WORK` and `__DATA__` -> `$DATA`
  outside the checkouts, record SHA-256, copy into `<tree>/examples/nv_prd/` as temporary untracked files.
- Scripts: `scripts/prd_analyze.py` (SFT cases) and `scripts/adam_state.py` (any checkpoint), copied to `$ASSETS`.

## Procedure per case (dense, moe, rlvr)
1. Run A on the candidate HEAD: `python examples/start_sft_pipeline.py --config_path nv_prd --config_name prd_<case>A`
   (RLVR: `start_rlvr_pipeline.py`, `prd_rlvrA`). Save the combined log as `$WORK/runs/prd_<case>A/run.log`.
2. Exactly one timestamp folder must exist under `$WORK/runs_prd/<case>A/ckpt/`. Resume source: SFT `checkpoint-63`,
   RLVR `checkpoint-2`. Verify `pipeline/worker_state_pipeline.json` step (63 / 2) and that `dcp/.metadata` exists.
3. Copy the resume source separately to `$WORK/runs_prd/src_<case>B0/`, `src_<case>B1/`, `src_<case>B2/`.
4. Run B0 on main, B1 on `bf3294ce`, B2 on candidate HEAD with configs `prd_<case>B0/B1/B2`; logs in
   `$WORK/runs/prd_<case>B<n>/run.log`.
5. Analyze:
   - SFT: `PRD_RUNS=$WORK/runs_prd PRD_LOGS=$WORK/runs python $ASSETS/prd_analyze.py <case> checkpoint-66 checkpoint-126 B0 B1 B2`
   - RLVR: `python $ASSETS/adam_state.py $WORK/runs_prd/rlvrA/ckpt/<ts>/checkpoint-3 $WORK/runs_prd/rlvrB<n>/ckpt/<ts>/checkpoint-3`
     for n = 0, 1, 2.

## Expected (XPU results, 2026-11-30, for comparison; NVIDIA must report its own numbers)
| Case | A | B1 (fix C only) | B2 (fix C + D) |
|---|---|---|---|
| dense SFT | Adam step 67 at checkpoint-66 | Adam step 3; moments rel diff 0.73 / 0.96; final weights 0.19 of the update away | Adam step 67; moments 0.0000 / 0.0000; losses identical 64-67; final weights 0.0008 |
| MoE EP2 SFT | 67 | 3; 0.75 / 0.96; 0.19 | 67; 0.0000 / 0.0000; final loss identical; 0.0016 |
| RLVR actor (Qwen2.5-0.5B GRPO) | Adam step 12 at checkpoint-2, 16 at checkpoint-3 | 4 at checkpoint-3 | 16 at checkpoint-3 |
B0 (main): SFT additionally restarts from the base model (bug C); RLVR is expected to match B1 (Adam step 4). For RLVR
the moments after the resumed step are not comparable (sampled rollouts); the Adam step count is the evidence.

## Report
Per run: variant, tree commit, imported-source paths, command, exit code, completion marker, final step, losses after
resume, Adam step and moments at the checkpoint after resume, scheduler state, peak memory, GPU health, Xid count.
Final table: case x {A, B0, B1, B2} with Adam step after resume and pass/fail, plus one conclusion line for PR D.

# NVIDIA no-regression check: diffusion and FSDP2 MoE (validation branch, 2026-11-29)

Do not change any ROLL production code, test expectations or validation scripts while performing this check.

## Purpose
Compare upstream ROLL `main` with the combined validation branch on two NVIDIA GPUs.

| Side | Repository | Ref |
|---|---|---|
| baseline | `alibaba/ROLL` | commit `601c2442` |
| candidate | `Madhustat/ROLL` | branch `validation/diffusion-moe-20261129` (resolve and record the exact commit before testing) |

Questions answered:
1. Does the combined candidate branch introduce any NVIDIA regression?
2. Do the proposed changes behave as expected on their relevant NVIDIA paths?

Limitation: a passing combined branch proves combined-branch non-regression. It does not independently prove that every
proposed PR is safe; each PR keeps its own focused evidence.

Candidate = `main` + open XPU PRs (#524, #526, #527, #530) + the async partial-rollout fix + these commits:

| Commit subject | File | Proposed PR |
|---|---|---|
| fix(veomni): support the VeOmni 0.1.14 parallel-state initializer | `roll/distributed/strategy/veomni_strategy.py` | A |
| fix(diffusion): pass per-sample inputs to the VeOmni Wan forward | `roll/pipeline/diffusion/models/wan/wan_adapter.py` | A |
| test(veomni): patch init_parallel_state even when VeOmni no longer defines it | `tests/distributed/strategy/test_veomni_strategy.py` | A |
| fix(diffusion): fall back to CPU transport when tensor IPC is unavailable | `roll/pipeline/diffusion/tensor_transfer.py` | B |
| fix(sft): load the model checkpoint when resuming | `roll/pipeline/sft/sft_worker.py` | C |
| fix(fsdp2): restore optimizer state on DCP load | `roll/distributed/strategy/fsdp2_strategy.py` | D (diagnostic, not upstream-ready) |
| test: 2-GPU diffusion and MoE validation configs (+ this kit) | `examples/xpu_*_2xpu/`, `xpu_validation/diffusion_moe_20261129/` | test assets only |

## 0. Safety rules
Use only throwaway virtual environments. Do not modify: existing NVIDIA Python environments, system Python,
CUDA/NCCL/drivers, other users' Ray processes, shared model caches (without permission), tracked files in either checkout.

```bash
export WORK=/path/to/isolated/work
export MAIN_REPO="$WORK/roll_main" CANDIDATE_REPO="$WORK/roll_candidate"
export ASSETS="$WORK/test_assets" RUNS="$WORK/runs" MODELS="$WORK/models" DATA="$WORK/data"
export RAY_TMP_MAIN="$WORK/ray_main" RAY_TMP_CANDIDATE="$WORK/ray_candidate"
```
Before every run: (1) record the timestamp; (2) record `nvidia-smi`; (3) confirm both GPUs are healthy and free enough;
(4) stop only Ray processes started by this validation (`ray stop` with your own `--temp-dir` / address); (5) remove only
the output folder of the current case; (6) apply a hard timeout (`timeout 3600 ...`); (7) save stdout, stderr and exit
code; (8) record GPU health after completion; (9) confirm test-owned Ray and Python processes exited; (10) check kernel
logs for NVIDIA Xid errors (`dmesg | grep -i xid`). Never use a global process kill on a shared machine.

## 1. Pin and verify both checkouts
```bash
git clone https://github.com/alibaba/ROLL.git "$MAIN_REPO" && git -C "$MAIN_REPO" checkout 601c2442
git clone -b validation/diffusion-moe-20261129 https://github.com/Madhustat/ROLL.git "$CANDIDATE_REPO"
git -C "$MAIN_REPO" rev-parse HEAD; git -C "$CANDIDATE_REPO" rev-parse HEAD
git -C "$MAIN_REPO" status --short; git -C "$CANDIDATE_REPO" status --short
git -C "$CANDIDATE_REPO" log --oneline 601c2442..HEAD; git -C "$CANDIDATE_REPO" diff --stat 601c2442..HEAD
```
Do not proceed if either checkout has unexpected tracked changes. Report the exact candidate commit, not only the branch.

## 2. Verify the imported source before every run (mandatory)
Run from the selected checkout root with `PYTHONPATH="$SELECTED_REPO"` (plus the probe path below, never the other
checkout). Record:
```bash
python - <<'PY'
import inspect, roll
import roll.pipeline.diffusion.tensor_transfer as t, roll.distributed.strategy.veomni_strategy as v
import roll.distributed.strategy.fsdp2_strategy as f, roll.pipeline.sft.sft_worker as s
for m in (roll, t, v, f, s): print(m.__name__, inspect.getfile(m))
PY
```
Do not count a result if any module is imported from the wrong checkout. The probe (section 3) contains no ROLL code.

## 3. Keep test assets outside both checkouts
Copy from the candidate checkout into `$ASSETS` (identical files for both sides):
`xpu_validation/diffusion_moe_20261129/scripts/` (all scripts, including `probe/sitecustomize.py`),
`examples/xpu_diffusion_2xpu/*.yaml`, `examples/xpu_moe_2xpu/*.yaml`. Record SHA-256 of every script.

Render configs per case into `$ASSETS/rendered_configs/<case>/` from the copies only (never `sed` tracked files):
replace `__WORK__` with `$WORK`; for DMD/ODE YAMLs also apply the CUDA adaptation of section 9. Record the SHA-256 of
every rendered YAML; for each main/candidate pair the hashes must be identical.

The ROLL launchers resolve `--config_path` relative to `examples/`: copy the rendered YAML into
`<checkout>/examples/nv_<case>/` as a temporary untracked file, record `git status --short`, remove it afterwards.

Probe: add `$ASSETS/scripts/probe` to `PYTHONPATH` (after the checkout) and set `MEMPROBE_DIR=$RUNS/<case>/memprobe`
(create it) plus `MOE_TRACE=1 EP_TRACE=1` for MoE cases. It records per-process peak memory, router token counts,
step-0 logits statistics, per-expert gradient norms and updates (first 5 steps), and EP dispatch/combine accounting;
it only reads values.

Case layout expected by the compare scripts: `$RUNS/<case>/run.log` (combined stdout+stderr) and `$RUNS/<case>/memprobe/`.

## 4. Throwaway environments
- `venv_old`: candidate `requirements_diffusion.txt` with `veomni==0.1.12`.
- `venv_new`: same base, VeOmni `git+https://github.com/ByteDance-Seed/VeOmni.git@438772d727629b5381210de838862ec6193c1162`
  (no `gpu` extra unless it matches the installed CUDA stack).
- Skip `ml_tracker` (internal, not on PyPI); configs use tensorboard.

Record per venv: Python, PyTorch version and git commit, CUDA runtime, driver, NCCL, GPU names and UUIDs
(`nvidia-smi -L`), transformers, diffusers, Ray, VeOmni metadata version, import path and source commit, `pip freeze`,
`pip check`:
```bash
python - <<'PY'
import inspect, torch, veomni
print("torch", torch.__version__, torch.version.git_version, "cuda", torch.version.cuda, "nccl", torch.cuda.nccl.version())
print("veomni", getattr(veomni, "__version__", "missing"), inspect.getfile(veomni))
PY
```
Do not compare runs from materially different environments unless the VeOmni version is the variable under test.

## 5. Prepare models and data once
Into `$MODELS` / `$DATA` (record snapshot revisions and disk usage; do not redownload between sides):
`Wan-AI/Wan2.1-T2V-1.3B-Diffusers`, `Qwen/Qwen3-0.6B`, `sahil2801/CodeAlpaca-20k` (dataset), `Jackmin108/debug-moe-0.5B`.
```bash
python $ASSETS/scripts/build_tiny_models_and_data.py $WORK/moe $MODELS/Qwen3-0.6B $DATA/codealpaca/code_alpaca_20k.json
python $ASSETS/scripts/prepare_public_moe.py $MODELS/debug-moe-0.5B $WORK/moe/models
```
(The YAMLs expect `__WORK__/moe/models/...`, `__WORK__/moe/data/code_alpaca_256.json` and
`__WORK__/models/Wan2.1-T2V-1.3B-Diffusers`; place or link the assets accordingly.)
Record SHA-256 of the generated model configs, `code_alpaca_256.json` and `reinit_manifest.json`.
Public MoE derivative: the downloaded checkpoint stays unchanged; `prepare_public_moe.py` writes
`debug-moe-0.5B-native` (key layout conversion only) and `debug-moe-0.5B-native-expinit` (expert weights re-initialized,
seed 1234; `reinit_manifest.json` lists changed tensors and confirms non-expert tensors unchanged, with their hashes).
Describe it only as "Public Qwen3-MoE architecture with reinitialized expert weights", not as the published model.

## 6. Execution order
1 environment and source-import verification; 2 VeOmni unit tests; 3 tensor-transfer route tests; 4 dense SFT control;
5 MoE EP1; 6 MoE EP2; 7 dense checkpoint/resume; 8 MoE EP2 checkpoint/resume; 9 public-structure MoE EP1 and EP2;
10 DMD separated; 11 DMD colocated; 12 DMD with current VeOmni.
Stop a section if its prerequisite fails. Do not run DMD if imports resolve to the wrong checkout, GPUs are unhealthy,
the CUDA IPC or NCCL transfer test fails, or required unit tests fail unexpectedly.

## 7. VeOmni compatibility matrix (PR A)
`pytest -q tests/distributed/strategy/test_veomni_strategy.py tests/pipeline/test_dmd_pipeline.py`

| ROLL | VeOmni 0.1.12 (`venv_old`) | VeOmni 438772d7 (`venv_new`) |
|---|---|---|
| main | run | run |
| candidate | run | run |

Report every failing test name and traceback. An expected failure counts only if the error is the removed/renamed
VeOmni API (`init_parallel_state`). For the `raising=False` test update verify: candidate passes on both VeOmni versions;
assertions unchanged (`git diff 601c2442..HEAD -- tests/distributed/strategy/test_veomni_strategy.py` shows only that
argument); `raising=False` only allows the legacy symbol to be absent. Deliberately broken production behavior must
still fail the test: in a throwaway copy of the candidate checkout (not the tracked tree), replace
`"async_enabled": bool(strategy_config.get("enable_async_ulysses", False)),` with `"async_enabled": False,` in
`veomni_strategy.py` and confirm `test_async_ulysses_is_passed_to_parallel_state` fails on both venvs; delete the copy.

## 8. Tensor-transfer validation (PR B)
Run `python $ASSETS/scripts/tensor_transfer_validation.py` unchanged on main and candidate (`venv_old`).
- A. Same-device colocated: CUDA IPC selected; bf16 and fp32 exact; shape, dtype and destination device correct; no
  CPU-fallback warning.
- B. Cross-device: NCCL selected; bf16 and fp32 exact; shape, dtype and destination correct.
- C. Repeated: 104/104 payloads exact; no growing `/dev/shm`; no leaked IPC handles; GPU memory back near baseline.
- D. Mixed mapping: record the complete selected route (route table); do not change whole-group fallback behavior.
Candidate success: results match main; CUDA IPC stays selected for colocated pairs; NCCL across devices; CPU fallback
never selected on CUDA; no XPU runtime path executes.

## 9. DMD configuration rules
Use matched rendered YAMLs. CUDA adaptation: remove only the XPU-specific `ops_implementation` selection (every
`ops_implementation:` block with its `attn_implementation: veomni_flash_attention_2_hub` line), keep upstream
`attn_implementation: fa2`; record the resulting YAML diff. Do not alter role topology, tensor-transfer setting,
precision, device mapping, sequence-parallel settings or checkpoint behavior. Any further change is a clearly labelled
diagnostic, not the matched comparison.

## 10. DMD colocated (`dmd_wan_2xpu`, 6 steps)
Verify on both sides: completion marker (`DMD pipeline complete!`); final configured step reached; every pair logs
`2 CUDA IPC routes and 0 NCCL routes`; no `direct GPU tensor transfer is unavailable`; no XPU/XCCL runtime path; finite
losses and gradients; generator updates at steps 1 and 6; checkpoint completes if configured; clean worker exit; healthy
GPUs. Do not require stochastic losses to match exactly; compare completion, generator-update count, finiteness,
approximate loss range, routes, checkpoint behavior and parameter changes.
Run once with `venv_old` (both sides) and once with `venv_new` (section 6 step 12: main is expected to fail on the
removed VeOmni API, candidate is expected to pass).

## 11. DMD separated (`dmd_wan_2xpu_separated`, 6 steps)
Run the matched mixed-precision setting first. Verify NCCL routes (`0 CUDA IPC routes and 1 NCCL routes`), no fallback
warning, no XPU path, finite values, final step reached, clean shutdown. Do not set `mixed_precision: false`
automatically. If mixed precision fails: preserve the original failure, run `mixed_precision: false` only as a separate
diagnostic and report it separately (on XPU single-rank VeOmni roles failed with `Input type (BFloat16) and bias type
(float)`).

## 12. Dense SFT control (`sft_dense_control`, 128 steps)
Record first five and final five losses, gradient norms, parameter-update evidence, NaN/Inf counts, final step, exit
code, peak GPU memory. The candidate must complete without changing dense FSDP2 behavior.

## 13. MoE EP1 and EP2 (diagnostic MoE validation only)
Cases: `sft_moe_ep1`, `sft_moe_ep2` (tiny MoE); `sft_pubmoeX_ep1`, `sft_pubmoeX_ep2` (public-structure, reinitialized
experts). Probe on (`MOE_TRACE=1 EP_TRACE=1`). For each record world size, EP size, expert ownership per rank, router
token counts, dispatch and combine counts, per-expert gradient norms, expert and dense parameter updates, NaN/Inf.
EP1 vs EP2 (identical initial weights and batches): `RUNS=$RUNS python $ASSETS/scripts/compare_ep.py <ep1 case> <ep2 case>`
- step-0 logits and loss, steps 0-4 at least; uneven routing; "all-to-all accounting consistent" = no dispatched token
  dropped or duplicated; rank-local expert ownership matches the EP mesh (`Shard(dim=0)`, local experts = experts / 2).
Do not claim trained public-model support.

## 14. Checkpoint selection
Never select checkpoints with a loose `$(ls -d ...)`. After run A, record the exact folder, e.g.
`CHECKPOINT="$RUNS/denseA/ckpt/<timestamp>/checkpoint-63"` (exactly one timestamp folder must exist). Before resume:
confirm it exists; confirm `pipeline/worker_state_pipeline.json` reports step 63; confirm `dcp/.metadata`, the
`dcp/__*_0.distcp` shards, `model.safetensors` and `rng_state/` are present; hash `dcp/.metadata` and
`worker_state_pipeline.json`; copy only to the resume directory named in the B config
(`$RUNS/dense_resume_src/run/checkpoint-63`, `$RUNS/moe_resume_src/run/checkpoint-63`). Separate output directories for
every run; never resume into or overwrite the uninterrupted reference (run A) directory.

## 15. Dense checkpoint/resume (`dense_ckptA` -> copy -> `dense_ckptB`; logs `$RUNS/r_denseA`, `$RUNS/r_denseB`)
Then `RUNS=$RUNS python $ASSETS/scripts/compare_resume.py dense`. Record: model state loaded; loaded global step; next
executed step; Adam step; first and second moments; LR scheduler state; grad scaler state if present (bf16 runs: none);
first loss after resume; next parameter update; optimizer tensor count; peak memory during restore.
Main: report the actual behavior (do not hard-code an expected loss). Candidate success: model restored; Adam step equals
the uninterrupted run; moments and scheduler match; next-step loss and next parameter update match within tolerance;
no unexpected full optimizer gather; no memory regression or OOM. Supports PR C and informs PR D.

## 16. MoE EP2 checkpoint/resume (`sft_moe_ep2_ckptA` -> copy -> `sft_moe_ep2_ckptB`)
Same checks plus: optimizer state on the correct expert-owning rank; every local expert restores its moments; dense
parameters restore; EP mesh identical before and after resume (probe `ep_*.json` mesh entries); dispatch and combine
valid after resume. Treat optimizer-state restoration as diagnostic only; do not mark PR D upstream-ready.

## 17. Log and environment guards
Save `env | grep -E 'CUDA|NCCL|RAY|MASTER|WORLD|RANK|LOCAL_RANK|ZE_|ONEAPI|CCL' | sort` per run. Fail a run on NVIDIA
only on actual runtime evidence of an XCCL process group, XPU device selection, `torch.xpu.set_device`,
`ZE_AFFINITY_MASK` or `ONEAPI_DEVICE_SELECTOR` being used; not because a path, branch name or source text contains `xpu`.

## 18. Status rules
Only: Pass, Expected baseline failure, Candidate regression, Environment-blocked, Dependency-blocked, Resource-blocked,
Inconclusive. A zero exit code alone is not a Pass. Pass requires the completion marker, the configured final step, the
expected route, valid outputs, no unexpected traceback and healthy GPUs afterwards.

## 19. Report
Per run: case ID; side; exact ROLL commit; exact VeOmni version and commit; exact command; environment; rendered YAML
SHA-256; model/data snapshot; start and end time; exit code; result; final step; first and final losses; route selected;
peak GPU memory; peak host RSS; traceback; GPU health before and after; imported source paths.

Create `NVIDIA_DIFFUSION_MOE_RESULTS.md` with:

| Check | Main | Candidate | Regression? | Evidence |
|---|---|---|---|---|

Rows: 1 VeOmni tests on 0.1.12; 2 VeOmni tests on current source; 3 same-device CUDA IPC; 4 cross-device NCCL; 5 DMD
colocated; 6 DMD separated; 7 dense SFT; 8 tiny MoE EP1; 9 tiny MoE EP2; 10 dense resume; 11 MoE EP2 resume;
12 public-structure MoE EP1; 13 public-structure MoE EP2.

Separate conclusions: PR A (old and current VeOmni compatibility, unit tests, DMD); PR B (CUDA IPC unchanged, NCCL
unchanged, no CPU fallback on NVIDIA); PR C (baseline SFT resume bug, candidate checkpoint-load correction); PR D
(diagnostic optimizer-state result, remaining design risks, not upstream-ready unless separately approved).

## 20. Cleanup
Stop only test-owned Ray processes; archive logs and manifests; remove throwaway venvs if required; remove temporary
rendered configs from the checkouts; record remaining untracked files; confirm no tracked source file changed. Do not
commit, push or open PRs.

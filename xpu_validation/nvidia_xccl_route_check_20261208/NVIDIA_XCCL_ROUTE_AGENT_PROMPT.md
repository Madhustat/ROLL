# Task: NVIDIA no-change check for one ROLL diffusion change (same-device tensor transfer route)

You are on an NVIDIA machine with at least 2 free GPUs. This task checks **one 3-line change** and nothing else. Run the
cases below and return one short report (format at the end).

## The change
`roll/pipeline/diffusion/tensor_transfer.py`, in `TensorTransferGroup._build_routes`:

```python
same_gpu = (
    current_platform.supports_tensor_ipc
    and src_device["node_rank"] == tgt_device["node_rank"]
    and src_device["gpu_rank"] == tgt_device["gpu_rank"]
)
```

- Upstream marks a model pair on the same GPU as a CUDA IPC route.
- With the change, a platform without tensor IPC (Intel XPU) sends a same-GPU pair through the collective route, which
  cross-GPU pairs already use.
- On CUDA, `supports_tensor_ipc` is `True`, so the routes must be **exactly the same as upstream**.

**Your one question: does this change alter anything on NVIDIA?** Expected answer: no.

You do **not** test the new route itself. On CUDA it would mean NCCL with two ranks on one GPU, which NCCL does not
support; it is tested on XPU separately. Do not check any other fix on this branch.

## Hard rules
- Do not edit any ROLL or VeOmni source file. The only code difference between the two sides comes from `setup_xr.sh`.
- Do not push anything, anywhere. Do not open issues or PRs.
- Both sides use the same config, seed, GPUs and environment. Change only the worktree (`base` vs `xccl_route`).
- Use 2 GPUs, one run at a time. Check with `nvidia-smi` that both GPUs are free before each run, and export
  `CUDA_VISIBLE_DEVICES`. Use a short private `RAY_TMPDIR`. Never stop other users' processes.
- Do not set any `CCL_*` variables.
- If a case fails, record the first error line and the first traceback (file:line), then move on. Do not try to fix it.

## 1. Setup
Use **venv A** from the 2026-12-06 check: torch CUDA, vLLM 0.31.x, transformers 5.17.0, diffusers 0.43.0, flash-attn 2,
and the VeOmni combined tree `7e3589709fc439e40755f400c2d12fa238a5f19e` installed with `pip install -e --no-deps`.
If you no longer have it, rebuild it as in `xpu_validation/nvidia_check_20261206/NVIDIA_AGENT_PROMPT.md`, section 1.

```bash
export WORK=<a disk with >= 40 GB free>/nv_xccl_route_20261208 && mkdir -p $WORK && cd $WORK
git clone -b validation/nvidia-xccl-route-20261208 https://github.com/Madhustat/ROLL.git ROLL
git -C ROLL fetch https://github.com/alibaba/ROLL.git cbc9af84   # only if `git -C ROLL cat-file -t cbc9af84` fails
KIT=$WORK/ROLL/xpu_validation/nvidia_xccl_route_check_20261208
RUN=$WORK/ROLL/xpu_validation/nvidia_check_20261206/run.sh
bash $KIT/setup_xr.sh $WORK/ROLL $WORK
# Wan model: symlink it from the 12-06 WORK, or download it
ln -s <12-06 WORK>/models/Wan2.1-T2V-1.3B-Diffusers $WORK/models/   # or: hf download Wan-AI/Wan2.1-T2V-1.3B-Diffusers --local-dir $WORK/models/Wan2.1-T2V-1.3B-Diffusers
```

`setup_xr.sh` must print:
- `code diff xccl_route vs base: 1 file changed, 3 insertions(+), 1 deletion(-)`, the diff above, and nothing else
- `configs identical on both sides`

Put that output in the report. Check that each worktree imports its own code:
```bash
cd $WORK/wt/xccl_route && PYTHONPATH=$PWD python -c "import roll; print(roll.__file__)"
```

**Running a case.** `bash $RUN <worktree> <launcher> xpu_wan_ref <config> <tag> [timeout_s]`. It writes
`runs/<tag>/run.log`, `meta.txt` and `gpumem.txt`, and appends one line to `runs/results.log`.
- Per-step metrics: `python $WORK/tools/step_metrics.py $WORK/runs/<tag>/run.log`
- Route lines: `grep -h "initialized with" $WORK/runs/<tag>/run.log`. If they are not in `run.log`, look in the Ray
  session logs under your `RAY_TMPDIR` before the next run starts.

## 2. Cases (in this order)
| # | Config (launcher) | Model placement | Runs | Expected route lines on both sides (12-06 NVIDIA run) |
|---|---|---|---|---|
| X1 | `dmd_wan_2xpu` (`start_dmd_pipeline.py`) | models share GPUs | `X1-base`, `X1-base-b`, `X1-xr` | 4 × `initialized with 2 CUDA IPC routes and 0 NCCL routes` |
| X2 | `ode_wan_2xpu` (`start_ode_distillation_pipeline.py`) | teacher and student share GPUs | `X2-base`, `X2-xr` | CUDA IPC routes only, the same count on both sides |
| X3 | `ode_wan_2xpu_split` (`start_ode_distillation_pipeline.py`) | teacher GPU 0, student GPU 1 | `X3-base`, `X3-xr` | `ode_teacher_to_student ... 0 CUDA IPC routes and 1 NCCL routes` |

Timeout 3600 s each. `X1-base-b` repeats `X1-base` to measure run-to-run noise.

**Pass rule for each case:**
- the route lines (name, CUDA IPC count, NCCL count) are **identical** on both sides
- every planned step runs on both sides: DMD 6, ODE 4
- the step losses of `-xr` differ from `-base` by no more than `X1-base` and `X1-base-b` differ from each other
- wall time is within 10%

## 3. Report (one markdown file, plus `runs/results.log`)
1. Environment: python, torch, CUDA, NCCL, GPU model and memory, vllm, transformers, diffusers, VeOmni tree; the
   `setup_xr.sh` output.
2. One table row per case:
   - route lines on each side
   - steps on each side
   - step-0 losses on each side, and the max per-step loss difference
   - the X1 noise floor
   - peak MiB per GPU, wall time
   - verdict: **no change** / differs, and how
3. Every config change you made, with the reason, applied to both sides.
4. Anything unexpected, quoted from the logs.

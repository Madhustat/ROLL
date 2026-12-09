# Task: NVIDIA regression check for one ROLL PR (diffusion same-device tensor transfer, "X1")

You are on an NVIDIA machine with at least 2 free GPUs. Check **one 3-line change** against its base and return one
short report (format at the end).

## The change
- PR branch: `Madhustat/ROLL` `xpu/pr3-diffusion-same-device-transfer`, head `e2efd02c`.
- Base: `c8168eeb` (ROLL PR #526, XPU platform support). The PR is stacked on it.
- Only `roll/pipeline/diffusion/tensor_transfer.py`, in `TensorTransferGroup._build_routes`, changes:

```python
same_gpu = (
    current_platform.supports_tensor_ipc
    and src_device["node_rank"] == tgt_device["node_rank"]
    and src_device["gpu_rank"] == tgt_device["gpu_rank"]
)
```

- On CUDA, `supports_tensor_ipc` is `True`. Same-GPU pairs must keep using CUDA IPC, and cross-GPU pairs must keep
  using NCCL, **exactly as on the base**.
- **Your one question: does this PR change anything on NVIDIA?** Expected answer: no.

## Hard rules
- Do not edit any ROLL source file. Do not push anything, and do not open issues or PRs.
- Both sides use the same environment and GPUs. Only the worktree changes (`base` vs `pr`).
- Before each run, check with `nvidia-smi` that 2 GPUs are free, then export `CUDA_VISIBLE_DEVICES` with them. Use a
  short private `RAY_TMPDIR`. Never stop other users' processes.
- If something fails, record the first error line and the first traceback (file:line), then move on. Do not try to fix
  it.

## 1. Setup
Any working ROLL CUDA environment is fine (torch CUDA, ray, pytest, diffusers). The venv A from the 2026-12-06 check
works.

```bash
export WORK=<disk with >= 5 GB free>/nv_x1_pr && mkdir -p $WORK && cd $WORK
git clone -b validation/nvidia-x1-pr-20261208 https://github.com/Madhustat/ROLL.git ROLL
git -C ROLL worktree add $WORK/base c8168eeb
git -C ROLL worktree add $WORK/pr   e2efd02c
git -C ROLL diff --stat c8168eeb e2efd02c   # must be: 1 file changed, 3 insertions(+), 1 deletion(-)
KIT=$WORK/ROLL/xpu_validation/nvidia_x1_pr_20261208
```

## 2. Run (one side at a time)
```bash
export RAY_TMPDIR=/tmp/rx1_$USER
bash $KIT/run_x1_nvidia.sh $WORK/base base
bash $KIT/run_x1_nvidia.sh $WORK/pr   pr
```

For each side, the script runs:
1. **The repo's own diffusion unit tests:** `tests/pipeline/test_dmd_pipeline.py` and `test_ode_distillation.py`.
2. **Route table** (`x1_route_table.py`): ROLL's `_build_routes` on 4 layouts, with `supports_tensor_ipc` forced to
   True and then False. It uses no GPU.
3. **Real transfers** (`x1_transfer_check.py`): the real `TensorTransferGroup` (route setup, NCCL groups, `transfer()`)
   with Ray actors on GPU 0 and GPU 1. It runs 104 payloads per layout (bf16/fp32, DMD-sized shapes) and checks each by
   sha256, dtype, shape and device. The layouts are:
   - colocated [0,1]->[0,1] and single-GPU [0]->[0]: CUDA IPC routes;
   - separated [0]->[1] and crossed [0,1]->[1,0]: NCCL routes.

## 3. Pass rule
- pytest: the same pass count on both sides, and no new failures on `pr`.
- Route table: the `supports_tensor_ipc=True` rows are **identical** on both sides. That proves CUDA routing is
  unchanged. The `False` rows are expected to differ: same-GPU pairs become `collective` on `pr`. That is the XPU fix.
- Real transfers: on both sides, every layout reports `104/104 transfers exact`, with the same route kinds (`IPC` for
  same-GPU pairs, `collective` for cross-GPU pairs) and `RESULT PASS`.

## 4. Already done on NVIDIA (no need to repeat)
On 2026-12-08, the same 3-line change was compared end to end inside the combined validation branch, on 2 x A100
(runs X1-X3):
- DMD colocated (`2 CUDA IPC routes`);
- ODE colocated;
- ODE split (`1 NCCL route`).

Identical route lines and losses on both sides: **no change**.

## 5. Report (one markdown file)
1. Environment: python, torch, CUDA, NCCL, GPU model and memory, ray.
2. `git diff --stat` output.
3. A table with one row per check (pytest, route table, real transfers). For each side, give the result line and say
   **identical** or **differs** (quote the difference).
4. Anything unexpected, quoted from the logs.

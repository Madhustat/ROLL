# X1 on XPU: before / after results (2026-12-08)

Hardware: 2 x Intel Arc Pro B70 (32 GB). Software: PyTorch XPU, oneCCL 2022.0.0,
`CCL_SYCL_ALLREDUCE/ALLGATHERV_SIMPLE_THRESHOLD=8G`. GPU health was checked before and after every run, and there were
0 xe faults.

- Before = `c8168eeb` (PR #526).
- After = `e2efd02c` (PR #526 + X1). The diff is 1 file, +3/-1.

## 1. X1 checks: PR head only, no VeOmni
| Check | Before | After |
|---|---|---|
| `tests/pipeline/test_dmd_pipeline.py` + `test_ode_distillation.py` | 31 passed | 31 passed |
| Route table, `supports_tensor_ipc=True` (CUDA) | colocated IPC,IPC; separated collective; mixed IPC,collective; crossed collective,collective | **identical** |
| Route table, `supports_tensor_ipc=False` (XPU) | colocated IPC,IPC; mixed IPC,collective | colocated collective,collective; mixed collective,collective |
| Real `TensorTransferGroup` transfers, colocated [0,1]->[0,1] | **FAIL** at transfer 0: `RuntimeError: _share_fd_: only available on CPU` | **104/104 exact** over XCCL |
| Same, single-GPU [0]->[0] | **FAIL**, same error | **104/104 exact** |
| Same, separated [0]->[1] | 104/104 exact | 104/104 exact |
| Same, crossed [0,1]->[1,0] | 104/104 exact | 104/104 exact |

Transfer payloads:
- 104 per layout, bf16 and fp32;
- shapes (1,3,16,32,56), (1,21,16,60,104), (2,512,4096), (1,16,3,32,56);
- each checked by sha256, dtype, shape and device;
- source slots were released afterwards (0 MiB left).

Scripts: `x1_route_table.py`, `x1_transfer_check.py`.

## 2. End to end: Wan2.1-1.3B colocated
Test-only stack on both sides: #526 + #527 + #530 + #524 + VeOmni-compat commits. VeOmni with XPU support needs the
VeOmni-compat commits, which are a separate PR. The two sides differ only in X1.

| Case | Before | After |
|---|---|---|
| DMD (`dmd_wan_2xpu`, generator / fake / real score share both XPUs) | 4 groups `2 CUDA IPC routes`, then **FAIL** at the first transfer: `_share_fd_: only available on CPU` | 4 groups `0 CUDA IPC routes and 2 NCCL routes` (XCCL); **6/6 steps**; generator loss 0.4277 (step 1), 0.5628 (step 6) |
| ODE distillation (`xode_coloc_small_cpuoff`, teacher + student share both XPUs, `gpu_tensor_transfer: true`) | **FAIL**, same error | `0 CUDA IPC routes and 2 NCCL routes`; **2/2 steps**; student loss 0.4961, 0.1928 |
| ODE reference, same head, `gpu_tensor_transfer: false` | - | 0.4968, 0.1942 (matches the run above) |

Earlier XPU runs of the same change (12-08):
- DMD 8/8 full passes, generator loss step 1 0.4276-0.4299;
- ODE 3/3;
- the CPU-staging alternative fails ODE 2/2.

## 3. NVIDIA
- Already done on 12-08, the same change on 2 x A100 (X1-X3): identical routes and losses.
- PR-shaped check: `NVIDIA_X1_PR_AGENT_PROMPT.md` (pending).

# G1 (`1ee1b188`, fsdp2: find MoE experts in the first sparse layer): regression check, 2026-12-07

Code: base = ROLL `3e459903`; G1 = `3e459903` + `1ee1b188` only (1 file, +3/-2). Configs are byte-identical on both
sides. XPU 2x B70, oneCCL 2022.0.0, SIMPLE thresholds, no other CCL settings. 0 GPU faults, health OK after every run.
Logs: `/madhu_Roll/roll_xpu_fsdp2_moe_diff_20261204/runs/g1_*`.

## CPU equivalence (measured, `g1_equivalence.py`, real transformers classes)
- all-sparse qwen3_moe and deepseek_v3 (`first_k_dense_replace=0`): the G1 lookup returns the same object as `layers[0].mlp.experts`
- dense-first variants (`mlp_only_layers=[0]`, `decoder_sparse_step=2`, `first_k_dense_replace=1`): old = AttributeError, G1 = first sparse layer
- every sparse layer's `experts.config` is the model config object, so setting `_experts_implementation` through any layer reaches all layers
- `num_experts` is the same on every sparse layer

## XPU A/B (measured)
| Case | Model | base | G1 |
|---|---|---|---|
| grouped_mm, ep_size 1 (`g1_dense_first_gmm_ep1` = `real_moe_sft_ep2` with ep_size 1, grouped_mm true) | qwen3-moe-tiny (dense layer 0) | **AttributeError** `'Qwen3MoeMLP' object has no attribute 'experts'`, `fsdp2_strategy.py:1229` | 200/200 steps; val 2.9919 -> 2.8489 (eager no-EP run `r3_sft_ep1`: 2.9919 -> 2.8495; EP2 `r3_sft_ep2`: -> 2.8500) |
| `q35_sft_ep2` (EP 2 + grouped_mm) | Qwen3.5-35B-A3B shrunk, all sparse | 10/10 | 10/10, **all 10 losses identical** to base and to the 12-04 run; step time 0.66-0.75 s both |
| `q35_sft_ep1` (grouped_mm, no EP) | Qwen3.5-35B-A3B shrunk, all sparse | 10/10 | 10/10, **all 10 losses identical**; step time 0.57-0.80 s both |

Step 1 time differs only by kernel-compile cache warmth.

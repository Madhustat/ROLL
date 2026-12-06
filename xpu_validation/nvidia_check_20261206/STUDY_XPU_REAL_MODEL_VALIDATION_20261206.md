# ROLL FSDP2-MoE and Qwen-Image diffusion on Intel XPU: real-model, real-reward validation (2026-12-05/06)

Hardware: 2x Intel Arc Pro B70 (32 GB each), 125 GB host RAM.
Software: torch 2.14.0+xpu, vLLM 0.31.0 (XPU), vllm_omni 0.31.0rc1, transformers 5.17.0, diffusers 0.43, oneCCL 2022.0.0
(preloaded).

This round answers three questions:
- Do the MoE pipelines actually train with a real model and a real reward?
- Does the diffusion reward path work with the real model and the real judge?
- What changes does each case need?

Every number below is **measured** from the run logs in `runs/<tag>/`. Statements from reading code are marked *(code)*.
Health check before/after every run; all runs below had 0 xe GPU faults unless stated.

## 1. What worked, what did not

### 1.1 MoE (real model `PrimeIntellect/qwen3-moe-tiny`: 24 layers, 16 experts, top-4, layer 0 dense)
Reward = similarity of the `<reversed_text>` answer to the ground truth (Reverse-Text-RL, real task).

| Case | Run | Result | Evidence |
|---|---|---|---|
| RLVR, FSDP2, no EP | r1_rlvr | **WORKS, trains** | 8/8 steps, 32/32 samples used, grad_norm 2.7-3.3, vLLM-vs-trainer KL 1.1e-4, peak 23.4 GB |
| RLVR, FSDP2 + EP=2 | r2_rlvr_ep_d | **WORKS after 2 fixes** (3.1, 3.2) | 8/8 steps, grad_norm 2.8-3.3, KL 1.1e-4, peak 24.0 GB flat; 435 s vs 389 s without EP |
| RLVR learning, 24 steps, lr 5e-5 | r5_rlvr_learn | **WORKS, reward rises** | mean score 0.257 (first 8 steps) -> 0.274 (last 8), slope +0.001/step (~3 standard errors); KL stays 7e-5-1.3e-4 |
| SFT, Ulysses 2, EP=1 | r3_sft_ep1 | **WORKS, learns** | val loss 2.992 -> 2.850 over 10 evals, 1 epoch (200 steps), peak 9.6 GB |
| SFT, Ulysses 2, EP=2 | r3_sft_ep2 | **WORKS, matches EP=1** | val loss 2.992 -> 2.850, every eval within 0.001 of EP=1 |
| Agentic (Sokoban, stock env) | r4_ag_sok | **Runs, does NOT learn** | 6/6 steps but every episode scores -2.5, so advantage = 0 and grad_norm = 0 |
| Agentic, real dense **Qwen2.5-0.5B-Instruct** (Sokoban, lr 1e-5, 20 steps planned) | r7_ag_d05_c | **LEARNING VISIBLE, stopped at step 9** | first successful episodes (max 0.2) from step 2, grad_norm 0.5-3.1, mean score -2.5 (steps 0-1) up to -0.5 to -2.2 (steps 4-8), KL 4-9e-4; step 9 vLLM wake OOM while trainer device memory grew ~1 GB/step (likely the 3.2 leak through Ulysses) |
| Agentic, Qwen2.5-0.5B-Instruct, **Ulysses 1**, no PT2PT setting | r7_ag_d05_u1 | **WORKS 20/20, trains when signal exists; NO reward gain in 20 steps** | 0 faults, peak 24.0 GB, trainer device memory flat (2.3/3.8/3.8 GB). In 9 of 20 steps an episode succeeds (max 0.2) and grad_norm is 0.3-5.7; in the other 11 every episode fails and grad = 0. Mean score is -2.466 over the first 5 steps and the last 5. KL 2e-4-2.5e-3. Ulysses 2 (r7_ag_d05_c) grew ~1 GB/step and OOMed at step 9, so the leak is reached through Ulysses all_to_all as well |
| Agentic (FrozenLake) | r4_ag_fl | **Runs, does NOT learn; OOM at step 5** | every episode -0.1 (format penalty), grad 0; vLLM wake_up OOM at gpu_memory_utilization 0.7 (peak 32.6 GB) |

Why agentic does not learn: the tiny model never produces the action format, so all scores in a group are equal. This is a
property of the model, not of the code. The gradient path itself was proven earlier with the verify config
(`v_q3_agentic_train.yaml`: entropy term on, grad > 0). **Demonstrating agentic reward improvement needs a model that can
follow the action format**; none that fits next to the trainer on 2x32 GB is available locally (see section 6).

Qwen3.5-MoE: there is no small real Qwen3.5-MoE checkpoint. The earlier shrunk-model SFT (c9, loss and grad finite, save
every 5 steps) is the evidence.

### 1.2 Qwen-Image (real `Qwen/Qwen-Image` 20B + real `Qwen/Qwen3-VL-8B-Instruct` OCR judge)
| Case | Run | Result | Evidence |
|---|---|---|---|
| Rollout + OCR reward, 512x512, 20 steps | q1_real_roll_c | **WORKS, real non-zero reward** | 8 images, scores 0.0 / 0.07 / 0.2 / 1.0 (4 of 8 = 1.0); images are correct (e.g. "Forever Yours" engraved, score 1.0; runway without the requested text, 0.2). Images in `runs/q1_real_roll_c/dump/` |
| diff_nft LoRA training, real 20B | q2_real_nft, q2_real_nft_b | **NOT RUNNABLE on this machine (resources)** | see 1.3 |
| flow_grpo / diff_nft / rollout / geneval with shrunk models | c12-c15 (12-05) | WORKS (wiring) | real reward 0 on random weights (expected) |
| Gradient + weight-sync proof with a real reward (image brightness) | v1c_lr1, v2_nft (12-05) | WORKS | flow_grpo ratio 1.0000 with 1 update/step vs 0.85 control; LoRA in vLLM == checkpoint ema_lora bit-exact |
| diff_nft LoRA re-test after allocator change (3.4) | c13_nft_f | WORKS | identical to c13_nft_e: 3/3 steps, LoRA loaded at steps 0/1/2 |

### 1.3 Why real 20B Qwen-Image training does not fit 2x B70 + 125 GB host
- Layout A, vLLM-omni on 1 GPU with layerwise offload: the startup peak overran the host-RAM guard (15 GB free), with three loads at once:
  - the pinned host copy of the 39 GB transformer
  - the trainer's 39 GB rank-0 checkpoint load *(code: meta-tensor init, rank 0 loads)*
  - the 16 GB judge
- Layout B, vLLM-omni with tensor parallel 2: OOM at engine start (32.0 / 32.8 GB). The transformer blocks are split, but ROLL's
  pipeline builds the full Qwen2.5-VL text encoder (16 GB) on every rank *(code: `vllm_omni_qwen_image_adapter.py:114`)*.
  That gives 19.5 + 16 GB per card.
- Layout C, TP 2 plus vLLM-omni CPU offload of the text encoder: not attempted. The estimated host peak (~125 GB) is the whole box.

So training with the real model and the real reward is **untested on XPU**. The parts it is built from are each tested:
- real rollout with the real reward (q1)
- gradient and weight sync with a real reward function (v1c/v2)
- LoRA training loop (c13)

It needs either 4 GPUs, or 48 GB+ cards, or the NVIDIA run (section 7).

## 2. Open finding: agentic train/infer KL is ~300x RLVR
vLLM-vs-trainer KL in agentic runs is 0.02-0.05; RLVR is ~1e-4 on the same model and stack. 3-step A/B runs, one setting
changed each:

| Variant | Run | train_infer_kl |
|---|---|---|
| stock (fa2, Ulysses 2, packing, tiled MLP, expert patch) | r4_ag_sok | 0.014-0.057 |
| Ulysses 1 | r6_ag_u1 | 0.028-0.045 |
| tiled MLP off + expert patch off | r6_ag_notile | 0.029-0.051 |
| packing off (`use_remove_padding: false`) | r6_ag_nopad | 0.022-0.043 |
| vLLM prefix caching off | r6_ag_nopc | 0.038-0.045 |
| **single-turn episodes** (`max_actions_per_traj: 1`) | r6_ag_t1 | **0.00012-0.00014** |
| sdpa instead of fa2 (with packing on) | r6_ag_sdpa | 0.33-0.54 (sdpa cannot mask packed sequences; invalid combination) |

The gap only appears with multi-turn trajectories, and no XPU-side setting changes it. The proxy sends token ids, so the
context is token-identical *(code: `policy_proxy.py`, `traj_env_manager.py`)*. Root cause not found yet. Likely
device-independent: **confirm on NVIDIA with the same pair (multi-turn vs single-turn)** before treating it as a ROLL bug.
Nothing reported upstream (searched `train_infer_kl`, `infer_logprobs agentic`).

## 3. Bugs found this round

### 3.1 ROLL generic bug: EP / grouped_mm assume layer 0 is an MoE layer (PR candidate)
- Symptom: `AttributeError: 'Qwen3MoeMLP' object has no attribute 'experts'` in `_prepare_fsdp2_model` (run r2_rlvr_ep).
- Cause: `fsdp2_strategy.py` reads `layers[0].mlp.experts` in two places (the `_experts_implementation` switch and
  `apply_moe_ep`). Models with dense leading layers (`mlp_only_layers`, here layer 0) have no experts there. The EP loop
  just below already skips dense layers with `hasattr`.
- Fix (commit 113b162d, 3 lines): use the first layer that has experts. `experts.config` is the shared model config
  *(code: transformers `integrations/moe.py` sets `self.config = config`)*, so setting it once still covers every layer.
- Present on upstream main cbc9af84. No issue or PR upstream. Device-independent.

### 3.2 oneCCL: uneven all_to_all leaks the full buffer per call on XPU (env workaround; oneCCL issue candidate)
- Symptom: EP=2 RLVR ran 2 steps, then vLLM wake_up failed with "Failed to allocate physical memory" (r2_rlvr_ep_b).
  Trainer device memory outside the PyTorch pool grew ~6 GB per step.
- Standalone reproducer `tools/oneccl_alltoall_leak_repro.py` (2 ranks, fresh 64 MiB buffer per call, uneven splits):
  +64 MiB per call with our standard env.

  | oneCCL setting (one at a time) | Result |
  |---|---|
  | `CCL_ALLTOALL(V)=naive` / `scatter` | no effect |
  | `CCL_SYCL_ALLTOALL_TMP_BUF=1` | no effect |
  | `CCL_SYCL_ALLTOALL_SINGLE_NODE_ALGORITHM=0` | no effect |
  | `CCL_ZE_CACHE_OPEN_IPC_HANDLES_THRESHOLD=4` | repro bounded, but the real run hit `UR_RESULT_ERROR_DEVICE_LOST` + kernel `VM worker error: -114` after 1 step (r2_rlvr_ep_c; GPU recovered, health OK). **Do not use.** |
  | **`CCL_SYCL_PT2PT_ENABLE=0`** (or `CCL_SEND=direct CCL_RECV=direct`) | **flat for 20 calls, exact, 0 faults**; real EP=2 run passes 8/8 |

- Mechanism: torch-XCCL implements uneven `all_to_all_single` with grouped send/recv (`onecclGroupEnd` in the trace). oneCCL's SYCL point-to-point kernels open the peer buffer over IPC and never close it. This is the same open-IPC-handle cache that we fixed for allreduce and allgather with the 8G SIMPLE thresholds, which do not cover send/recv. Not reported upstream (oneCCL #212 is the separate stale-handle issue).
- **Use it only for expert-parallel runs, not as a global default.** A/B on the same code (same configs, one run with the setting and one without) gave identical
  metrics everywhere but a large slowdown:
  - Wan ODE: about 2% (26.5 to 27.2 s/step)
  - Wan DMD: 10-20% (2.30 to 2.73 s/step)
  - MoE SFT EP2: +33% (39 to 52 s train phase; run-to-run noise about 5%)
  - Qwen-Image flow_grpo: about 9x (train step 1.9 to 17.9 s)

  `CCL_SEND=direct CCL_RECV=direct` is worse (DMD 2.3 to 40 s/step; EP RLVR 539 s vs 435 s).
- **Safety warning:** a 0.5B dense agentic run (Ulysses 2) with `CCL_SYCL_PT2PT_ENABLE=0` faulted XPU1 at 02:30:57 on 12-06
  (r7_ag_d05_p): page faults, a ccs CAT error, an engine reset, and `DEVICE_LOST` in actor_train-1. Health was OK on two checks
  afterwards. The real-MoE agentic runs with the same setting had passed. It is proven only for the EP=2 RLVR case.

### 3.3 vllm_omni 0.31 port (12-05, commit 64bcc27a): see REPORT_XPU_MOE_DIFFUSION_20261205.md section 2.2
10 items. Two are XPU-specific (sleep-mode allocator, `_set_allocator_settings` guard); the rest come from vllm_omni 0.31,
diffusers 0.43 and Pillow 13 API changes and are needed on any device.

### 3.4 Allocator change, simplified (commit eac60954)
vllm-omni main already uses vLLM's platform factory (`vllm.device_allocator.get_mem_allocator_instance`). Its earlier PR #4495
was closed unmerged, and 0.31.0rc1 still hardcodes `CuMemAllocator`. ROLL now calls the factory, which has no XPU branch, and
patches the vllm_omni hook only where the hook still exists. **No vllm-omni PR is needed.**

## 4. All changes, by category

### 4.1 Environment / libraries (separate overlay venvs; nothing in venv_full changed)
| Change | Why | Needed for |
|---|---|---|
| vllm-omni 0.31.0rc1 (+ aenum, torchsde, cache_dit, janus, x_transformers, Levenshtein, rapidfuzz) | ROLL pins 0.18, no build for vLLM 0.31/XPU | Qwen-Image |
| peft 0.18.1 (overlay only) | diffusers 0.43 needs peft >= 0.17 | Qwen-Image LoRA |
| mmcv 2.1.0 source build with `-std=c++20`, mmdet 3.3.0, mmengine 0.10.7, open_clip 4.2.2, clip-benchmark 1.7.0, scipy 1.14.1, scikit-learn 1.5.2, `openlm_hub` stub | geneval reward; torch 2.14 headers need C++20; scipy 1.18 needs numpy 2; assets come from Alibaba's internal hub | geneval |
| `CCL_SYCL_ALLREDUCE_SIMPLE_THRESHOLD=8G`, `CCL_SYCL_ALLGATHERV_SIMPLE_THRESHOLD=8G` (existing) | oneCCL IPC-cache leak, allreduce/allgather | all 2-GPU runs |
| **`CCL_SYCL_PT2PT_ENABLE=0` (new, EP runs only)** | 3.2, send/recv and all_to_all leak | EP with vLLM colocated; not a global default (slowdowns, one GPU fault in Ulysses agentic) |
| oneCCL 2022.0.0 preload (existing rule) | 2022.1.2 hangs, 2022.2.0 gives wrong data in our earlier tests | all |
| `DIFFUSION_ATTENTION_BACKEND=TORCH_SDPA`, short run tags (zmq IPC path <= 107 chars) | vllm_omni on XPU | Qwen-Image |

### 4.2 Settings (size reductions only; algorithm settings kept as in the examples)
| Setting | Value used | Note |
|---|---|---|
| model | real tiny MoE / real Qwen-Image / real Qwen3-VL-8B; shrunk 2-layer models only for wiring tests | |
| steps, batch, lengths | 8-24 steps, rollout_batch 8, prompt/response 128 (RLVR); SFT 1 epoch of 200 rows, seq 512 | |
| images | 512x512, 10-20 denoising steps | stock example is 1024x1024 |
| vLLM `gpu_memory_utilization` | agentic: stock 0.7 passed 6/6 steps on Sokoban (peak 32.6 GB) but hit a wake_up OOM at step 5 on FrozenLake; **0.6 recommended** (6 runs of 3 steps each passed, peak 27.0 GB). Qwen3-VL-8B judge alone on a GPU: 0.8 | judge at 0.6 measured -0.44 GiB KV cache |
| Qwen-Image vLLM placement | 1 replica on XPU0 + `enable_layerwise_offload: true`; judge on XPU1 | 39 GB transformer > 32 GB card |
| RLVR masks | **kept stock**. With random shrunk models they drop every sample (12-05 finding); with the real model 32/32 samples pass | do not disable masks with a real model |

Functionality not changed by any setting: same pipelines, same losses, advantage estimators, masks, EP/Ulysses/FSDP2 paths,
sleep/wake, weight sync and LoRA sync.

### 4.3 XPU-specific enablement (PR candidates to alibaba/ROLL)
| # | Change | Where | Status |
|---|---|---|---|
| X1 | XPU platform, explicit device placement, Ulysses on XPU | c8168eeb, e0f1a783, f912d525 | already Madhustat PRs (merged into our base per the working rule) |
| X2 | CPU transport fallback when CUDA IPC is unavailable (diffusion) | 42bc42bc | ready |
| X3 | skip `_set_allocator_settings` when the platform lacks it | 421f9fe9 | ready |
| X4 | platform sleep-mode allocator for vllm_omni (via vLLM factory) | 64bcc27a + eac60954 | part of the vllm_omni 0.31 port PR |
| X5 | XPU env doc: `CCL_SYCL_PT2PT_ENABLE=0` + SIMPLE thresholds for 2-GPU XPU | docs only | candidate for the XPU section of the docs |

### 4.4 Generic bugs (any device; PR candidates after the NVIDIA check)
| # | Bug | Fix | Upstream |
|---|---|---|---|
| G1 | EP/grouped_mm crash on MoE with dense first layer | 113b162d (3.1) | none found; **strong PR candidate** |
| G2 | vllm_omni 0.31 API changes (frontend sleep state blocks generate, list prompt, envelope, sleep kwarg, MASTER_PORT, load_weights, LoRA `to_out`) | 64bcc27a | ROLL pins 0.18; PR when ROLL moves to 0.31 |
| G3 | diffusers 0.43 dropped `txt_seq_lens` | 64bcc27a (signature guard) | none found |
| G4 | Pillow 13 crop with a numpy box (geneval) | 64bcc27a | none found |
| G5 | SFT pipeline overrides `training_args.max_steps` with the epoch length | not changed (note only) | behaviour, not a crash; confirm intent before filing |
| G6 | agentic multi-turn train/infer KL ~0.03 | open (section 2) | confirm on NVIDIA first |
| G8 | `wrap_embeddings`/`wrap_lm_output: true` with a tied-embedding model (e.g. Qwen2.5-0.5B) fails in FSDP2: "shared with a parameter already managed by another FSDP group" | commit 8d99fcce (branch: 7cb2bd17): when the embedding and lm_head weights are the same tensor, leave both to the root FSDP wrap (`fsdp_utils.py`, +4 lines). **Measured:** tied 0.5B with both wraps true, 3/3 steps, grad 2.73, no error (g8_tied_fix); untied regression q3_sft_ep2 bit-identical to the pre-fix run (losses, grads, val 12.2863/12.1674, same 4 wrapped modules; g8_untied_sft) | none found |
| G7 | sdpa + `use_remove_padding: true` gives wrong log-probs silently (KL 0.3-0.5) | none yet (config guard would help) | confirm on NVIDIA |
| O1 | oneCCL send/recv IPC handle leak | env workaround | oneCCL issue candidate (extend the unfiled IPC-cache draft) |

## 5. Commits (local only, nothing pushed)
- Combined branch for NVIDIA `xpu-work/nvidia-check-20261206` @ 7cb2bd17 (worktree `wt_nvcheck`, from omni031-port, cherry-picked with -x):
  1ee1b188 (G1), be2196a7 + 1f5800f6 (configs), 7cb2bd17 (G8), on top of the port commits 64bcc27a / eac60954 and the
  earlier branch (VeOmni compat f8eb9eb8 / 57eb87da / 3e459903, d84f743f, CPU transport 42bc42bc, merged PRs) on cbc9af84.
- Each fix reverts cleanly on its own (tested on a fresh clone with `make_worktrees.sh`; each revert changes only its own files).
- Original branches: `ROLL` `xpu-work/20261204` (113b162d G1, dbdd98b4, 44ec3538, 8d99fcce G8); `ROLL_omni031`
  `xpu-work/omni031-port` @ 73a6f4b8.
- NVIDIA kit `nvidia_kit_20261206/`: `roll_nvidia_check_20261206.bundle`, `NVIDIA_CHECK_FIXES_REGRESSION_20261206.md`
  (generic-bug repro, per-fix regression A/B, G5/G6/G7), `NVIDIA_PROMPT_REAL_MODEL_20261206.md` (real-model cases).

## 6. Not covered and why
- Agentic reward improvement: no format-following MoE model fits locally. Qwen3-30B-A3B (real) needs more than 2x32 GB next to
  the trainer.
- Real 20B Qwen-Image training: see 1.3.
- Multi-node configs.

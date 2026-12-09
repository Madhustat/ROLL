"""ROLL WanDiffusionAdapter -> VeOmni's real Wan forward (per version) on a tiny seeded diffusers Wan model, CPU, no SP."""
import os, sys, torch
import torch.distributed as dist
os.environ.update(MASTER_ADDR="127.0.0.1", MASTER_PORT=str(29700 + os.getpid() % 200), RANK="0", WORLD_SIZE="1", LOCAL_RANK="0")
dist.init_process_group("gloo")
from veomni.distributed import parallel_state as ps
(getattr(ps, "init_parallel_state", None) or ps._init_parallel_state)(dp_size=1, dp_shard_size=1, dp_mode="ddp", device_type="cpu")
from diffusers import WanTransformer3DModel as DiffusersWan
DIFFUSERS_FORWARD = DiffusersWan.forward                     # unpatched, kept for the reference
from veomni.models.diffusers.wan_t2v.wan_transformer.modeling_wan_transformer import (
    WanTransformer3DModel as VeOmniWan, apply_veomni_wan_transformer_patch)
apply_veomni_wan_transformer_patch()                          # what VeOmni's registry does when it builds Wan
from roll.pipeline.diffusion.models.wan.wan_adapter import WanDiffusionAdapter
import roll.pipeline.diffusion.models.wan.wan_adapter as wa
wa.register_fsdp_forward_method = lambda *a, **k: None   # model is not FSDP-wrapped in this CPU check

class TinyVeOmniWan(DiffusersWan):
    forward = VeOmniWan.forward          # VeOmni's per-sample dispatch, calling diffusers' forward per sample

torch.manual_seed(0)
cfg = dict(patch_size=(1, 2, 2), num_attention_heads=2, attention_head_dim=8, in_channels=4, out_channels=4,
           text_dim=16, freq_dim=16, ffn_dim=32, num_layers=2, rope_max_seq_len=32)
model = TinyVeOmniWan(**cfg).eval(); model.uses_veomni_native_forward = True
ref_model = DiffusersWan(**cfg).eval(); ref_model.load_state_dict(model.state_dict())

B, Fr, Ch, H, Wd, L = 2, 3, 4, 8, 8, 5
g = torch.Generator().manual_seed(1)
latents = torch.randn(B, Fr, Ch, H, Wd, generator=g)              # ROLL layout (batch, frames, channels, H, W)
prompt = {"prompt_embeds": torch.randn(B, L, 16, generator=g)}
timestep = torch.tensor([300.0, 700.0])

out = {}
adapter = WanDiffusionAdapter(transformer=model)
with torch.no_grad():
    for name, fn in [("forward_step", lambda: adapter.forward_step(latents=latents, prompt=prompt, timestep=timestep).flow_pred),
                     ("extract_features", lambda: adapter.extract_features(latents=latents, prompt=prompt, timestep=timestep))]:
        try:
            out[name] = fn(); print(f"{name}: OK shape={tuple(out[name].shape)} finite={bool(torch.isfinite(out[name]).all())}")
        except Exception as e:
            print(f"{name}: FAIL {type(e).__name__}: {str(e).splitlines()[0][:150]}")
    # reference: plain diffusers forward, one sample at a time (what old VeOmni did by iterating the batch)
    ref = torch.cat([DIFFUSERS_FORWARD(ref_model, hidden_states=latents[b:b+1].permute(0, 2, 1, 3, 4), timestep=timestep[b:b+1],
                               encoder_hidden_states=prompt["prompt_embeds"][b:b+1], return_dict=False)[0]
                     for b in range(B)]).permute(0, 2, 1, 3, 4)
    if "forward_step" in out:
        d = (out["forward_step"] - ref).abs().max().item()
        print(f"forward_step vs per-sample diffusers reference: max abs diff {d:.3e} -> {'IDENTICAL' if d == 0 else ('MATCH' if d < 1e-5 else 'MISMATCH')}")
torch.save({k: v for k, v in out.items()}, sys.argv[1]); dist.destroy_process_group()

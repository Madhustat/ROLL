"""Run ROLL's real VeOmniInferStrategy._build_diffusion_model up to the model build and report whether the ops config VeOmni receives is accepted (CPU)."""
import os
from types import SimpleNamespace
import veomni.models.auto as auto
import roll.distributed.strategy.veomni_strategy as vs

class Reached(Exception):
    pass

def capture(**kwargs):
    raise Reached(kwargs["ops_implementation"])

print("veomni:", os.path.dirname(auto.__file__))
auto.build_foundation_model = capture
vs.download_model = lambda path: path
vs.current_platform = SimpleNamespace(device_type="cpu")
fake = SimpleNamespace(
    dp_mode="ddp",
    worker_config=SimpleNamespace(
        model_args=SimpleNamespace(model_name_or_path="/nonexistent", attn_implementation="fa2"),
        strategy_args=SimpleNamespace(strategy_config={}),
    ),
)
try:
    vs.VeOmniInferStrategy._build_diffusion_model(fake, mixed_precision=None, model_init_dtype="bfloat16")
    print("ops: FAIL returned without reaching build_foundation_model")
except Reached as r:
    ops = r.args[0]
    mlp = {k: getattr(ops, k) for k in ("swiglu_mlp_implementation", "gated_mlp_implementation") if hasattr(ops, k)}
    print(f"ops: OK OpsImplementationConfig accepted; mlp field {mlp}")
except Exception as e:
    print(f"ops: FAIL {type(e).__name__}: {str(e)[:150]}")

"""Prepare Jackmin108/debug-moe-0.5B for the native transformers Qwen3-MoE class.

The checkpoint is saved in torchtitan layout and its expert weights are all zero. Output 1 (`-native`) only renames
and concatenates keys; output 2 (`-native-expinit`) additionally re-initializes expert weights N(0, 0.02), seed 1234.
usage: prepare_public_moe.py <downloaded checkpoint dir> <output models dir>
"""
import hashlib
import json
import re
import shutil
import sys
from pathlib import Path

import torch
from safetensors.torch import load_file, save_file

src, out = Path(sys.argv[1]), Path(sys.argv[2])
state = load_file(src / "model.safetensors")
native = {}
for key, value in state.items():
    m = re.match(r"(model\.layers\.\d+\.mlp)\.(experts\.w[123]|router\.gate\.weight)$", key)
    if not m:
        native[key] = value
    elif m[2] == "router.gate.weight":
        native[f"{m[1]}.gate.weight"] = value
    elif m[2] == "experts.w1":
        native[f"{m[1]}.experts.gate_up_proj"] = torch.cat([value, state[f"{m[1]}.experts.w3"]], dim=1)
    elif m[2] == "experts.w2":
        native[f"{m[1]}.experts.down_proj"] = value

generator = torch.Generator().manual_seed(1234)
expinit = {k: ((torch.randn(v.shape, generator=generator) * 0.02).to(v.dtype) if ".mlp.experts." in k else v)
           for k, v in sorted(native.items())}
config = json.loads((src / "config.json").read_text())
config.pop("auto_map", None)
for name, weights in (("debug-moe-0.5B-native", native), ("debug-moe-0.5B-native-expinit", expinit)):
    d = out / name
    d.mkdir(parents=True, exist_ok=True)
    for f in src.iterdir():
        if f.is_file() and f.name not in ("model.safetensors", "config.json", "configuration_qwen3_moe.py", "modeling_qwen3_moe.py"):
            shutil.copy(f, d / f.name)
    (d / "config.json").write_text(json.dumps(config, indent=2))
    save_file({k: v.contiguous() for k, v in weights.items()}, d / "model.safetensors", metadata={"format": "pt"})
    print(d)

sha = lambda t: hashlib.sha256(t.contiguous().view(torch.uint8).numpy().tobytes()).hexdigest()
changed = sorted(k for k in expinit if not torch.equal(expinit[k], native[k]))
manifest = {"source": str(src), "seed": 1234, "init": "normal(0, 0.02) for *.mlp.experts.*", "changed_tensors": changed,
            "non_expert_tensors_unchanged": all(torch.equal(expinit[k], native[k]) for k in native if k not in changed),
            "non_expert_sha256": {k: sha(v) for k, v in native.items() if k not in changed}}
(out / "debug-moe-0.5B-native-expinit" / "reinit_manifest.json").write_text(json.dumps(manifest, indent=1))
print(f"changed tensors: {len(changed)}; non-expert tensors unchanged: {manifest['non_expert_tensors_unchanged']}")

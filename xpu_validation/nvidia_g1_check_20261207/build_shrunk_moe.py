"""Build random-init shrunk copies of public MoE models: same config.json, fewer layers and experts.

Usage: python build_shrunk_moe.py <public_cfg_dir> <out_dir> <num_layers>
"""
import sys

import torch
import transformers
from transformers import AutoConfig, AutoTokenizer

src, out, layers = sys.argv[1], sys.argv[2], int(sys.argv[3])
cfg = AutoConfig.from_pretrained(src)
text = getattr(cfg, "text_config", cfg)
text.num_hidden_layers = layers
text.num_experts = 8
text.num_experts_per_tok = 2
if getattr(text, "layer_types", None):
    text.layer_types = text.layer_types[:layers]
if hasattr(text, "mlp_only_layers"):
    text.mlp_only_layers = []
vision = getattr(cfg, "vision_config", None)
if vision is not None and hasattr(vision, "depth"):
    vision.depth = 2
    if hasattr(vision, "fullatt_block_indexes"):
        vision.fullatt_block_indexes = [1]
arch = getattr(transformers, cfg.architectures[0])
torch.manual_seed(0)
model = arch._from_config(cfg, torch_dtype=torch.bfloat16)
model.save_pretrained(out)
AutoTokenizer.from_pretrained(src).save_pretrained(out)
n = sum(p.numel() for p in model.parameters())
print(f"{cfg.architectures[0]} layers={layers} experts=8 top2 params={n / 1e9:.3f}B -> {out}")

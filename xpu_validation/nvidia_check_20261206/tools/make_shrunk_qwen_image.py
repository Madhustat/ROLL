"""Build shrunk random-init Qwen-Image (transformer + text encoder) and Qwen3-VL judge from the real configs.

Width is kept; only depth is reduced. Tokenizer, scheduler, VAE and processor files are the real ones.
"""
import argparse
import json
import os
import shutil

import torch

p = argparse.ArgumentParser()
p.add_argument("--src_image", required=True)
p.add_argument("--src_judge", required=True)
p.add_argument("--dst_image", required=True)
p.add_argument("--dst_judge", required=True)
p.add_argument("--layers", type=int, default=2)
a = p.parse_args()
torch.manual_seed(0)


def copy_tree_except(src, dst, skip_dirs=()):
    os.makedirs(dst, exist_ok=True)
    for name in os.listdir(src):
        s, d = os.path.join(src, name), os.path.join(dst, name)
        if name in skip_dirs:
            continue
        if os.path.isdir(s):
            shutil.copytree(s, d, dirs_exist_ok=True)
        else:
            shutil.copy2(s, d)


# Qwen-Image: real VAE / tokenizer / scheduler, shrunk transformer + text encoder
copy_tree_except(a.src_image, a.dst_image, skip_dirs=("transformer", "text_encoder"))

from diffusers import QwenImageTransformer2DModel

tcfg = QwenImageTransformer2DModel.load_config(os.path.join(a.src_image, "transformer"))
print("transformer num_layers", tcfg["num_layers"], "->", a.layers)
tcfg["num_layers"] = a.layers
transformer = QwenImageTransformer2DModel.from_config(tcfg).to(torch.bfloat16)
transformer.save_pretrained(os.path.join(a.dst_image, "transformer"))
print("transformer params", sum(x.numel() for x in transformer.parameters()) / 1e9, "B")
del transformer

from transformers import AutoConfig, AutoModelForImageTextToText, Qwen2_5_VLForConditionalGeneration

ecfg = AutoConfig.from_pretrained(os.path.join(a.src_image, "text_encoder"))
text_cfg = getattr(ecfg, "text_config", ecfg)
print("text_encoder layers", text_cfg.num_hidden_layers, "vision depth", ecfg.vision_config.depth, "->", a.layers)
text_cfg.num_hidden_layers = a.layers
if hasattr(ecfg, "num_hidden_layers"):
    ecfg.num_hidden_layers = a.layers
ecfg.vision_config.depth = a.layers
ecfg.vision_config.fullatt_block_indexes = [i for i in ecfg.vision_config.fullatt_block_indexes if i < a.layers] or [a.layers - 1]
encoder = Qwen2_5_VLForConditionalGeneration._from_config(ecfg, torch_dtype=torch.bfloat16)
encoder.save_pretrained(os.path.join(a.dst_image, "text_encoder"))
shutil.copy2(os.path.join(a.src_image, "text_encoder", "generation_config.json"), os.path.join(a.dst_image, "text_encoder"))
print("text_encoder params", sum(x.numel() for x in encoder.parameters()) / 1e9, "B")
del encoder

# Qwen3-VL judge: real tokenizer / processor, shrunk weights
copy_tree_except(a.src_judge, a.dst_judge)
for f in os.listdir(a.dst_judge):
    if f.endswith(".safetensors") or f.endswith(".safetensors.index.json"):
        os.remove(os.path.join(a.dst_judge, f))
jcfg = AutoConfig.from_pretrained(a.src_judge)
print("judge text layers", jcfg.text_config.num_hidden_layers, "vision depth", jcfg.vision_config.depth, "->", a.layers)
jcfg.text_config.num_hidden_layers = a.layers
jcfg.vision_config.depth = a.layers
if hasattr(jcfg.vision_config, "deepstack_visual_indexes"):
    jcfg.vision_config.deepstack_visual_indexes = [i for i in jcfg.vision_config.deepstack_visual_indexes if i < a.layers]
judge = AutoModelForImageTextToText.from_config(jcfg, torch_dtype=torch.bfloat16)
judge.save_pretrained(a.dst_judge)
print("judge params", sum(x.numel() for x in judge.parameters()) / 1e9, "B")
print(json.dumps({"image": a.dst_image, "judge": a.dst_judge}))

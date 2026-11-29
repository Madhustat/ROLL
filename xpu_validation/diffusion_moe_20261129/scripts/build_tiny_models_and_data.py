"""Build the two tiny random-init models and the 256-row CodeAlpaca subset used by the SFT resume checks."""
import json
import sys

import torch
from transformers import AutoTokenizer, Qwen3Config, Qwen3ForCausalLM, Qwen3MoeConfig, Qwen3MoeForCausalLM

out, tok_path, alpaca = sys.argv[1], sys.argv[2], sys.argv[3]  # out dir, Qwen3-0.6B path, code_alpaca_20k.json
tok = AutoTokenizer.from_pretrained(tok_path)
common = dict(vocab_size=len(tok), hidden_size=256, num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=2, head_dim=64,
              max_position_embeddings=4096, tie_word_embeddings=False, torch_dtype="bfloat16", bos_token_id=tok.bos_token_id,
              eos_token_id=tok.eos_token_id)
torch.manual_seed(0)
moe = Qwen3MoeForCausalLM(Qwen3MoeConfig(**common, intermediate_size=512, moe_intermediate_size=256, num_experts=4, num_experts_per_tok=2,
                                         decoder_sparse_step=1, norm_topk_prob=True, output_router_logits=True,
                                         router_aux_loss_coef=0.01, mlp_only_layers=[])).to(torch.bfloat16)
torch.manual_seed(0)
dense = Qwen3ForCausalLM(Qwen3Config(**common, intermediate_size=512)).to(torch.bfloat16)
for name, m in (("tiny-qwen3-moe-2l-256h-4e-top2", moe), ("tiny-qwen3-dense-2l-256h", dense)):
    m.save_pretrained(f"{out}/models/{name}")
    tok.save_pretrained(f"{out}/models/{name}")
rows = json.load(open(alpaca))
keep = [r for r in rows if len(tok(r["instruction"] + "\n" + r["input"] + "\n" + r["output"])["input_ids"]) <= 80]
json.dump(keep[:256], open(f"{out}/data/code_alpaca_256.json", "w"))

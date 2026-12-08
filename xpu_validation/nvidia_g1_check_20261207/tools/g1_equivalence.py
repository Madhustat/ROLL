"""CPU only. For tiny real transformers MoE models, compare ROLL's old lookup (layers[0].mlp.experts) with the G1 lookup."""
import torch
from transformers import Qwen3MoeConfig, Qwen3MoeForCausalLM, DeepseekV3Config, DeepseekV3ForCausalLM

small = dict(hidden_size=64, intermediate_size=64, moe_intermediate_size=32, num_attention_heads=4, num_key_value_heads=2,
             num_hidden_layers=4, vocab_size=128)
cases = {
    "qwen3_moe all sparse": (Qwen3MoeForCausalLM, Qwen3MoeConfig(**small, num_experts=8, num_experts_per_tok=2, mlp_only_layers=[])),
    "qwen3_moe sparse_step=2 (layers 1,3 sparse)": (Qwen3MoeForCausalLM, Qwen3MoeConfig(**small, num_experts=8, num_experts_per_tok=2, decoder_sparse_step=2)),
    "qwen3_moe mlp_only_layers=[0]": (Qwen3MoeForCausalLM, Qwen3MoeConfig(**small, num_experts=8, num_experts_per_tok=2, mlp_only_layers=[0])),
    "deepseek_v3 first_k_dense_replace=0": (DeepseekV3ForCausalLM, DeepseekV3Config(**small, n_routed_experts=8, num_experts_per_tok=2, first_k_dense_replace=0, n_group=1, topk_group=1, kv_lora_rank=16, q_lora_rank=16, qk_rope_head_dim=8, qk_nope_head_dim=8, v_head_dim=16)),
    "deepseek_v3 first_k_dense_replace=1": (DeepseekV3ForCausalLM, DeepseekV3Config(**small, n_routed_experts=8, num_experts_per_tok=2, first_k_dense_replace=1, n_group=1, topk_group=1, kv_lora_rank=16, q_lora_rank=16, qk_rope_head_dim=8, qk_nope_head_dim=8, v_head_dim=16)),
}
for name, (cls, cfg) in cases.items():
    torch.manual_seed(0)
    model = cls(cfg)
    layers = model.model.layers
    sparse = [i for i, l in enumerate(layers) if hasattr(l.mlp, "experts")]
    new = next(layer.mlp.experts for layer in layers if hasattr(layer.mlp, "experts"))
    try:
        old = layers[0].mlp.experts
        old_res = "same object as G1" if old is new else "DIFFERENT object"
    except AttributeError as e:
        old_res = f"AttributeError: {e}"
    cfg_shared = all(layers[i].mlp.experts.config is new.config for i in sparse)
    cfg_is_model_cfg = new.config is model.config
    n_exp = {layers[i].mlp.experts.num_experts for i in sparse}
    # effect of setting the implementation through the G1 handle, seen from every sparse layer
    new.config._experts_implementation = "grouped_mm"
    seen = {layers[i].mlp.experts.config._experts_implementation for i in sparse}
    print(f"{name:45s} sparse_layers={sparse} old={old_res} | config shared by all sparse layers={cfg_shared} "
          f"(is model.config={cfg_is_model_cfg}) | num_experts per layer={n_exp} | impl seen by all={seen}")

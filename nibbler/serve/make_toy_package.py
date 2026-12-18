"""Write a tiny random Qwen3.6 checkpoint for server tests (~0.3 GB): Qwen3.6's tokenizer and chat template, the full
248,320-token vocabulary, hidden size 512, 8 blocks, quantized like the DWQ checkpoint, plus a random MTP head in
Qwen's checkpoint format (mtp.* tensors, fused experts, zero-centred norms).
  python nibbler/serve/make_toy_package.py OUT_DIR
Serve it with NX2_MTP=OUT_DIR/mtp.safetensors; the text is random, the protocol and the caches are real.
Tokenizer files: see nibbler/mtp/common.py (NIBBLER_QWEN).
"""
import json, os, shutil, sys

import mlx.core as mx
import mlx.nn as nn
from mlx.utils import tree_flatten

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "mtp"))
from common import qwen_dir, toy_model  # noqa: E402
from mtp_head import MTPHead, model_classes  # noqa: E402

out = sys.argv[1]
os.makedirs(out, exist_ok=True)
model, _ = toy_model(vocab=248320)
args = model.language_model.args
quant = {"group_size": 64, "bits": 4, "mode": "affine"}
for name, m in model.named_modules():
    if hasattr(m, "bits") and hasattr(m, "group_size"):
        quant[name] = {"group_size": m.group_size, "bits": m.bits, "mode": "affine"}
mx.save_safetensors(os.path.join(out, "model.safetensors"), dict(tree_flatten(model.parameters())))
src = qwen_dir()
base = json.load(open(os.path.join(src, "config.json")))
tc = {k: getattr(args, k) for k in ("hidden_size", "num_hidden_layers", "num_attention_heads", "num_key_value_heads",
                                    "head_dim", "rms_norm_eps", "vocab_size", "linear_num_value_heads",
                                    "linear_num_key_heads", "linear_key_head_dim", "linear_value_head_dim",
                                    "linear_conv_kernel_dim", "full_attention_interval", "num_experts",
                                    "num_experts_per_tok", "shared_expert_intermediate_size", "moe_intermediate_size",
                                    "norm_topk_prob", "rope_parameters", "tie_word_embeddings")}
tc["model_type"] = "qwen3_5_moe_text"
tc["mtp_num_hidden_layers"] = 1
cfg = {"architectures": ["Qwen3_5MoeForConditionalGeneration"], "model_type": "qwen3_5_moe", "text_config": tc,
       "quantization": quant, "eos_token_id": base["eos_token_id"], "tie_word_embeddings": False}
json.dump(cfg, open(os.path.join(out, "config.json"), "w"), indent=1)
for f in ("tokenizer.json", "tokenizer_config.json", "chat_template.jinja", "generation_config.json"):
    if os.path.exists(os.path.join(src, f)):
        shutil.copy(os.path.join(src, f), os.path.join(out, f))
# random MTP head, unquantized, exported in Qwen's layout
attn_cls, moe_cls = model_classes(model)
mx.random.seed(11)
head = MTPHead(args, attn_cls, moe_cls)
head.update(nn.utils.tree_map(lambda p: p * 4 if p.ndim >= 2 else p, head.parameters()))
mtp = {}
for k, v in tree_flatten(head.parameters()):
    v = v.astype(mx.bfloat16)
    if k.endswith("switch_mlp.gate_proj.weight"):
        up = dict(tree_flatten(head.parameters()))[k.replace("gate_proj", "up_proj")].astype(mx.bfloat16)
        mtp["mtp." + k.replace("switch_mlp.gate_proj.weight", "experts.gate_up_proj")] = mx.concatenate([v, up], -2)
    elif k.endswith("switch_mlp.up_proj.weight"):
        continue
    elif k.endswith("switch_mlp.down_proj.weight"):
        mtp["mtp." + k.replace("switch_mlp.down_proj.weight", "experts.down_proj")] = v
    elif k.endswith("norm.weight") or k.endswith("norm_embedding.weight") or k.endswith("norm_hidden.weight"):
        mtp["mtp." + k] = v - 1.0
    else:
        mtp["mtp." + k] = v
mx.save_safetensors(os.path.join(out, "mtp.safetensors"), mtp)
print("wrote", out, sorted(os.listdir(out)))

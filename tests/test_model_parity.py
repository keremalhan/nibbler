"""nibbler/model.py vs mlx-lm's own qwen3_5_moe model: identical logits on a random toy model, for a prefill and for
cached single-token steps, unquantized and with the 4-bit / 8-bit pattern of the DWQ checkpoint. No real weights.

    python tests/test_model_parity.py
"""
import os
import sys

import mlx.core as mx
import mlx.nn as nn
from mlx.utils import tree_flatten, tree_map_with_path

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from mlx_lm.models import qwen3_5_moe as stock  # noqa: E402
from nibbler import model as ours  # noqa: E402

TC = dict(model_type="qwen3_5_moe_text", hidden_size=512, num_hidden_layers=8, num_attention_heads=4,
          num_key_value_heads=2, head_dim=128, rms_norm_eps=1e-6, vocab_size=1024, linear_num_value_heads=4,
          linear_num_key_heads=2, linear_key_head_dim=128, linear_value_head_dim=128, linear_conv_kernel_dim=4,
          full_attention_interval=4, num_experts=8, num_experts_per_tok=2, shared_expert_intermediate_size=512,
          moe_intermediate_size=512, norm_topk_prob=True, tie_word_embeddings=False,
          rope_parameters={"type": "default", "mrope_section": [11, 11, 10], "rope_theta": 10000000,
                           "partial_rotary_factor": 0.25})
CFG = {"model_type": "qwen3_5_moe", "text_config": TC}


def pred(path, m):
    if not hasattr(m, "to_quantized"):
        return False
    if path.endswith("mlp.gate") or path.endswith("shared_expert_gate") or "embed" in path:
        return {"group_size": 64, "bits": 8}
    return {"group_size": 64, "bits": 4}


def build(quantize):
    mx.random.seed(3)
    a = ours.Model(ours.ModelArgs.from_dict(CFG))
    a.update(nn.utils.tree_map(lambda p: p * 4 if p.ndim == 2 else p, a.parameters()))
    b = stock.Model(stock.ModelArgs.from_dict(CFG))
    names_a = {k for k, _ in tree_flatten(a.parameters())}
    names_b = {k for k, _ in tree_flatten(b.parameters())}
    assert names_a == names_b, (sorted(names_a ^ names_b))[:10]
    b.load_weights(tree_flatten(a.parameters()), strict=True)
    if quantize:
        for m in (a, b):
            nn.quantize(m, class_predicate=pred)
        b.load_weights(tree_flatten(a.parameters()), strict=True)
    for m in (a, b):                     # bf16 like the checkpoint, A_log kept in float32 (both models' rule)
        m.update(tree_map_with_path(lambda k, p: p if k.endswith("A_log") or not mx.issubdtype(p.dtype, mx.floating)
                                    else p.astype(mx.bfloat16), m.parameters()))
    mx.eval(a.parameters(), b.parameters())
    return a, b


def run(m, prompt, steps):
    cache = m.make_cache()
    out = [m(prompt[None], cache=cache)]
    tok = mx.argmax(out[-1][:, -1:], axis=-1)
    for _ in range(steps):
        out.append(m(tok, cache=cache))
        tok = mx.argmax(out[-1][:, -1:], axis=-1)
    return out


def main():
    prompt = mx.random.randint(0, TC["vocab_size"], (37,), key=mx.random.key(11))
    ok = True
    for quantize in (False, True):
        a, b = build(quantize)
        for i, (la, lb) in enumerate(zip(run(a, prompt, 6), run(b, prompt, 6))):
            same = la.shape == lb.shape and bool(mx.array_equal(la, lb))
            ok &= same
            if not same:
                print(f"quantize={quantize} step {i}: max |diff| {mx.abs(la - lb).max().item()}")
        print(f"quantize={quantize}: {'identical' if ok else 'DIFFERENT'}")
    print("PASS" if ok else "FAIL")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()

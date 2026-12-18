"""Toy-shape test of the speculative decoder's bookkeeping (tiny random Qwen3.6 graph).

A random 8-layer Qwen3.6 graph (nibbler/model.py, quantized like the DWQ checkpoint) decodes greedily with mlx-lm's
generate_step; then SpecDecoder decodes the same prompts with an ORACLE draft head (the true next tokens, corrupted
at chosen positions) so every acceptance length 0..k occurs. Tokens must be identical for k = 1..4, plus once with
the real (random) MTP head. Exercises: lazy KV positions, deferred GDN commit, conv tails, MTP cache positions.

  python nibbler/mtp/test_toy.py
"""
import importlib.util, os, sys
import mlx.core as mx
import mlx.nn as nn
from mlx_lm.generate import generate_step
from mlx_lm.sample_utils import make_sampler

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from mtp_head import MTPHead, model_classes  # noqa: E402
from spec_engine import SpecDecoder  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.dirname(HERE)))
from nibbler import model as nx  # noqa: E402

mx.random.seed(7)
V = 1024
tc = dict(model_type="qwen3_5_moe_text", hidden_size=512, num_hidden_layers=8, num_attention_heads=4,
          num_key_value_heads=2, head_dim=128, rms_norm_eps=1e-6, vocab_size=V, linear_num_value_heads=4,
          linear_num_key_heads=2, linear_key_head_dim=128, linear_value_head_dim=128, linear_conv_kernel_dim=4,
          full_attention_interval=4, num_experts=8, num_experts_per_tok=2, shared_expert_intermediate_size=512,
          moe_intermediate_size=512, norm_topk_prob=True,
          rope_parameters={"type": "default", "mrope_section": [11, 11, 10], "rope_theta": 10000000,
                           "partial_rotary_factor": 0.25}, tie_word_embeddings=False)
model = nx.Model(nx.ModelArgs.from_dict({"model_type": "qwen3_5_moe", "text_config": tc}))
# bigger random weights so that greedy decoding is not a constant
model.update(nn.utils.tree_map(lambda p: p * 4 if p.ndim == 2 else p, model.parameters()))


def pred(path, m):
    if not hasattr(m, "to_quantized"):
        return False
    if path.endswith("mlp.gate") or path.endswith("shared_expert_gate") or "embed" in path:
        return {"group_size": 64, "bits": 8}
    if "linear_attn" in path or "self_attn" in path:
        return {"group_size": 64, "bits": 8}
    return {"group_size": 64, "bits": 4}


nn.quantize(model, class_predicate=pred)
model.eval()
attn_cls, moe_cls = model_classes(model)
head = MTPHead(model.language_model.args, attn_cls, moe_cls)
nn.quantize(head, group_size=64, bits=4, class_predicate=lambda p, m: hasattr(m, "to_quantized"))
head.eval()
mx.eval(model.parameters(), head.parameters())

greedy = make_sampler(temp=0.0)
N = 48
prompts = [[(17 * i + 3) % V for i in range(23)], [(5 * i * i + 11) % V for i in range(9)]]
refs = [[t for t, _ in generate_step(mx.array(p), model, max_tokens=N, sampler=greedy)] for p in prompts]
print("plain greedy distinct tokens per prompt:", [len(set(r)) for r in refs])


class OracleDecoder(SpecDecoder):
    """draft for pair position t = true token t+2, corrupted when (t % 7) in bad"""
    def __init__(self, *a, seq=None, bad=(), **kw):
        super().__init__(*a, **kw)
        self.seq = mx.array(seq + [0] * 64, dtype=mx.int32)
        self.bad = bad

    def mtp_pass(self, hid, toks, pos, S, mkv):
        out, _, mkv = super().mtp_pass(hid, toks, pos, S, mkv)        # keep the real cache traffic
        t = pos + mx.arange(toks.shape[0])
        best = self.seq[t + 2]
        corrupt = mx.zeros(t.shape, dtype=mx.bool_)
        for b in self.bad:
            corrupt = corrupt | ((t % 7) == b)
        best = mx.where(corrupt, (best + 1) % V, best)
        return out, best, mkv


ok = True
for pi, (p, ref) in enumerate(zip(prompts, refs)):
    for k in (1, 2, 3, 4):
        for bad in ((), (0,), (1, 4), (0, 2, 3, 5)):
            dec = OracleDecoder(model, head, k=k, seq=p + ref, bad=bad)
            out, acc = dec.generate(p, N)
            same = out == ref
            ok &= same
            if not same or bad == (1, 4):
                first = next((i for i, (a, b) in enumerate(zip(out, ref)) if a != b), None)
                print(f"prompt {pi} k={k} bad={bad}: identical={same} first_mismatch={first} "
                      f"acc histogram={[acc.count(j) for j in range(k + 1)]}")
    dec = SpecDecoder(model, head, k=2)
    out, acc = dec.generate(p, N)
    print(f"prompt {pi} real random head k=2: identical={out == ref} acc={sum(acc)}/{len(acc)} steps")
    ok &= out == ref
    dec = OracleDecoder(model, head, k=2, seq=p + ref, bad=(1,), invariant=False)
    out, acc = dec.generate(p, N)
    print(f"prompt {pi} oracle k=2 with stock multi-row kernels: identical={out == ref}")
print("TOY TEST PASSED" if ok else "TOY TEST FAILED")

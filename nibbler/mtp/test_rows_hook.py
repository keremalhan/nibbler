"""Toy-scale check of the fused_moe=True plumbing: The fused MoE kernels need the real shapes (hidden 2048), so
the toy stands in a Python block with the same contract (row r = h_r + MoE(rms_norm(h_r))) and checks that every
main-model block of the verify forward goes through it, eager and compiled, with the right block index:
  1. reference stand-in -> tokens identical to mlx-lm's greedy decoding (k = 1, 2, 3; eager and compiled);
  2. a wrong stand-in for one GDN block or one attention block (MoE output doubled) -> the tokens change.
  python nibbler/mtp/test_rows_hook.py
"""
import os, sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import mlx.core as mx  # noqa: E402
from mlx_lm.generate import generate_step  # noqa: E402
from mlx_lm.sample_utils import make_sampler  # noqa: E402

from common import toy_model  # noqa: E402
from spec_engine import SpecDecoder, fuse_projections  # noqa: E402

model, head = toy_model()
V = model.language_model.args.vocab_size
N = 40
prompt = [(37 * i + 11) % V for i in range(90)]
ref = [t for t, _ in generate_step(mx.array(prompt), model, max_tokens=N, sampler=make_sampler(temp=0.0))]
F = fuse_projections(model)
ok = True
lin = [i for i, l in enumerate(model.language_model.model.layers) if l.is_linear]
WRONG = (lin[1], next(i for i, l in enumerate(model.language_model.model.layers) if not l.is_linear))   # GDN, attention


def stand_in(dec, i, scale=1.0, calls=None):
    layer = dec.layers[i]

    def rb(h):
        if calls is not None:
            calls[i] = calls.get(i, 0) + 1
        y = dec.moe(layer.mlp, layer.post_attention_layernorm(h), f=F[i])
        return h + (y * scale if scale != 1.0 else y)
    return rb


for compiled in (False, True):
    for k in (1, 2, 3):
        dec = SpecDecoder(model, head, k=k, compile=compiled)
        calls = {}
        dec.RB = [stand_in(dec, i, calls=calls) for i in range(len(dec.layers))]
        out, acc = dec.generate(prompt, N)
        used = sorted(calls) == list(range(len(dec.layers)))
        changed = {}
        for wrong in WRONG:
            bad = SpecDecoder(model, head, k=k, compile=compiled)
            bad.RB = [stand_in(bad, i, scale=2.0 if i == wrong else 1.0) for i in range(len(bad.layers))]
            changed[wrong] = bad.generate(prompt, N)[0] != ref
        ok &= out == ref and used and all(changed.values())
        print(f"compiled={compiled} k={k}: stand-in == mlx-lm {out == ref}, every block called {used}, "
              f"a wrong block changes the tokens {changed}")
print("ROWS HOOK TEST PASSED" if ok else "ROWS HOOK TEST FAILED")

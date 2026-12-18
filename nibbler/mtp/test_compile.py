"""Toy-shape test: the mx.compile'd step gives bit-identical tokens, accepted counts and states to the eager step,
and generation with compile=True is identical to plain greedy decoding. Tiny random model.
  python nibbler/mtp/test_compile.py
"""
import os, sys
import mlx.core as mx
from mlx.utils import tree_flatten
from mlx_lm.generate import generate_step
from mlx_lm.sample_utils import make_sampler

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import toy_model  # noqa: E402
from spec_engine import SpecDecoder  # noqa: E402

model, head = toy_model()
V = model.language_model.args.vocab_size
ok = True
prompt = [(11 * i * i + 5) % V for i in range(37)]
for k in (1, 2, 3):
    eager, comp = SpecDecoder(model, head, k=k), SpecDecoder(model, head, k=k, compile=True)
    se, sc = eager.prefill(prompt, 64), comp.prefill(prompt, 64)
    for step in range(6):
        ub = len(prompt) - 1 + step * (k + 1)
        se, pe, ae = eager.step(se, ub)
        sc, pc, ac = comp.step(sc, ub)
        mx.eval(se, sc, pe, pc, ae, ac)
        le = [v for _, v in tree_flatten(se) if isinstance(v, mx.array)]
        lc = [v for _, v in tree_flatten(sc) if isinstance(v, mx.array)]
        same = mx.array_equal(pe, pc).item() and ae.item() == ac.item() and len(le) == len(lc) and all(
            mx.array_equal(a, b).item() for a, b in zip(le, lc))
        ok &= same
        if not same:
            print(f"k={k} step {step}: compiled != eager")
    print(f"k={k}: compiled step == eager step over 6 steps (tokens, accepted, all states): {ok}")
greedy = make_sampler(temp=0.0)
for p in ([(17 * i + 3) % V for i in range(23)], [(5 * i * i + 11) % V for i in range(9)]):
    ref = [t for t, _ in generate_step(mx.array(p), model, max_tokens=48, sampler=greedy)]
    for k in (1, 2, 3):
        out, acc = SpecDecoder(model, head, k=k, compile=True).generate(p, 48)
        ok &= out == ref
        print(f"compiled generate k={k}: identical to plain greedy: {out == ref}")
print("COMPILE TEST PASSED" if ok else "COMPILE TEST FAILED")

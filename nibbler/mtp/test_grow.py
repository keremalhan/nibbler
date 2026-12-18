"""K/V buffers that grow during decoding (kv_headroom / kv_grow) on a toy model.
Greedy output with small buffers that must grow several times equals mlx-lm's plain greedy decoding (k = 1, 2, 3;
compiled and eager; with suffix drafting); a seeded sampling run equals the same run with buffers preallocated for
max_new; a session stored after growth is reused by the next, longer prompt and still equals plain decoding.
  python nibbler/mtp/test_grow.py
"""
import os, sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import mlx.core as mx  # noqa: E402
from mlx_lm.generate import generate_step  # noqa: E402
from mlx_lm.sample_utils import make_sampler  # noqa: E402

from common import toy_model  # noqa: E402
from spec_engine import Sampling, SpecDecoder  # noqa: E402

model, head = toy_model()
V = model.language_model.args.vocab_size
greedy = make_sampler(temp=0.0)
N = 600
SFX = {"n_min": 3, "lengths": (2, 5, 9, 15), "alpha0": 0.97, "cost_prior": {L: 1.0 for L in range(2, 17)},
       "mtp_prior": (1.0, 100.0)}
prompt = [(37 * i + 11) % V for i in range(70)] + [(i % 13) + 5 for i in range(40)]
ref = [t for t, _ in generate_step(mx.array(prompt), model, max_tokens=N, sampler=greedy)]
ok = True


def dec_with(k, comp, headroom, grow):
    d = SpecDecoder(model, head, k=k, compile=comp)
    d.kv_headroom, d.kv_grow = headroom, grow
    return d


for k in (1, 2, 3):
    for comp in (True, False):
        if not comp and k != 2:
            continue
        for sfx in (None, SFX):
            d = dec_with(k, comp, 16, 32)
            out, _ = d.generate(prompt, N, suffix=sfx)
            same = out == ref
            ok &= same and d.grow_events > 0
            print(f"k={k} {'compiled' if comp else 'eager   '} {'suffix' if sfx else 'mtp   '}: identical {same}, "
                  f"buffer growths {d.grow_events}, final capacity {d.cap}")
smp = Sampling(0.7, top_p=0.9, top_k=10)
a, _ = dec_with(2, True, 0, 4096).generate(prompt, N, sampling=smp, seed=5)
d = dec_with(2, True, 16, 32)
b, _ = d.generate(prompt, N, sampling=smp, seed=5)
ok &= a == b and d.grow_events > 0
print(f"sampling: grown buffers == preallocated buffers (same seed): {a == b}, growths {d.grow_events}")
# a session stored after growth, reused by a longer prompt
d = dec_with(2, True, 16, 32)
d.prefill_step = 32
p1 = prompt
o1, _ = d.generate(p1, 120)
p2 = p1 + o1 + [(3 * i + 2) % V for i in range(20)]
ref2 = [t for t, _ in generate_step(mx.array(p2), model, max_tokens=120, sampler=greedy, prefill_step_size=32)]
o2, _ = d.generate(p2, 120)
reused = d.last_reused
ok &= o2 == ref2 and reused > 0
print(f"session after growth: reused {reused} tokens, identical {o2 == ref2}, growths {d.grow_events}")
print("GROW TEST PASSED" if ok else "GROW TEST FAILED")

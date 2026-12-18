"""Suffix / prompt-lookup drafting on top of MTP: exactness on a toy model.
Greedy output with suffix drafting must equal mlx-lm's plain greedy decoding (k = 1, 2, 3; compiled and eager), on
prompts with repeated spans so that suffix steps of several lengths happen; plus a seeded sampling run that equals
itself. The drafter's cost table is set so that any match is drafted (exercises every path; speed is not the point).
  python nibbler/mtp/test_suffix.py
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
N = 80
CFG = {"n_min": 3, "lengths": (2, 5, 9, 15), "alpha0": 0.97, "cost_prior": {L: 1.0 for L in range(2, 17)},
       "mtp_prior": (1.0, 100.0)}
base = [(37 * i + 11) % V for i in range(40)]
prompts = {"periodic": [(i % 17) + 3 for i in range(90)],
           "repeated block": base + [(5 * i + 1) % V for i in range(30)] + base,
           "random": [(97 * i * i + 13) % V for i in range(70)]}
ok = True
for name, p in prompts.items():
    ref = [t for t, _ in generate_step(mx.array(p), model, max_tokens=N, sampler=greedy)]
    # the model's own continuation planted earlier in the prompt: suffix drafts that are right
    planted = p + ref[:30] + [1, 2, 3] + p
    ref2 = [t for t, _ in generate_step(mx.array(planted), model, max_tokens=N, sampler=greedy)]
    for k in (1, 2, 3):
        for comp in (True, False):
            if not comp and k != 2:
                continue
            for pp, rr, tag in ((p, ref, ""), (planted, ref2, " +planted")):
                dec = SpecDecoder(model, head, k=k, compile=comp)
                out, acc = dec.generate(pp, N, suffix=CFG)
                st = dec.suffix_stats
                same = out == rr
                ok &= same
                print(f"{name + tag:22s} k={k} {'compiled' if comp else 'eager   '}: identical {same}, suffix steps "
                      f"{st['suffix_steps']}, drafted {st['drafted']}, accepted {st['accepted']}, MTP steps {st['mtp_steps']}")
# sampling: seeded runs equal each other, suffix steps happen
smp = Sampling(0.7, top_p=0.9, top_k=10)
dec = SpecDecoder(model, head, k=2, compile=True)
p = prompts["periodic"]
a, _ = dec.generate(p, N, sampling=smp, seed=3, suffix=CFG)
st = dict(dec.suffix_stats)
b, _ = dec.generate(p, N, sampling=smp, seed=3, suffix=CFG)
ok &= a == b and st["suffix_steps"] > 0
print(f"sampling: seeded runs equal {a == b}, suffix steps {st['suffix_steps']}, accepted {st['accepted']}")
print("SUFFIX TEST PASSED" if ok else "SUFFIX TEST FAILED")

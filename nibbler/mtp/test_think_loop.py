"""A thinking trace that repeats itself closes early (tiny random Qwen3.6 graph).
  1 ThinkLoop: fires on a verbatim cycle one window after it starts; silent on distinct tokens and on partial repetition
  2 speculative decoder, greedy and sampled: when the detector fires, thinking closes within a few tokens, the tokens
    before the close equal the undisturbed run's, CLOSE follows, the run is reproducible
  3 paged stores (the long path): the same
  4 a model that closes thinking itself is never touched
  python nibbler/mtp/test_think_loop.py
"""
import importlib.util
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
LONGCTX = os.path.join(os.path.dirname(HERE), "longctx")
if LONGCTX not in sys.path:
    sys.path.append(LONGCTX)
import mlx.core as mx  # noqa: E402

import spec_engine as E  # noqa: E402
from common import toy_model  # noqa: E402
from spec_engine import Sampling, SpecDecoder, ThinkLoop  # noqa: E402

ok = True


def check(name, cond, info=""):
    global ok
    ok &= bool(cond)
    print(("PASS " if cond else "FAIL ") + name + (f"  {info}" if info else ""), flush=True)


def first_fire(seq, **kw):
    d = ThinkLoop(**kw)
    for i, t in enumerate(seq):
        if d.feed([t]):
            return i
    return None


# ---------------------------------------------------------------- 1 the detector
cycle = list(range(1000, 1300))
check("1 a 300-token verbatim cycle fires one window after it restarts", first_fire(cycle * 8) == 300 + 15 + 920,
      f"fires at {first_fire(cycle * 8)}")
long_cycle = list(range(1000, 3200))
check("1 a 2,200-token cycle fires long before a 16K budget", first_fire(long_cycle * 4) == 2200 + 15 + 920,
      f"fires at {first_fire(long_cycle * 4)}")
check("1 distinct tokens never fire", first_fire(list(range(30000))) is None)
partial = []
for i in range(200):                        # a third of each block is new text, the rest repeats
    partial += list(range(5000, 5070)) + list(range(10000 + i * 40, 10000 + i * 40 + 40))
check("1 partial repetition (a third new text) never fires", first_fire(partial) is None)
small = ThinkLoop(n=4, window=16, share=0.75)
check("1 fed in batches like in one call", small.feed(list(range(10)) * 4) is True)


# ---------------------------------------------------------------- 2 speculative decoder, a detector that fires at M
class FireAt:
    M = 40

    def __init__(self):
        self.n = 0

    def feed(self, toks):
        self.n += len(toks)
        return self.n >= FireAt.M


model, head = toy_model()
V = model.language_model.args.vocab_size
END, CLOSE = 5, [11, 5, 13]          # a token this toy never emits in the first N steps
N, NEW, SLACK = 100, 120, 12
smp = Sampling(0.7, top_p=0.9, top_k=20)
P = [(37 * i * i + 11 * i + 5) % V for i in range(300)]
P = [t if t != END else 8 for t in P]

E.ThinkLoop = FireAt
for k in (2, 3):
    dec = SpecDecoder(model, head, k=k, compile=True)
    base, _ = dec.generate(P, NEW)
    assert END not in base[:N], "pick another END: the toy closes early"
    out, _ = dec.generate(P, NEW, think_budget=(N, END, CLOSE))
    t = dec.thinking_tokens
    check(f"2 greedy k={k}: closes near the detection, as generated tokens, earlier tokens unchanged",
          dec.budget_hit and FireAt.M <= t <= FireAt.M + SLACK and out[:t] == base[:t] and out[t:t + 3] == CLOSE,
          f"closed at {t}")

dec = SpecDecoder(model, head, k=3, compile=True, invariant=False)
nob, _ = dec.generate(P, NEW, sampling=smp, seed=3)
assert END not in nob[:N]
a1, _ = dec.generate(P, NEW, sampling=smp, seed=3, think_budget=(N, END, CLOSE))
t, hit = dec.thinking_tokens, dec.budget_hit
a2, _ = dec.generate(P, NEW, sampling=smp, seed=3, think_budget=(N, END, CLOSE))
check("2 sampled k=3: closes near the detection, earlier tokens as without it, reproducible",
      hit and FireAt.M <= t <= FireAt.M + SLACK and a1[:t] == nob[:t] and a1[t:t + 3] == CLOSE and a1 == a2 and len(a1) == NEW,
      f"closed at {t}")

# ---------------------------------------------------------------- 3 paged stores
_spec = importlib.util.spec_from_file_location("longctx_patch", os.path.join(LONGCTX, "patch.py"))
lp = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(lp)
from paged_cache import SparsePolicy  # noqa: E402

lp.enable(model)
POL = dict(mode="sparse", top_k=2, budget_c=0.0, sink_pages=1, window_pages=2, agg="lse", rerank=0, kernel=True,
           share=False, remap=False, dense_below=0, short_rows=8)
P2 = [(13 * i * i + 7 * i + 1) % V for i in range(1100)]
P2 = [t if t != END else 8 for t in P2]
body = model.language_model.model


def prefilled():
    c = lp.make_cache(model, SparsePolicy(**POL), bits=8, exact=128, capacity=len(P2) + NEW + 64)
    tail, at = [], 0
    while at < len(P2) - 1:
        n = min(256, len(P2) - 1 - at)
        h = body(mx.array(P2[at:at + n])[None], cache=c)
        mx.eval([x.state for x in c] + [h])
        tail.append(h)
        at += n
    return c, mx.concatenate(tail, axis=1)[:, -2048:]


dec = SpecDecoder(model, head, k=3, compile=True, invariant=False)
dec.paged_fused = False
c, h = prefilled()
nob2, _, _ = dec.generate_paged(P2, c, h, NEW, sampling=smp, seed=4)
assert END not in nob2[:N]
c, h = prefilled()
p1, _, _ = dec.generate_paged(P2, c, h, NEW, sampling=smp, seed=4, think_budget=(N, END, CLOSE))
t, hit = dec.thinking_tokens, dec.budget_hit
check("3 paged, sampled: closes near the detection, earlier tokens as without it",
      hit and FireAt.M <= t <= FireAt.M + SLACK and p1[:t] == nob2[:t] and p1[t:t + 3] == CLOSE, f"closed at {t}")

# ---------------------------------------------------------------- 4 the model closes first
FireAt.M = 1 << 30
dec = SpecDecoder(model, head, k=3, compile=True, invariant=False)
same, _ = dec.generate(P, NEW, sampling=smp, seed=3, think_budget=(N, nob[12], CLOSE))
check("4 a model that closes thinking itself is bit-identical to no budget", same == nob and not dec.budget_hit)

print("THINK LOOP TEST", "PASSED" if ok else "FAILED")
sys.exit(0 if ok else 1)

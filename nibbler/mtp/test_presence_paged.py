"""Presence penalty on the long (paged) decode path: the reply's token set must flow through every step (toy scale).
The exactness of the penalised rows is test_presence.py's (the same step()); this checks the state.
With a presence of -1000 (a bonus, the same mask code) every token after the first has to be one already written, so
the reply is its first token repeated; a step that lost `seen` would sample a fresh token. Short path (generate) and
long path (generate_paged, compiled only), short path compiled and eager, k = 3 (drafts rejected and accepted), 60 tokens; and with +1000 no token
may appear twice (40 tokens, top-k 20 of the toy vocabulary).
  python nibbler/mtp/test_presence_paged.py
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
from common import toy_model  # noqa: E402
from spec_engine import Sampling, SpecDecoder  # noqa: E402

_spec = importlib.util.spec_from_file_location("longctx_patch", os.path.join(LONGCTX, "patch.py"))
lp = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(lp)
from paged_cache import SparsePolicy  # noqa: E402

model, head = toy_model()
V = model.language_model.args.vocab_size
P = [(13 * i * i + 7 * i + 1) % V for i in range(1100)]
ok = True


def check(name, cond, info=""):
    global ok
    ok &= bool(cond)
    print(("PASS " if cond else "FAIL ") + name + (f"  {info}" if info else ""), flush=True)


bonus, hard, plain = Sampling(0.9, top_p=0.95, top_k=20, presence=-1000.0), Sampling(0.9, top_p=0.95, top_k=20, presence=1000.0), Sampling(0.9, top_p=0.95, top_k=20)
for comp in (True, False):
    dec = SpecDecoder(model, head, k=3, compile=comp)
    for seed in (3, 4):
        out = dec.generate(P[:40], 60, sampling=bonus, seed=seed)[0]
        base = dec.generate(P[:40], 60, sampling=plain, seed=seed)[0]
        check(f"short path, compile={comp}, seed {seed}: bonus -> the first token repeated", len(set(out)) == 1,
              f"{len(set(out))} distinct of {len(out)}; without a penalty {len(set(base))} distinct")
        out = dec.generate(P[:40], 40, sampling=hard, seed=seed)[0]
        check(f"short path, compile={comp}, seed {seed}: +1000 -> no token twice", len(set(out)) == len(out), f"{len(set(out))}/{len(out)}")

lp.enable(model)
body = model.language_model.model
POLICY = dict(mode="sparse", top_k=2, budget_c=0.0, sink_pages=1, window_pages=2, agg="lse", rerank=0, kernel=True,
              share=False, remap=False, dense_below=0)


def prefill(cache, tokens, W=4096, STEP=256):
    tail, at, n_all = [], 0, len(tokens)
    while at < n_all:
        n = min(STEP, n_all - at)
        h = body(mx.array(tokens[at:at + n])[None], cache=cache)
        keep = h[:, max(0, n_all - W - at):] if at + n > n_all - W else None
        if keep is not None:
            tail.append(keep)
        mx.eval([c.state for c in cache] + ([keep] if keep is not None else []))
        at += n
    return mx.concatenate(tail, axis=1) if len(tail) > 1 else tail[0]


def paged(dec, n, smp, seed):
    cache = lp.make_cache(model, SparsePolicy(**POLICY), bits=8, exact=128, capacity=len(P) + n + 64)
    h = prefill(cache, P[:-1])
    return dec.generate_paged(P, cache, h, n, sampling=smp, seed=seed)[0]


for comp in (True,):                          # the paged backend runs the compiled step only
    dec = SpecDecoder(model, head, k=3, compile=comp, invariant=False)
    for seed in (5, 6):
        out, base = paged(dec, 60, bonus, seed), paged(dec, 60, plain, seed)
        check(f"long path, compile={comp}, seed {seed}: bonus -> the first token repeated", len(set(out)) == 1,
              f"{len(set(out))} distinct of {len(out)}; without a penalty {len(set(base))} distinct")
        out = paged(dec, 40, hard, seed)
        check(f"long path, compile={comp}, seed {seed}: +1000 -> no token twice", len(set(out)) == len(out), f"{len(set(out))}/{len(out)}")
print("PRESENCE PAGED TEST PASSED" if ok else "PRESENCE PAGED TEST FAILED")

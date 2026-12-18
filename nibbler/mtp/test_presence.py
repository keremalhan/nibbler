"""Presence penalty on the speculative decoder (vLLM semantics): exactness tests (toy scale).

 1. presence_rows / presence_seen against a brute-force loop on random rows (row j's reply so far = seen + d_1..d_j;
    renormalised logprobs), and _keep_rows recomputing `seen` from the kept tokens only;
 2. end to end on a toy model: the first three tokens sampled by mlx-lm (generate_step + make_sampler + a presence
    processor with vLLM semantics, defined here) and by SpecDecoder with Sampling(presence=...) (k = 2 with
    greedy-continuation drafts so acceptance and rejection occur, k = 1 / 3 with the random MTP head, eager and
    compiled), each vs the exact target enumerated from mlx-lm's logprobs with the penalty applied by hand
    (chi-square goodness of fit), and stock vs speculative (chi-square homogeneity). Three tokens, so the penalty acts
    on tokens 2 and 3 (inside one verify step and across steps). Run at +2.0 (the realistic sign) and at -2.5: the
    random toy model almost never ranks a token it already wrote in its top 5, so only a negative penalty (a bonus,
    the same mask code) makes repeats common enough for a wrong mask row to show.
  python nibbler/mtp/test_presence.py [--n 3000] [--pens 2.0,-2.5]
"""
import argparse
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import mlx.core as mx  # noqa: E402
import numpy as np  # noqa: E402
from mlx_lm.generate import generate_step  # noqa: E402
from mlx_lm.sample_utils import make_sampler  # noqa: E402
from chisq import chi2_sf  # noqa: E402
from common import toy_model  # noqa: E402
from spec_engine import Sampling, SpecDecoder, presence_rows, presence_seen  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--n", type=int, default=3000)
ap.add_argument("--pens", default="2.0,-2.5")
A = ap.parse_args()
ok = True
ALPHA = 1e-3


def softmax64(row):
    x = np.array(row.astype(mx.float32), dtype=np.float64)
    m = np.max(x[np.isfinite(x)])
    e = np.where(np.isfinite(x), np.exp(x - m), 0.0)
    return e / e.sum()


def gof(counts, probs, name):
    n = sum(counts.values())
    small_o = small_e = 0.0
    stat, df = 0.0, -1
    for kk in set(counts) | set(probs):
        e = probs.get(kk, 0.0) * n
        o = counts.get(kk, 0)
        if e < 5:
            small_o += o
            small_e += e
            continue
        stat += (o - e) ** 2 / e
        df += 1
    if small_e >= 5:
        stat += (small_o - small_e) ** 2 / small_e
        df += 1
    elif small_o > 0 and small_e < 1e-9:
        stat, df = float("inf"), max(df, 1)
    p = chi2_sf(stat, max(df, 1))
    print(f"  {name}: chi2 {stat:.1f}, df {max(df, 1)}, p = {p:.3g}")
    return p


def homog(a, b):
    keys = sorted(set(a) | set(b))
    t = np.array([[a.get(k, 0) for k in keys], [b.get(k, 0) for k in keys]], dtype=np.float64)
    t = t[:, t.sum(0) >= 10]
    e = t.sum(1, keepdims=True) * t.sum(0, keepdims=True) / t.sum()
    return chi2_sf(float(((t - e) ** 2 / e).sum()), max(t.shape[1] - 1, 1))


# ------------------------------------------------------------------ 1: the row masks, brute force
print("1. presence_rows / presence_seen vs brute force")
rng = np.random.default_rng(5)
V, L, pen = 50, 4, 1.7
worst = 0.0
for trial in range(200):
    lg = rng.normal(size=(L, V)).astype(np.float32)
    p = mx.array(lg) - mx.logsumexp(mx.array(lg), axis=-1, keepdims=True)
    inp = rng.integers(0, V, size=L)
    seen_set = set(rng.integers(0, V, size=rng.integers(0, 6)).tolist())
    seen = mx.zeros((V,), mx.float32)
    if seen_set:
        seen[mx.array(sorted(seen_set))] = 1.0
    got = np.array(presence_rows(p, mx.array(inp, dtype=mx.int32), seen, pen))
    for j in range(L):
        so_far = seen_set | set(inp[1:j + 1].tolist())
        row = lg[j].astype(np.float64) - np.array([pen if t in so_far else 0.0 for t in range(V)])
        row = row - np.log(np.exp(row - row.max()).sum()) - row.max()
        worst = max(worst, float(np.abs(got[j] - row).max()))
    out = mx.array(rng.integers(0, V, size=L), dtype=mx.int32)
    n = int(rng.integers(0, L + 1))
    s2 = np.array(presence_seen(seen, out, n))
    want = np.zeros(V)
    for t in seen_set | set(np.array(out)[:n].tolist()):
        want[t] = 1
    if not np.array_equal(s2, want):
        ok = False
        print("  presence_seen mismatch at trial", trial)
        break
print(f"  rows: max abs error {worst:.2e} (fp32 inputs)")
ok &= worst < 1e-4


class KR(SpecDecoder):
    def __init__(self):                       # only _keep_rows' bookkeeping is used
        self.layers = []


st = {"st": [], "seen0": mx.zeros((V,), mx.float32), "out": mx.array([3, 7, 9, 11], dtype=mx.int32),
      "seen": mx.ones((V,), mx.float32)}
kept = KR()._keep_rows(st, 2, 10)
ok &= np.array_equal(np.nonzero(np.array(kept["seen"]))[0], np.array([3, 7]))
print(f"  _keep_rows(m=2) seen = {np.nonzero(np.array(kept['seen']))[0].tolist()} (want [3, 7])")

# ------------------------------------------------------------------ 2: end to end on a toy model
model, head = toy_model()
for PEN in [float(x) for x in A.pens.split(',')]:
    print(f"2. first three tokens on a toy model, presence {PEN}: stock vs speculative vs the exact target")
    Vt = model.language_model.args.vocab_size
    prompt = [(17 * i + 3) % Vt for i in range(23)]
    smp = Sampling(0.8, top_p=0.95, top_k=5, presence=PEN)
    nopen = Sampling(0.8, top_p=0.95, top_k=5)
    stock = make_sampler(temp=smp.temp, top_p=smp.top_p, top_k=smp.top_k)
    ref = [t for t, _ in generate_step(mx.array(prompt), model, max_tokens=8, sampler=make_sampler(temp=0.0))]


    def vllm_presence(penalty):
        st_ = {"p0": None}

        def proc(tokens, logits):
            if st_["p0"] is None:
                st_["p0"] = len(tokens)
                return logits
            gen = tokens[st_["p0"]:]
            if len(gen):
                logits[:, gen] -= penalty
            return logits
        return proc


    def raw_logprobs(prefix):
        """mlx-lm's logprobs (no processor) for the token after prompt + prefix"""
        seq = list(prefix)

        def f(lp):
            return mx.array([seq.pop(0)], dtype=mx.uint32) if seq else mx.array([0], dtype=mx.uint32)
        return list(generate_step(mx.array(prompt), model, max_tokens=len(prefix) + 1, sampler=f))[len(prefix)][1]


    def target(prefix):
        lp = raw_logprobs(prefix)[None]
        if prefix:
            m = np.zeros(lp.shape[-1], np.float32)
            m[sorted(set(prefix))] = 1.0
            lp = lp - (PEN * mx.array(m)).astype(lp.dtype)
            lp = lp - mx.logsumexp(lp, axis=-1, keepdims=True)
        return softmax64(smp.scaled(lp)[0])


    exact = {}
    p1 = target([])
    for t1 in np.nonzero(p1 > 0)[0]:
        p2 = target([int(t1)])
        for t2 in np.nonzero(p2 > 0)[0]:
            p3 = target([int(t1), int(t2)])
            for t3 in np.nonzero(p3 > 0)[0]:
                exact[(int(t1), int(t2), int(t3))] = p1[t1] * p2[t2] * p3[t3]
    rep = sum(v for k, v in exact.items() if len(set(k)) < 3)
    print(f"  target support {len(exact)} triples; P(some token repeats) = {rep:.3f}")


    class GreedyOracle(SpecDecoder):
        def mtp_pass(self, hid, toks, pos, S, mkv):
            out, _, mkv = super().mtp_pass(hid, toks, pos, S, mkv)
            seq = mx.array(prompt + ref + [0] * 64, dtype=mx.int32)
            return out, seq[pos + mx.arange(toks.shape[0]) + 2], mkv


    def sample(fn, n):
        c = {}
        for i in range(n):
            t = tuple(int(x) for x in fn(i)[:3])
            c[t] = c.get(t, 0) + 1
        return c


    mx.random.seed(321)
    cs = sample(lambda i: [t for t, _ in generate_step(mx.array(prompt), model, max_tokens=3, sampler=stock,
                                                          logits_processors=[vllm_presence(PEN)])], A.n)
    ok &= gof(cs, exact, "stock mlx-lm + vLLM presence vs exact") > ALPHA
    runs = [("k=2 greedy-continuation drafts", GreedyOracle(model, head, k=2, compile=True)),
            ("k=1 random MTP head", SpecDecoder(model, head, k=1, compile=True)),
            ("k=3 random MTP head, eager", SpecDecoder(model, head, k=3, compile=False))]
    for name, dec in runs:
        cp = sample(lambda i: dec.generate(prompt, 3, sampling=smp, seed=5000 + i)[0], A.n)
        ok &= gof(cp, exact, f"spec {name} vs exact") > ALPHA
        ph = homog(cs, cp)
        print(f"  stock vs spec {name}: homogeneity p = {ph:.3g}")
        ok &= ph > ALPHA
    # the penalty must change something (else the test above proves nothing): without it the repeat share differs
    cn = sample(lambda i: runs[0][1].generate(prompt, 3, sampling=nopen, seed=9000 + i)[0], A.n)
    rep_pen = sum(v for k, v in cs.items() if len(set(k)) < 3) / A.n
    rep_nopen = sum(v for k, v in cn.items() if len(set(k)) < 3) / A.n
    print(f"  repeat share: with penalty {rep_pen:.3f} (target {rep:.3f}), without {rep_nopen:.3f}")
    if PEN < 0:                         # the sensitivity pass (see the docstring); +PEN is reported only
        ok &= abs(rep_nopen - rep_pen) > 0.02

print("PRESENCE TEST PASSED" if ok else "PRESENCE TEST FAILED")

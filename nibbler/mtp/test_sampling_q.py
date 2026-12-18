"""Lossless speculative sampling with drafts SAMPLED from the head's proposal q: exactness tests (toy).

 1. enumeration of one step with chained proposals (q_2 depends on d_1; the targets depend on the context), k = 2,
    small vocabulary: the first three output tokens, with every token after the step drawn from the exact target,
    must have P_spec(t1, t2, t3) == p_0(t1) p_1(t2 | t1) p_2(t3 | t1, t2) for every triple (also with point-mass
    proposals, i.e. greedy drafts through the same code, and with proposals that miss tokens the target has);
 2. sample_step's random selection with q: 40,000 steps with fixed rows and drafts -> outcome frequencies vs the
    exact single-step outcome distribution (chi-square);
 3. a toy model end to end: SpecDecoder(sampled_drafts=True), k = 1, 2, 3 (eager for one), first two tokens vs the
    exact target from mlx-lm's logprobs (chi-square; the toy's random head is far from the target, so drafts are
    mostly rejected here: tests 1-2 and the real-model test cover acceptance).
  python nibbler/mtp/test_sampling_q.py [--n 3000]
"""
import argparse, itertools, os, sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import mlx.core as mx  # noqa: E402
import numpy as np  # noqa: E402
from mlx_lm.generate import generate_step  # noqa: E402

from chisq import chi2_sf  # noqa: E402
from common import toy_model  # noqa: E402
from spec_engine import Sampling, SpecDecoder, sample_step, step_dist_q  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--n", type=int, default=3000)
A = ap.parse_args()
ok = True
ALPHA = 1e-3
rng = np.random.default_rng(1)


def softmax64(x):
    x = np.asarray(x, dtype=np.float64)
    if not np.isfinite(x).any():
        return np.zeros_like(x)
    e = np.where(np.isfinite(x), np.exp(x - np.max(x[np.isfinite(x)])), 0.0)
    return e / e.sum()


def gof(counts, probs, name):
    n = sum(counts.values())
    stat, df, so, se = 0.0, -1, 0.0, 0.0
    for kk in set(counts) | set(probs):
        e, o = probs.get(kk, 0.0) * n, counts.get(kk, 0)
        if e < 5:
            so, se = so + o, se + e
            continue
        stat += (o - e) ** 2 / e
        df += 1
    if se >= 5:
        stat += (so - se) ** 2 / se
        df += 1
    elif so > 0 and se < 1e-9:
        stat = float("inf")
    p = chi2_sf(stat, max(df, 1))
    print(f"  {name}: chi2 {stat:.1f}, df {max(df, 1)}, p = {p:.3g}")
    return p


def rand_row(V, sharp=2.0, zeros=0):
    x = rng.normal(size=V) * sharp
    if zeros:
        x[rng.choice(V, zeros, replace=False)] = -np.inf
    return x


# ------------------------------------------------------------------ 1. enumeration, chained proposals
print("1. one step with sampled drafts (k=2), first three output tokens vs the target")
V = 6
worst = 0.0
cases = []
for trial in range(12):
    kind = trial % 3          # 0: random q; 1: point-mass q (greedy drafts); 2: q missing tokens of p
    p0 = softmax64(rand_row(V, zeros=1 if trial % 4 == 0 else 0))
    p1 = {t: softmax64(rand_row(V)) for t in range(V)}
    p2 = {(t, u): softmax64(rand_row(V)) for t in range(V) for u in range(V)}

    def prop(row_target):
        if kind == 1:
            q = np.zeros(V)
            q[int(np.argmax(row_target + rng.normal(size=V) * 0.05))] = 1.0
            return q
        q = softmax64(rand_row(V, sharp=1.5, zeros=2 if kind == 2 else 0))
        return q
    q1 = prop(p0)
    q2 = {d1: prop(p1[d1]) for d1 in range(V)}
    spec = {}
    for d1, d2 in itertools.product(range(V), range(V)):
        w = q1[d1] * q2[d1][d2]
        if w == 0:
            continue
        s = mx.array(np.log(np.stack([p0, p1[d1], p2[(d1, d2)]])).astype(np.float32))
        q = mx.array(np.stack([q1, q2[d1]]).astype(np.float32))
        d = mx.array([d1, d2], dtype=mx.int32)
        pd, qd, r = step_dist_q(s, d, q, d)
        pd, qd = np.array(pd, dtype=np.float64), np.array(qd, dtype=np.float64)
        alpha = np.minimum(1.0, pd / qd)
        R = [softmax64(np.array(r[j])) for j in range(3)]
        for t1, t2, t3 in itertools.product(range(V), repeat=3):
            pr = 0.0
            pr += w * (1 - alpha[0]) * R[0][t1] * p1[t1][t2] * p2[(t1, t2)][t3]       # rejected at d1
            if t1 == d1:
                pr += w * alpha[0] * (1 - alpha[1]) * R[1][t2] * p2[(t1, t2)][t3]   # kept d1, rejected d2
                if t2 == d2:
                    pr += w * alpha[0] * alpha[1] * R[2][t3]                          # kept both, bonus
            spec[(t1, t2, t3)] = spec.get((t1, t2, t3), 0.0) + pr
    target = {(a, b, c): p0[a] * p1[a][b] * p2[(a, b)][c] for a, b, c in itertools.product(range(V), repeat=3)}
    err = max(abs(spec.get(kk, 0.0) - target[kk]) for kk in target)
    worst = max(worst, err)
    cases.append((p0, p1, p2, q1, q2))
print(f"  12 cases (random / point-mass / partial-support proposals): max |P_spec - P_target| = {worst:.2e}")
ok &= worst < 1e-6

# ------------------------------------------------------------------ 2. sample_step's random choices with q
print("2. sample_step with q: 40,000 steps per case vs the exact step outcome distribution")
for ci in (0, 1, 2, 5):
    p0, p1, p2, q1, q2 = cases[ci]
    d1 = int(np.argmax(q1))
    d2 = int(np.argmax(q2[d1]))
    s = mx.array(np.log(np.stack([p0, p1[d1], p2[(d1, d2)]])).astype(np.float32))
    q = mx.array(np.stack([q1, q2[d1]]).astype(np.float32))
    d = mx.array([d1, d2], dtype=mx.int32)
    pd, qd, r = step_dist_q(s, d, q, d)
    alpha = np.minimum(1.0, np.array(pd, dtype=np.float64) / np.array(qd, dtype=np.float64))
    R = [softmax64(np.array(r[j])) for j in range(3)]
    exact = {}
    for x in range(V):
        exact[(0, x)] = (1 - alpha[0]) * R[0][x]
        exact[(1, x)] = alpha[0] * (1 - alpha[1]) * R[1][x]
        exact[(2, x)] = alpha[0] * alpha[1] * R[2][x]
    exact = {kk: v for kk, v in exact.items() if v > 0}
    inp = mx.array([0, d1, d2], dtype=mx.int32)
    keys = mx.random.split(mx.random.key(100 + ci), 40000)
    counts = {}
    for c0 in range(0, 40000, 2000):
        out = [sample_step(s, inp, keys[i], q=q, qi=d) for i in range(c0, c0 + 2000)]
        mx.eval(out)
        for y, a in out:
            a = int(a.item())
            kk = (a, int(y[a].item()))
            counts[kk] = counts.get(kk, 0) + 1
    ok &= gof(counts, exact, f"case {ci} (drafts {d1}, {d2}; P(keep both) = {alpha[0] * alpha[1]:.3f})") > ALPHA

# ------------------------------------------------------------------ 3. toy model end to end
print("3. toy model, first two tokens: speculative sampling with sampled drafts vs the exact target")
model, head = toy_model()
Vt = model.language_model.args.vocab_size
prompt = [(17 * i + 3) % Vt for i in range(23)]
smp = Sampling(0.6, top_p=0.9, top_k=5)


def stock_logprobs(prefix):
    seq = list(prefix)

    def force(lp):
        return mx.array([seq.pop(0) if seq else 0], dtype=mx.uint32)
    return list(generate_step(mx.array(prompt), model, max_tokens=len(prefix) + 1, sampler=force))[len(prefix)][1]


p1 = softmax64(np.array(smp.scaled(stock_logprobs([])[None])[0].astype(mx.float32)))
exact = {}
for t1 in np.nonzero(p1 > 0)[0]:
    p2 = softmax64(np.array(smp.scaled(stock_logprobs([int(t1)])[None])[0].astype(mx.float32)))
    for t2 in np.nonzero(p2 > 0)[0]:
        exact[(int(t1), int(t2))] = p1[t1] * p2[t2]


runs = [("k=2, sampled drafts", SpecDecoder(model, head, k=2, compile=True)),
        ("k=1, sampled drafts", SpecDecoder(model, head, k=1, compile=True)),
        ("k=3, sampled drafts, eager", SpecDecoder(model, head, k=3, compile=False))]
for name, dec in runs:
    kept = []

    def one(i):
        out, acc = dec.generate(prompt, 2, sampling=smp, seed=5000 + i, sampled_drafts=True)
        kept.append(acc[0] if acc else 0)
        return out
    c = {}
    for i in range(A.n):
        t = tuple(one(i)[:2])
        c[t] = c.get(t, 0) + 1
    print(f"  {name}: first-step drafts kept {np.bincount(kept, minlength=dec.k + 1).tolist()}")
    ok &= gof(c, exact, f"{name} vs exact") > ALPHA
print("SAMPLED-DRAFTS TEST PASSED" if ok else "SAMPLED-DRAFTS TEST FAILED")

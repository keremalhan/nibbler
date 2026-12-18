"""Lossless speculative sampling: exactness tests (toy scale).

 1. enumeration: for random verify rows on a small vocabulary and several sampler settings (temperature, top-p, min-p,
    top-k; drafts = the argmax, a random token, a filtered-out token, a sure token), the exact probability of every
    possible step outcome (a drafts kept, then token x), computed from step_dist's acceptance probabilities and
    residual rows, equals the target sequence probability prod_j p_j(d_{j+1}) * p_a(x) (max abs error printed);
 2. sample_step's random selection: 40,000 steps with fixed rows -> outcome frequencies vs the enumeration
    (chi-square goodness of fit);
 3. end to end on a toy model: the first two tokens sampled by mlx-lm's own sampler (generate_step + make_sampler)
    and by SpecDecoder (k = 2, drafts = the greedy continuation, so both acceptance and rejection occur; and k = 1
    and 3 with the random MTP head), each vs the exact target from mlx-lm's logprobs (chi-square goodness of fit),
    and stock vs speculative (chi-square homogeneity).
Drafts sampled from the head: test_sampling_q.py.
  python nibbler/mtp/test_sampling.py [--n 3000]
"""
import argparse, itertools, os, sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import mlx.core as mx  # noqa: E402
import numpy as np  # noqa: E402
from mlx_lm.generate import generate_step  # noqa: E402
from mlx_lm.sample_utils import make_sampler  # noqa: E402
from chisq import chi2_sf  # noqa: E402


class chi2:
    sf = staticmethod(chi2_sf)


def chi2_contingency(table):
    t = np.asarray(table, dtype=np.float64)
    e = t.sum(1, keepdims=True) * t.sum(0, keepdims=True) / t.sum()
    stat = float(((t - e) ** 2 / e).sum())
    df = (t.shape[0] - 1) * (t.shape[1] - 1)
    return stat, chi2_sf(stat, max(df, 1)), df, e

from common import toy_model  # noqa: E402
from spec_engine import Sampling, SpecDecoder, sample_step, step_dist  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--n", type=int, default=3000, help="samples per sampler in test 3")
A = ap.parse_args()
ok = True
ALPHA = 1e-3


def softmax64(row):
    x = np.array(row.astype(mx.float32), dtype=np.float64)
    if not np.isfinite(x).any():                    # an empty residual (the draft held all the mass)
        return np.zeros_like(x)
    m = np.max(x[np.isfinite(x)])
    e = np.where(np.isfinite(x), np.exp(x - m), 0.0)
    return e / e.sum()


def gof(counts, probs, name):
    """chi-square goodness of fit; cells with expected count < 5 merged into one"""
    n = sum(counts.values())
    keys = set(counts) | set(probs)
    small_o = small_e = 0.0
    stat, df = 0.0, -1
    for kk in keys:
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
        stat, df = float("inf"), max(df, 1)          # mass where the target has none
    p = chi2.sf(stat, max(df, 1))
    print(f"  {name}: chi2 {stat:.1f}, df {max(df, 1)}, p = {p:.3g}")
    return p


# ------------------------------------------------------------------ 1 + 2: one step on synthetic rows
print("1. enumeration of one step vs the target")
rng = np.random.default_rng(0)
V = 12
settings = [Sampling(0.7, top_p=0.8, top_k=5), Sampling(1.0), Sampling(0.5, min_p=0.1), Sampling(1.3, top_k=3),
            Sampling(0.7, top_k=1)]
worst = 0.0
cases = []
for si, smp in enumerate(settings):
    for trial in range(6):
        k = 1 + trial % 3
        L = k + 1
        logits = mx.array((rng.normal(size=(L, V)) * 2).astype(np.float32)).astype(mx.bfloat16)
        lp = logits - mx.logsumexp(logits, axis=-1, keepdims=True)
        s = smp.scaled(lp)
        P = [softmax64(s[j]) for j in range(L)]
        drafts = []
        for j in range(k):
            kind = (trial + j) % 4
            if kind == 0:
                drafts.append(int(np.argmax(P[j])))
            elif kind == 1:
                drafts.append(int(rng.integers(V)))
            elif kind == 2:
                z = np.nonzero(P[j] == 0)[0]
                drafts.append(int(z[0]) if len(z) else int(rng.integers(V)))
            else:
                drafts.append(int(np.argmax(P[j])))
        d = mx.array(drafts, dtype=mx.int32)
        pd, r = step_dist(s, d)
        pd = np.array(pd, dtype=np.float64)
        R = [softmax64(r[j]) for j in range(L)]
        spec, target = {}, {}
        for m in range(L):                               # m drafts kept, then token x
            keep = float(np.prod(pd[:m]))
            keep_t = float(np.prod([P[j][drafts[j]] for j in range(m)]))
            for x in range(V):
                if m < k:
                    if x == drafts[m]:
                        continue                         # that outcome is "m+1 drafts kept ..."
                    spec[(m, x)] = keep * (1 - pd[m]) * R[m][x]
                    target[(m, x)] = keep_t * P[m][x]
                else:
                    spec[(m, x)] = keep * R[k][x]
                    target[(m, x)] = keep_t * P[k][x]
        err = max(abs(spec[kk] - target[kk]) for kk in spec)
        worst = max(worst, err, abs(sum(spec.values()) - 1))
        cases.append((smp, s, d, spec))
print(f"  {len(cases)} cases: max |P_spec - P_target| = {worst:.2e} (sums to 1 within {worst:.1e})")
ok &= worst < 1e-6

print("2. sample_step's random selection vs the enumeration (40,000 steps per case)")
for ci in (0, 7, 14, 26):
    smp, s, d, spec = cases[ci]
    inp = mx.concatenate([mx.array([0], dtype=mx.int32), d])
    N = 40000
    keys = mx.random.split(mx.random.key(ci), N)
    ys, as_ = [], []
    for c0 in range(0, N, 2000):
        out = [sample_step(s, inp, keys[i]) for i in range(c0, c0 + 2000)]
        mx.eval(out)
        ys += [np.array(y) for y, _ in out]
        as_ += [int(a.item()) for _, a in out]
    counts = {}
    for y, a in zip(ys, as_):
        kk = (a, int(y[a]))
        counts[kk] = counts.get(kk, 0) + 1
    ok &= gof(counts, spec, f"case {ci} ({smp}, k={d.shape[0]})") > ALPHA

# ------------------------------------------------------------------ 3: end to end on a toy model
print("3. first two tokens on a toy model: stock sampler vs speculative sampling vs the exact target")
model, head = toy_model()
Vt = model.language_model.args.vocab_size
prompt = [(17 * i + 3) % Vt for i in range(23)]
smp = Sampling(0.6, top_p=0.9, top_k=5)
stock = make_sampler(temp=smp.temp, top_p=smp.top_p, top_k=smp.top_k)
ref = [t for t, _ in generate_step(mx.array(prompt), model, max_tokens=6, sampler=make_sampler(temp=0.0))]


def forced(t):
    return lambda lp: mx.array([t], dtype=mx.uint32)


def stock_logprobs(prefix):
    """mlx-lm's logprobs for the token after prompt + prefix, computed exactly as stock sampling does"""
    if not prefix:
        return next(generate_step(mx.array(prompt), model, max_tokens=1, sampler=forced(0)))[1]
    seq = list(prefix)

    def smp_fn(lp):
        return mx.array([seq.pop(0)], dtype=mx.uint32) if seq else mx.array([0], dtype=mx.uint32)
    it = generate_step(mx.array(prompt), model, max_tokens=len(prefix) + 1, sampler=smp_fn)
    out = list(it)
    return out[len(prefix)][1]


p1 = softmax64(smp.scaled(stock_logprobs([])[None])[0])
exact = {}
for t1 in np.nonzero(p1 > 0)[0]:
    p2 = softmax64(smp.scaled(stock_logprobs([int(t1)])[None])[0])
    for t2 in np.nonzero(p2 > 0)[0]:
        exact[(int(t1), int(t2))] = p1[t1] * p2[t2]
print(f"  target support {len(exact)} pairs, p(t1 = greedy) = {p1[ref[0]]:.3f}")


class GreedyOracle(SpecDecoder):
    """drafts = the greedy continuation (true for the sampled prefix often enough to exercise acceptance)"""
    def mtp_pass(self, hid, toks, pos, S, mkv):
        out, _, mkv = super().mtp_pass(hid, toks, pos, S, mkv)
        seq = mx.array(prompt + ref + [0] * 64, dtype=mx.int32)
        return out, seq[pos + mx.arange(toks.shape[0]) + 2], mkv


def sample_pairs(fn, n):
    c = {}
    for i in range(n):
        t = tuple(fn(i)[:2])
        c[t] = c.get(t, 0) + 1
    return c


mx.random.seed(123)
cs = sample_pairs(lambda i: [t for t, _ in generate_step(mx.array(prompt), model, max_tokens=2, sampler=stock)], A.n)
pv = gof(cs, exact, "stock mlx-lm sampler vs exact")
runs = [("speculative k=2, greedy-continuation drafts", GreedyOracle(model, head, k=2, compile=True)),
        ("speculative k=1, random MTP head", SpecDecoder(model, head, k=1, compile=True)),
        ("speculative k=3, random MTP head, eager", SpecDecoder(model, head, k=3, compile=False))]
for name, dec in runs:
    accepted = []

    def one(i):
        out, acc = dec.generate(prompt, 2, sampling=smp, seed=1000 + i)
        accepted.append(acc[0] if acc else 0)
        return out
    cp = sample_pairs(one, A.n)
    print(f"  {name}: first-step drafts kept: {np.bincount(accepted, minlength=dec.k + 1).tolist()}")
    ok &= gof(cp, exact, f"{name} vs exact") > ALPHA
    keys = sorted(set(cs) | set(cp))
    table = np.array([[cs.get(kk, 0) for kk in keys], [cp.get(kk, 0) for kk in keys]])
    table = table[:, table.sum(0) >= 10]
    _, ph, _, _ = chi2_contingency(table)
    print(f"  stock vs {name}: chi-square homogeneity p = {ph:.3g}")
    ok &= ph > ALPHA
print("SAMPLING TEST PASSED" if ok else "SAMPLING TEST FAILED")

"""Speculative decoding on the paged stores (the long path), toy model. A sparse policy with a small
window (2 pages of 64) and 2 selected pages per KV head, so the page selection decides what each row sees:
  1 causality: one verify pass with drafts (d1, d2, d3) and again with d2, d3 changed (and with d1 changed): rows 0
    and 1 (row 0) are bit-identical, on the fused multi-row call (pages chosen by row 0) and on the per-row calls.
    Control: the same check with the opt-in selection by every row (verify_select "all") shows row 0 moving with
    the drafts (the bias that call would put into speculative sampling)
  2 row 0 = the plain long path's decode: the verify pass's row-0 logprobs equal mlx-lm's first decode step on the
    same prefilled stores (row-exact verify: bit for bit; fused and per-row)
  3 greedy, per-row calls, row-exact verify, k = 2 and 3: the tokens equal mlx-lm's plain greedy decoding on the paged
    stores (generate_step + the patched attention), 400 tokens, with the head's own drafts (window forced to 96
    positions, so it slides; and the full window) and with oracle drafts (the known continuation with an irregular
    third made wrong: steps keep 0..k drafts, the stores trim 0..k rows). The fused call with oracle drafts: the first
    token equal (rows 1..k use row 0's pages, so later tokens may differ); with a page budget that covers every page
    (no selection to differ) the fused call follows plain greedy decoding
  4 exact enumeration: from one fixed state, the exact probability of every outcome of one speculative-sampling
    step (a drafts kept, then x), from the verify pass's rows, equals prod_j p_j(d_{j+1}) * p_a(x) of the same rows;
    N steps with different keys from that state -> outcome frequencies vs that enumeration (chi-square), native and
    row-exact verify, fused call, drafts = the greedy continuation (so 0..3 drafts are kept)
  5 seeded reproducibility: the same seed twice -> the same tokens; another seed -> other tokens
  6 stop tokens and max_new end the reply as on the dense path
  python nibbler/mtp/test_paged.py [--n 4000]
"""
import argparse, importlib.util, os, sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
LONGCTX = os.path.join(os.path.dirname(HERE), "longctx")
if LONGCTX not in sys.path:
    sys.path.append(LONGCTX)
import mlx.core as mx  # noqa: E402
import numpy as np  # noqa: E402
from mlx_lm.generate import generate_step  # noqa: E402

from chisq import chi2_sf  # noqa: E402
from common import toy_model  # noqa: E402
from spec_engine import Sampling, SpecDecoder, step_dist  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--n", type=int, default=4000, help="sampled steps per verify kind in test 4")
A = ap.parse_args()

_spec = importlib.util.spec_from_file_location("longctx_patch", os.path.join(LONGCTX, "patch.py"))
lp = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(lp)
from paged_cache import PagedKVCache, SparsePolicy  # noqa: E402

model, head = toy_model()
lp.enable(model)
V = model.language_model.args.vocab_size
body = model.language_model.model
STEP = 256
POLICY = dict(mode="sparse", top_k=2, budget_c=0.0, sink_pages=1, window_pages=2, agg="lse", rerank=0, kernel=True,
              share=False, remap=False, dense_below=0)
ok = True


def check(name, cond, info=""):
    global ok
    ok &= bool(cond)
    print(("PASS " if cond else "FAIL ") + name + (f"  {info}" if info else ""), flush=True)


def new_cache(n_cap, **pol):
    return lp.make_cache(model, SparsePolicy(**dict(POLICY, **pol)), bits=8, exact=128, capacity=n_cap)


def prefill(cache, tokens, W=4096):
    """the long path's prefill of tokens (= prompt[:-1]) exactly as generate_step chunks it, keeping the model body's
    output (the MTP head's input form) for the last W positions"""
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


def plain(prompt, n, sampler=None):
    return plain_pol(prompt, n, sampler)


def plain_pol(prompt, n, sampler=None, **pol):
    cache = new_cache(len(prompt) + n + 64, **pol)
    out = []
    for t, lpv in generate_step(mx.array(prompt), model, max_tokens=n, prompt_cache=cache, prefill_step_size=STEP,
                                sampler=sampler or (lambda x: mx.argmax(x, axis=-1))):
        out.append((int(t), lpv))
    return out


def verify_rows(dec, cache, st, inp):
    """one verify pass over inp (k+1 tokens) at the stores' end -> logprobs [L, V] fp32; the stores trimmed back"""
    paged = [c for c in cache if isinstance(c, PagedKVCache)]
    n0 = paged[0].offset
    _, lpv, _ = dec.main_pass_compiled(mx.array(inp, dtype=mx.int32), mx.array(n0, dtype=mx.int32), n0 + len(inp),
                                       st, None, logprobs=True)
    lpv = lpv.astype(mx.float32)
    mx.eval(lpv)
    for c in paged:
        c.trim(len(inp))
    assert paged[0].offset == n0
    return np.array(lpv)


def oracle(dec, ref, P, wrong=True):
    """drafts taken from a known continuation (the random toy head never guesses right); wrong: an irregular third of
    them made wrong, so steps keep 0..k drafts and the stores trim 0..k rows"""
    k = dec.k
    arr = mx.array(list(ref) + [0] * (k + 8), dtype=mx.int32)
    tab = mx.array(np.random.RandomState(0).rand(arr.size) < (0.3 if wrong else 0.0))

    def chain(g_last, d1, pos0, S, mkv):
        idx = pos0.astype(mx.int32) - (P - 1)
        out = []
        for j in range(k):
            t = mx.take(arr, mx.clip(idx + j, 0, arr.size - 1))
            bad = mx.take(tab, mx.clip(idx + j, 0, arr.size - 1))
            out.append(mx.where(bad, (t + 1) % V, t))
        return out, mkv
    dec.chain = chain
    return dec


def start(dec, prompt, cache, W=4096):
    h = prefill(cache, prompt[:-1], W=W)
    state, _, _ = dec.paged_start(prompt, cache, h)
    return state


P1 = [(37 * i * i + 11 * i + 5) % V for i in range(1500)]
P2 = [(13 * i * i + 7 * i + 1) % V for i in range(1100)]

# ---------------------------------------------------------------- 1 causality, 2 row 0 = plain decode
import spec_engine as SE  # noqa: E402
for inv in (True, False):
    dec = SpecDecoder(model, head, k=3, compile=True, invariant=inv)
    tag = "row-exact" if inv else "native"
    ref = np.array(plain(P1, 1)[0][1].astype(mx.float32))
    for fused in (True, False):
        dec.paged_fused = fused
        cache = new_cache(len(P1) + 64)
        st = start(dec, P1, cache)["st"]
        x = P1[-1]
        a = verify_rows(dec, cache, st, [x, 11, 22, 33])
        b = verify_rows(dec, cache, st, [x, 11, 44, 55])
        c = verify_rows(dec, cache, st, [x, 66, 22, 33])
        name = "fused" if fused else "per-row"
        check(f"1 causality ({tag}, {name}): rows 0-1 unchanged when d2, d3 change; row 0 unchanged when d1 changes",
              np.array_equal(a[:2], b[:2]) and np.array_equal(a[0], c[0]),
              f"max |row0 a-b| {np.abs(a[0] - b[0]).max():.3g}, |row1 a-b| {np.abs(a[1] - b[1]).max():.3g}, "
              f"|row0 a-c| {np.abs(a[0] - c[0]).max():.3g}")
        d0 = np.abs(a[0] - ref).max()
        check(f"2 row 0 = plain long-path decode ({tag}, {name})", d0 == 0 if inv else d0 < 0.1,
              f"max |logprob diff| {d0:.3g}")
    if inv:                     # control: the opt-in selection by every row's queries, called directly
        dec.paged_fused = True
        cache = new_cache(len(P1) + 64, verify_select="all")
        st = start(dec, P1, cache)["st"]
        orig = SE.paged_attend
        SE.paged_attend = lambda cache_, q, k, v, scale, rope, fused=True: cache_.attend_rows(q, k, v, scale, rope=rope)
        try:
            a = verify_rows(dec, cache, st, [x, 11, 22, 33])
            b = verify_rows(dec, cache, st, [x, 11, 44, 55])
        finally:
            SE.paged_attend = orig
        print(f"     control, pages ranked by every row: max |row0 a-b| {np.abs(a[0] - b[0]).max():.3g} "
              f"(> 0: row 0 would move with the drafts after it)", flush=True)

# ---------------------------------------------------------------- 3 greedy = plain greedy (per-row calls)
ref_toks = [t for t, _ in plain(P2, 400)]
for k in (2, 3):
    for win, drafts in ((96, "head"), (8192, "head"), (8192, "oracle")):
        dec = SpecDecoder(model, head, k=k, compile=True)
        dec.paged_fused, dec.mtp_window = False, win
        if drafts == "oracle":
            oracle(dec, ref_toks, len(P2))
        cache = new_cache(len(P2) + 400 + 64)
        h = prefill(cache, P2[:-1], W=win)
        out, acc, info = dec.generate_paged(P2, cache, h, 400)
        first = next((i for i, (u, w) in enumerate(zip(out, ref_toks)) if u != w), None)
        tps = (sum(acc) + len(acc)) / len(acc)
        check(f"3 greedy per-row k={k}, {drafts} drafts, head window {win}: == plain greedy on the paged stores "
              f"(400 tokens)" + (", steps keep 0..k drafts" if drafts == "oracle" else ""),
              out == ref_toks and (drafts != "oracle" or (tps > 1.5 and set(acc) == set(range(k + 1)))),
              f"first difference at {first}, tokens/step {tps:.2f}, kept per step {sorted(set(acc))}, "
              f"head window {info['window']}")
    dec = oracle(SpecDecoder(model, head, k=k, compile=True), ref_toks, len(P2))
    cache = new_cache(len(P2) + 400 + 64)
    h = prefill(cache, P2[:-1])
    out, acc, _ = dec.generate_paged(P2, cache, h, 400)
    same = sum(u == w for u, w in zip(out, ref_toks))
    first = next((i for i, (u, w) in enumerate(zip(out, ref_toks)) if u != w), len(out))
    check(f"3 greedy fused k={k}, oracle drafts: first token = plain greedy's", out[0] == ref_toks[0],
          f"equal up to token {first}; {same}/400 positions equal (rows 1..k use row 0's pages); tokens/step "
          f"{(sum(acc) + len(acc)) / len(acc):.2f}")
    # the same with a page budget that covers every page: the selection cannot differ, so the fused rows must
    # follow plain decoding (up to the summation order of their window split)
    ref_full = [t for t, _ in plain_pol(P2, 400, top_k=10 ** 4)]
    dec = oracle(SpecDecoder(model, head, k=k, compile=True), ref_full, len(P2))
    cache = new_cache(len(P2) + 400 + 64, top_k=10 ** 4)
    h = prefill(cache, P2[:-1])
    out, acc, _ = dec.generate_paged(P2, cache, h, 400)
    first = next((i for i, (u, w) in enumerate(zip(out, ref_full)) if u != w), len(out))
    check(f"3 greedy fused k={k}, oracle drafts, every page selected: follows plain greedy", first >= 200,
          f"equal up to token {first}; tokens/step {(sum(acc) + len(acc)) / len(acc):.2f}")

# ---------------------------------------------------------------- 4 exact enumeration + sampling
smp = Sampling(0.9, top_p=0.95, top_k=20)


def softmax64(row):
    x = np.asarray(row, dtype=np.float64)
    fin = np.isfinite(x)
    if not fin.any():
        return np.zeros_like(x)
    e = np.where(fin, np.exp(x - x[fin].max()), 0.0)
    return e / e.sum()


ref1 = [t for t, _ in plain(P1, 8)]
for inv in (False, True):
    tag = "row-exact" if inv else "native"
    dec = oracle(SpecDecoder(model, head, k=3, compile=True, invariant=inv), ref1, len(P1), wrong=False)
    cache = new_cache(len(P1) + 64)
    state0 = start(dec, P1, cache)
    st = state0["st"]
    inp = [int(t) for t in state0["inp"].tolist()]
    lpv = verify_rows(dec, cache, st, inp)
    s_ = smp.scaled(mx.array(lpv).astype(mx.bfloat16))
    rows = [softmax64(np.array(s_[j].astype(mx.float32))) for j in range(dec.k + 1)]
    # exact outcome probabilities from step_dist (acceptance probabilities and residual rows)
    pd, r = step_dist(s_, mx.array(inp[1:], dtype=mx.int32))
    pd = np.array(pd, dtype=np.float64)
    exact, target = {}, {}
    keep = 1.0
    for j in range(dec.k + 1):
        rr = softmax64(np.array(r[j].astype(mx.float32)))
        w_rej = (1 - pd[j]) if j < dec.k else 1.0
        for x in np.nonzero(rr)[0]:
            exact[(j, int(x))] = keep * w_rej * rr[x]
            tp = np.prod([rows[i][inp[i + 1]] for i in range(j)]) * rows[j][x]
            target[(j, int(x))] = tp
        if j < dec.k:
            keep *= pd[j]
    err = max(abs(exact[o] - target.get(o, 0.0)) for o in exact)
    check(f"4 enumeration ({tag}): step outcome probabilities = target sequence probabilities",
          err < 1e-6 and abs(sum(exact.values()) - 1) < 1e-6, f"max abs error {err:.2e}, outcomes {len(exact)}")
    # sampled steps from the same state
    dec.sampling = smp
    counts = {}
    paged = [c for c in cache if isinstance(c, PagedKVCache)]
    keys = mx.random.split(mx.random.key(12345), A.n)
    for t in range(A.n):
        state0["key"] = keys[t]
        _, p, a = dec.step(state0, len(P1) - 1, None)
        mx.eval(p, a)
        n = int(a.item())
        o = (n, int(p[n].item()))
        counts[o] = counts.get(o, 0) + 1
        for c in paged:
            c.trim(dec.k + 1)
    dec.sampling = None
    dec._mtp_base = 0
    big = {o: e * A.n for o, e in exact.items() if e * A.n >= 5}
    rest_e = A.n - sum(big.values())
    obs = [counts.get(o, 0) for o in big]
    rest_o = A.n - sum(obs)
    exp_ = list(big.values()) + ([rest_e] if rest_e >= 5 else [])
    obs = obs + ([rest_o] if rest_e >= 5 else [])
    stat = sum((o_ - e_) ** 2 / e_ for o_, e_ in zip(obs, exp_))
    df = max(len(exp_) - 1, 1)
    pval = chi2_sf(stat, df)
    kept = [sum(c_ for (j, _), c_ in counts.items() if j == m) / A.n for m in range(dec.k + 1)]
    check(f"4 sampled steps ({tag}, fused, greedy-continuation drafts): outcome frequencies vs the enumeration "
          f"(chi-square, alpha 1e-3)", pval > 1e-3,
          f"chi2 {stat:.1f}, df {df}, p {pval:.3f}, N {A.n}, drafts kept 0..3: {[round(x, 3) for x in kept]}")

# ---------------------------------------------------------------- 5 seeded reproducibility, 6 stop / max_new
dec = SpecDecoder(model, head, k=3, compile=True, invariant=False)
runs = []
for seed in (5, 5, 6):
    cache = new_cache(len(P2) + 200 + 64)
    h = prefill(cache, P2[:-1])
    runs.append(dec.generate_paged(P2, cache, h, 200, sampling=smp, seed=seed)[0])
check("5 seeded: the same seed twice -> the same 200 tokens; another seed -> others",
      runs[0] == runs[1] and runs[0] != runs[2], f"{sum(u == w for u, w in zip(runs[0], runs[2]))}/200 equal to seed 6")
stop = runs[0][37]
cache = new_cache(len(P2) + 200 + 64)
h = prefill(cache, P2[:-1])
out, _, _ = dec.generate_paged(P2, cache, h, 200, sampling=smp, seed=5, stop_ids=(stop,))
j = runs[0].index(stop)
cache = new_cache(len(P2) + 200 + 64)
h = prefill(cache, P2[:-1])
out2, _, _ = dec.generate_paged(P2, cache, h, 23, sampling=smp, seed=5)
check("6 a stop token ends the reply (included); max_new caps it", out == runs[0][:j + 1] and out2 == runs[0][:23],
      f"stop at {j}, lengths {len(out)} / {len(out2)}")
print("ALL PASS" if ok else "SOME FAILED", flush=True)
sys.exit(0 if ok else 1)

"""Fused page selection (paged_select.py) on toy shapes (no model).
    python nibbler/longctx/test_select.py

Math (float32 in the kernels, float64 in the reference):
  quest    Quest bound of every candidate page for the selection rows (row 0 of the 8 query heads of a KV head),
           z = bound * scale, per-row log-sum-exp over the candidates, page score max_r(z - lse_r), the KC best
  rerank   exact logits of the KC candidates' stored keys, per-row lse over all candidate tokens,
           page score max_r max_t(z - lse_r), the kk best, ascending; ties: the lower page
Checks, every width 8/8, 8/4, 8/3, 4/4, 3/3, with and without sinks, rerank on and off, all-candidates budgets:
  1 the kernels' float32 page scores (both stages) == the float64 reference within float32 rounding
  2 the top-k (radix select) == numpy's exact top-k of the kernels' own float32 scores, ties to the lower page, bit
    for bit (the selection is a deterministic function of the scores)
  3 against the full float64 reference: pages that differ only at near-ties within the measured score error
  4 a 4-row verify q selects with row 0 only: same scores and pages as q[:, :, :1], bit for bit
  5 bitwise-equal pages (exact ties) -> the lower pages"""
import os, sys, zlib

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import mlx.core as mx  # noqa: E402

from paged_cache import PagedKVCache, SparsePolicy  # noqa: E402
from paged_select import fused_select  # noqa: E402

H, G, D, P = 2, 8, 256, 64
SCALE = 1.0 / 16
FAIL = []


def check(name, ok, detail=""):
    print(f"{'PASS' if ok else 'FAIL'}  {name}  {detail}", flush=True)
    if not ok:
        FAIL.append(name)


def f64(x):
    return np.array(x.astype(mx.float32)).astype(np.float64)


def fkey(a32):
    u = np.asarray(a32, dtype=np.float32).view(np.uint32).astype(np.uint64)
    return np.where(u & 0x80000000, (~u) & 0xFFFFFFFF, u | 0x80000000).astype(np.int64)


def topk_exact(a32, k):
    """numpy top-k of float32 scores with the kernels' order: larger first, ties to the lower index; ascending"""
    kk = fkey(a32)
    order = np.lexsort((np.arange(len(kk)), -kk))
    return np.sort(order[:k])


def bf16r(x):
    """float64 -> float32 -> bf16 (round to nearest even) -> float64, as MLX rounds a matmul's float32 sums"""
    u = np.asarray(x, dtype=np.float32).view(np.uint32).astype(np.uint64)
    u = ((u + 0x7FFF + ((u >> 16) & 1)) & 0xFFFF0000).astype(np.uint32)
    return u.view(np.float32).astype(np.float64)


BF16 = [False]          # the reference rounds the score sums to bf16 (the kernels' default mode)


def quest_ref(cache, q, s, c1):
    summ = f64(cache.summ[0])
    qr = f64(q[0, :, 0, :]).reshape(H, G, D)
    out = []
    for h in range(H):
        qq = np.concatenate([np.maximum(qr[h], 0), np.minimum(qr[h], 0)], axis=-1)
        z = summ[h, s:c1] @ qq.T
        z = (bf16r(z) if BF16[0] else z) * SCALE
        m = z.max(axis=0)
        out.append((z - (m + np.log(np.exp(z - m).sum(axis=0)))).max(axis=1))
    return np.stack(out)


def rerank_ref(cache, q, cand):
    qr = f64(q[0, :, 0, :]).reshape(H, G, D)
    pk, sk, bk = cache.stored(0, cache.offset)[0]          # dequantized in float32 (as the kernels and qmm do)
    Kst = np.array(mx.dequantize(pk, sk.astype(mx.float32), bk.astype(mx.float32), group_size=64,
                                 bits=cache.k_bits))[0].astype(np.float64)
    out = []
    for h in range(H):
        Kc = np.concatenate([Kst[h, p * P:(p + 1) * P] for p in cand[h]], axis=0)
        zt = qr[h] @ Kc.T
        zt = (bf16r(zt) if BF16[0] else zt) * SCALE
        mt = zt.max(axis=1, keepdims=True)
        lt = mt + np.log(np.exp(zt - mt).sum(axis=1, keepdims=True))
        out.append((zt - lt).reshape(G, len(cand[h]), P).max(axis=(0, 2)))
    return np.stack(out)


def build(bits, n, seed, tie=None):
    key = mx.random.key(seed)
    k1, k2, k3 = mx.random.split(key, 3)
    c = PagedKVCache(SparsePolicy(), 0, P, bits=bits, capacity=n + 128)
    k = mx.random.normal((1, H, n, D), key=k1).astype(mx.bfloat16)
    hot = mx.random.randint(0, n // P, (12,), key=k3).tolist()        # a few pages with large keys
    for p in hot:
        k[:, :, p * P:(p + 1) * P, :] = k[:, :, p * P:(p + 1) * P, :] * 3
    if tie:                    # pages tie[0]..tie[1]-1: bitwise copies of one hot page (they lead both stages)
        a0, a1 = tie
        hp = k[:, :, a0 * P:(a0 + 1) * P, :] * 4
        for p in range(a0, a1):
            k[:, :, p * P:(p + 1) * P, :] = hp
    v = mx.random.normal((1, H, n, D), key=k2).astype(mx.bfloat16)
    for a in range(0, n, 8192):
        c.append(k[:, :, a:a + 8192], v[:, :, a:a + 8192])
        mx.eval(c.state)
    return c


def case(bits, n, s, kk, rerank, rq=1):
    seed = zlib.crc32(repr((bits, n, s, kk, rerank, rq)).encode()) % 100000
    c = build(bits, n, seed)
    c1 = n // P - 64
    q = (mx.random.normal((1, H * G, rq, D), key=mx.random.key(seed + 7)) * 1.5).astype(mx.bfloat16)
    kc = 8 * kk
    sel, qa, cand, ra, zb = fused_select(q, c.summ, c.k, c.k_bits, s, c1, kk, kc, SCALE, rerank=rerank, debug=True,
                                         bf16=BF16[0])
    mx.eval(sel, qa, cand, zb)
    sel, qa, cand, zb = np.array(sel)[0], np.array(qa), np.array(cand), np.array(zb)
    ra = None if ra is None else np.array(ra)
    ncand = c1 - s
    kc_ = min(kc if rerank else kk, ncand)
    # 1 + 2 quest stage
    aref = quest_ref(c, q, s, c1)
    eq = float(np.abs(qa - aref).max())
    zref = []                                    # the per-row Quest logits, as the kernel stores them
    summ, qr = f64(c.summ[0]), f64(q[0, :, 0, :]).reshape(H, G, D)
    for h in range(H):
        qq = np.concatenate([np.maximum(qr[h], 0), np.minimum(qr[h], 0)], axis=-1)
        z = summ[h, s:c1] @ qq.T
        zref.append((bf16r(z) if BF16[0] else z) * SCALE)
    zref = np.stack(zref)
    flips_q = float(np.mean(np.abs(zb - zref) > 1e-4 * np.maximum(1.0, np.abs(zref))))
    top_ok = all(np.array_equal(cand[h], s + topk_exact(qa[h], kc_)) for h in range(H))
    # rerank stage, on the kernel's own candidates
    er, fin_ok = 0.0, True
    if ra is not None:
        rref = rerank_ref(c, q, cand)
        er = float(np.abs(ra - rref).max())
        fin_ok = all(np.array_equal(sel[h], cand[h][topk_exact(ra[h], kk)]) for h in range(H))
    else:
        fin_ok = all(np.array_equal(sel[h], cand[h][:kk]) for h in range(H))
    # 3 against the float64 reference end to end
    diff, explained = 0, True
    for h in range(H):
        rc = s + np.sort(np.lexsort((np.arange(ncand), -aref[h]))[:kc_])
        if ra is not None and kk < kc_:
            rs = rerank_ref(c, q, [rc] * H)[h]
            rsel = np.sort(rc[np.lexsort((np.arange(len(rc)), -rs))[:kk]])
        else:
            rsel = rc[:kk]
        d = set(sel[h].tolist()) ^ set(rsel.tolist())
        diff += len(d) // 2
        if d:      # every differing page must sit within the score error of the cut (either stage)
            qa_cut = np.sort(aref[h])[::-1][kc_ - 1]
            for p in d:
                i = p - s
                near_q = abs(aref[h][i] - qa_cut) <= 4 * eq + 1e-6
                near_r = True
                if ra is not None and kk < kc_ and p in cand[h]:
                    rr = rerank_ref(c, q, [cand[h]] * H)[h]
                    cut = np.sort(rr)[::-1][kk - 1]
                    near_r = abs(rr[list(cand[h]).index(p)] - cut) <= 4 * er + 1e-6
                explained &= near_q or near_r
    asc = all(np.all(np.diff(sel[h].astype(np.int64)) > 0) for h in range(H))
    return dict(eq=eq, er=er, top_ok=top_ok, fin_ok=fin_ok, diff=diff, explained=explained, asc=asc, sel=sel, qa=qa,
                flips=flips_q)


for mode in (False, True):
  BF16[0] = mode
  for bits in (8, (8, 4), (8, 3), 4, 3):
    for (n, s, kk, rr) in ((64 * 400, 1, 32, True), (64 * 1200, 1, 60, True), (64 * 1200, 0, 60, True),
                           (64 * 400, 1, 32, False), (64 * 120, 1, 40, True), (64 * 100, 1, 35, False),
                           (64 * 2400, 1, 78, True), (64 * 2400, 1, 140, True)):    # 1,120 candidates > 1,024
        r = case(bits, n, s, kk, rr)
        if mode:        # bf16 scores: rare one-ulp rounding flips; the top-k still exact on the kernels' own scores
            ok = r["top_ok"] and r["fin_ok"] and r["asc"] and r["flips"] < 0.001 and r["explained"]
        else:
            ok = r["top_ok"] and r["fin_ok"] and r["asc"] and r["eq"] < 1e-3 and r["er"] < 1e-3 and r["explained"]
        check(f"{'bf16' if mode else 'f32 '} bits={bits!s:7} n={n:6} s={s} kk={kk:3} rerank={rr!s:5}", ok,
              f"score err quest {r['eq']:.1e} rerank {r['er']:.1e} (Quest logits off: {r['flips']:.3%}); top-k exact "
              f"{r['top_ok'] and r['fin_ok']}; vs float64: {r['diff']} page(s) differ{' (near-tie)' if r['diff'] else ''}")
BF16[0] = False

a = case(8, 64 * 400, 1, 32, True, rq=1)
b = case(8, 64 * 400, 1, 32, True, rq=4)
# same seed derivation differs by rq: rebuild with one q of 4 rows and compare to its own row 0
c = build(8, 64 * 400, 99)
q4 = (mx.random.normal((1, H * G, 4, D), key=mx.random.key(5)) * 1.5).astype(mx.bfloat16)
q1 = mx.contiguous(q4[:, :, :1, :])
r4 = fused_select(q4, c.summ, c.k, c.k_bits, 1, 400 - 64, 32, 256, SCALE, debug=True)
r1 = fused_select(q1, c.summ, c.k, c.k_bits, 1, 400 - 64, 32, 256, SCALE, debug=True)
same = all(mx.array_equal(x, y).item() for x, y in zip(r4, r1) if x is not None)
check("4-row verify q selects with row 0 only: scores and pages == q[:, :, :1], bit for bit", same)

# 5 exact ties
c = build(8, 64 * 200, 5, tie=(10, 60))
q = mx.random.normal((1, H * G, 1, D), key=mx.random.key(3)).astype(mx.bfloat16)
s0, c1 = 1, 200 - 64
sel_q, qa, _, _, _ = fused_select(q, c.summ, c.k, c.k_bits, s0, c1, 5, 40, SCALE, rerank=False, debug=True)
sel_r, qa2, cand, ra, _ = fused_select(q, c.summ, c.k, c.k_bits, s0, c1, 5, 40, SCALE, rerank=True, debug=True)
qa, ra, cand = np.array(qa), np.array(ra), np.array(cand)
ok = True
for h in range(H):
    ok &= np.array_equal(np.array(sel_q)[0][h], s0 + topk_exact(qa[h], 5))
    ok &= np.array_equal(np.array(sel_r)[0][h], cand[h][topk_exact(ra[h], 5)])
    ok &= len(set(qa[h][10 - s0:60 - s0].tolist())) == 1          # the copies tie exactly
    ok &= np.array_equal(np.array(sel_q)[0][h], np.arange(10, 15))   # the 5 lowest of the 50 tied pages
    ok &= np.array_equal(cand[h], np.arange(10, 50))                  # quest: the 40 lowest
    ok &= np.array_equal(np.array(sel_r)[0][h], np.arange(10, 15))   # rerank: the 5 lowest
tie_in_q = [np.array(sel_q)[0][h].tolist() for h in range(H)]
tie_in_r = [np.array(sel_r)[0][h].tolist() for h in range(H)]
check("exact ties resolve to the lower pages (both stages)", ok, f"quest {tie_in_q}, rerank {tie_in_r}")

print("ALL PASS" if not FAIL else f"FAILED: {FAIL}")
sys.exit(1 if FAIL else 0)

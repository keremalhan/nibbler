"""Toy-shape correctness tests for paged_cache.py / session.py (no model; < 2 GB, < 1 min).

  python nibbler/longctx/test_toy.py

Shapes are the model's (2 KV heads, 16 query heads, head dim 256, pages of 64); the data is random.
Checks:
  1 prefill attention (chunks of 1100 / 2048 / 300 / ... incl. the padded short-chunk path) vs float32 reference
  2 page summaries == max / min of the stored keys
  3 decode: sparse with a budget covering every page == dense, bit for bit (bf16, 8-bit, 4-bit; qmm and dequant)
  4 decode: sparse with a small budget == float32 reference attention over exactly the selected tokens, and the
    selected pages are a correct top-k of the summary upper bounds (independent float32 recomputation)
  5 gather "take" == gather "along"
  6 trim + re-append == fresh cache
  7 growth without capacity == pre-allocated
  8 session save / load round trip: arrays identical, decode outputs identical
"""
import os, shutil, sys, tempfile
import numpy as np
import mlx.core as mx
from mlx_lm.models.cache import ArraysCache

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from paged_cache import PagedKVCache, SparsePolicy
import session

H, HQ, D, P = 2, 16, 256, 64
SCALE = D ** -0.5
FAIL = []


def check(name, ok, detail=""):
    print(f"{'PASS' if ok else 'FAIL'}  {name}  {detail}", flush=True)
    if not ok:
        FAIL.append(name)


def rand(*shape, seed=None):
    return mx.random.normal(shape, key=mx.random.key(seed) if seed is not None else None).astype(mx.bfloat16)


def ref_attention(q, K, V, mask=None, causal_offset=None):
    """float32 numpy attention. q (1,HQ,L,D), K/V (1,H,n,D); mask (H, n) bool of attended tokens (decode)."""
    q = np.array(q.astype(mx.float32)); K = np.array(K.astype(mx.float32)); V = np.array(V.astype(mx.float32))
    G = HQ // H
    L, n = q.shape[2], K.shape[2]
    out = np.zeros_like(q)
    for hq in range(HQ):
        h = hq // G
        s = q[0, hq] @ K[0, h].T * SCALE                       # (L, n)
        if causal_offset is not None:
            qi = np.arange(L)[:, None] + causal_offset
            s = np.where(np.arange(n)[None] <= qi, s, -np.inf)
        if mask is not None:
            s = np.where(mask[h][None], s, -np.inf)
        s = s - s.max(-1, keepdims=True)
        p = np.exp(s); p /= p.sum(-1, keepdims=True)
        out[0, hq] = p @ V[0, h]
    return out


def maxdiff(a, b):
    return float(np.abs(np.array(a.astype(mx.float32)) - np.asarray(b, dtype=np.float32)).max())


def fill(cache, n, seed=0, chunks=(1100, 2048)):
    """append n random tokens in prefill chunks; returns all K, V (bf16)."""
    K = rand(1, H, n, D, seed=seed); V = rand(1, H, n, D, seed=seed + 1)
    Q = rand(1, HQ, n, D, seed=seed + 2)
    a, i = 0, 0
    while a < n:
        b = min(n, a + chunks[i % len(chunks)]); i += 1
        o = cache.attend(Q[:, :, a:b], K[:, :, a:b], V[:, :, a:b], SCALE)
        mx.eval(o)
        a = b
    return K, V


# ---------------------------------------------------------------- 1 prefill attention
for bits in (None, 8, (8, 4), (8, 3)):
    c = PagedKVCache(SparsePolicy(mode="dense"), 3, bits=bits)       # the 1-token chunk decodes densely
    n = 9598
    K = rand(1, H, n, D, seed=1); V = rand(1, H, n, D, seed=2); Q = rand(1, HQ, n, D, seed=3)
    worst = 0.0
    a = 0
    for L in (1100, 2048, 2048, 2048, 2048, 300, 1, 5):         # 300 at offset 9300 > 8192 -> padded fused path
        b = a + L
        o = c.attend(Q[:, :, a:b], K[:, :, a:b], V[:, :, a:b], SCALE)
        Ks, Vs = c.dense_kv(0, b)                                # what the cache stores (dequantized if quantized)
        r = ref_attention(Q[:, :, a:b], Ks, Vs, causal_offset=a)
        worst = max(worst, maxdiff(o, r))
        a = b
    check(f"prefill attention vs float32 reference, bits={bits}", worst < 2e-2, f"max|diff| {worst:.2e}")

# ---------------------------------------------------------------- 1b quantized_sdpa == mlx-lm's (without the side effect)
from mlx_lm.models.base import quantized_scaled_dot_product_attention as mlx_qsdpa
from paged_cache import quantized_sdpa
for bits in (8, 4):
    Kq = mx.quantize(rand(1, H, 777, D, seed=5), group_size=64, bits=bits)
    Vq = mx.quantize(rand(1, H, 777, D, seed=6), group_size=64, bits=bits)
    q = rand(1, HQ, 1, D, seed=4)
    q_copy = mx.array(q)
    a = quantized_sdpa(q, Kq, Vq, SCALE, 64, bits)
    b = mlx_qsdpa(q_copy, Kq, Vq, scale=SCALE, mask=None, group_size=64, bits=bits)
    check(f"quantized_sdpa == mlx-lm quantized SDPA, bits={bits}", bool(mx.array_equal(a, b).item()) and
          bool(mx.array_equal(q, rand(1, HQ, 1, D, seed=4)).item()), "(and q is left unchanged)")

# ---------------------------------------------------------------- 2 summaries
for bits in (None, 4, (8, 3)):
    c = PagedKVCache(SparsePolicy(), 3, bits=bits)
    fill(c, 1000)
    Ks, _ = c.dense_kv(0, 1000)
    Kp = np.array(Ks.astype(mx.float32))[0, :, : (1000 // P) * P].reshape(H, 1000 // P, P, D)
    S = np.array(c.summ.astype(mx.float32))[0, :, : 1000 // P]
    ok = np.array_equal(S[..., :D], Kp.max(2)) and np.array_equal(S[..., D:], Kp.min(2))
    check(f"page summaries == max/min of stored keys, bits={bits}", ok)

# ---------------------------------------------------------------- 3 full budget == dense, bit for bit
for bits, qattn in ((None, "qmm"), (8, "qmm"), (4, "qmm"), (8, "dequant"), (4, "dequant"), ((8, 4), "qmm"),
                    ((8, 3), "qmm"), ((8, 4), "dequant")):
    for n in (37, 64, 700, 1000, 2113):
        pol = SparsePolicy(mode="dense", top_k=1000, sink_pages=1, window_pages=2, qattn=qattn)
        c = PagedKVCache(pol, 3, bits=bits)
        fill(c, n - 1, seed=n)
        q = rand(1, HQ, 1, D, seed=7); k = rand(1, H, 1, D, seed=8); v = rand(1, H, 1, D, seed=9)
        od = c.attend(q, k, v, SCALE); mx.eval(od)
        c.trim(1)
        pol.mode = "sparse"
        os_ = c.attend(q, k, v, SCALE); mx.eval(os_)
        n_sel = c.last_selected.shape[-1]
        same = bool(mx.array_equal(od, os_).item())
        check(f"full budget == dense bit-exact, bits={bits} qattn={qattn} n={n}", same and n_sel == -(-n // P),
              f"pages {n_sel}, max|diff| {maxdiff(od, np.array(os_.astype(mx.float32))):.1e}")

# ---------------------------------------------------------------- 4 small budget == reference over the selected set
for bits, agg in ((None, "max"), (8, "max"), (4, "lse"), (None, "sum"), ((8, 4), "lse"), ((8, 3), "lse")):
    n = 5000
    pol = SparsePolicy(mode="sparse", top_k=6, sink_pages=1, window_pages=3, agg=agg)
    c = PagedKVCache(pol, 3, bits=bits)
    fill(c, n - 1, seed=11)
    # plant a strongly matching page so selection is non-trivial
    q = rand(1, HQ, 1, D, seed=12); k = rand(1, H, 1, D, seed=13); v = rand(1, H, 1, D, seed=14)
    o = c.attend(q, k, v, SCALE); mx.eval(o)
    sel = np.array(c.last_selected)[0]                               # (H, n_sel)
    n_pages = -(-n // P)
    Ks, Vs = c.dense_kv(0, n)
    mask = np.zeros((H, n), bool)
    for h in range(H):
        for p in sel[h]:
            mask[h, p * P: min(n, (p + 1) * P)] = True
    r = ref_attention(q, Ks, Vs, mask=mask)
    d = maxdiff(o, r)
    # independent selection: float32 upper bounds from the stored keys
    Kn = np.array(Ks.astype(mx.float32))[0]
    qn = np.array(q.astype(mx.float32))[0, :, 0]                     # (HQ, D)
    c1 = n_pages - pol.window_pages
    ok_sel = True
    for h in range(H):
        Kp = Kn[h, : (n // P) * P].reshape(-1, P, D)
        mxk, mnk = Kp.max(1), Kp.min(1)
        ub = np.stack([np.maximum(qn[g] * mxk, qn[g] * mnk).sum(-1) for g in range(h * 8, h * 8 + 8)], -1)
        ub = ub[1:c1]                                                  # candidates only
        if agg == "max":
            cand = ub.max(-1)
        elif agg == "sum":
            cand = ub.sum(-1)
        else:
            z = ub * SCALE
            cand = (z - np.log(np.exp(z - z.max(0)).sum(0)) - z.max(0)).max(-1)
        chosen = [p - 1 for p in sel[h] if 1 <= p < c1]
        rest = [i for i in range(len(cand)) if i not in chosen]
        margin = cand[chosen].min() - cand[rest].max()
        tol = 0.05 * (np.abs(cand).max() + 1e-6)                      # bf16 matmul rounding of the bounds
        ok_sel &= (len(chosen) == pol.top_k) and margin > -tol
        ok_sel &= set(sel[h][:1]) == {0} and list(sel[h][-pol.window_pages:]) == list(range(c1, n_pages))
    check(f"sparse attention == reference over selected tokens, bits={bits} agg={agg}", d < 2e-2,
          f"max|diff| {d:.2e}, attended {mask.sum(1).tolist()} of {n}")
    check(f"selected pages = sink + top-k by upper bound + window, bits={bits} agg={agg}", ok_sel)

# ---------------------------------------------------------------- 5 gather modes
outs = []
for g in ("take", "along"):
    pol = SparsePolicy(top_k=5, gather=g)
    c = PagedKVCache(pol, 3, bits=4)
    fill(c, 3000, seed=21)
    q = rand(1, HQ, 1, D, seed=22); k = rand(1, H, 1, D, seed=23); v = rand(1, H, 1, D, seed=24)
    outs.append(c.attend(q, k, v, SCALE))
check("gather take == take_along_axis", bool(mx.array_equal(outs[0], outs[1]).item()))

# ---------------------------------------------------------------- 6 trim + re-append == fresh
pol = SparsePolicy(top_k=4)
c1_ = PagedKVCache(pol, 3, bits=8)
K, V = fill(c1_, 2000, seed=31)
Kx = rand(1, H, 300, D, seed=32); Vx = rand(1, H, 300, D, seed=33); Qx = rand(1, HQ, 300, D, seed=34)
c1_.attend(Qx, Kx, Vx, SCALE); mx.eval(c1_.state)
c1_.trim(300 + 150)                                                  # back to 1850 (mid-page)
c2_ = PagedKVCache(pol, 3, bits=8)
o2 = c2_.attend(rand(1, HQ, 1850, D, seed=35), K[:, :, :1850], V[:, :, :1850], SCALE); mx.eval(o2)
Ky = rand(1, H, 500, D, seed=36); Vy = rand(1, H, 500, D, seed=37); Qy = rand(1, HQ, 500, D, seed=38)
for cc in (c1_, c2_):
    mx.eval(cc.attend(Qy, Ky, Vy, SCALE))
q = rand(1, HQ, 1, D, seed=39); k = rand(1, H, 1, D, seed=40); v = rand(1, H, 1, D, seed=41)
oa, ob = c1_.attend(q, k, v, SCALE), c2_.attend(q, k, v, SCALE)
np_ = 2351 // P
same_summ = bool(mx.array_equal(c1_.summ[:, :, :np_], c2_.summ[:, :, :np_]).item())
check("trim + re-append == fresh cache (output and summaries)", bool(mx.array_equal(oa, ob).item()) and same_summ)

# ---------------------------------------------------------------- 7 growth == pre-allocated
PagedKVCache.step_tokens = 512
outs = []
for cap in (0, 6000):
    c = PagedKVCache(SparsePolicy(top_k=8), 3, bits=None, capacity=cap)
    fill(c, 5000, seed=51, chunks=(700, 1, 1, 333))
    q = rand(1, HQ, 1, D, seed=52); k = rand(1, H, 1, D, seed=53); v = rand(1, H, 1, D, seed=54)
    outs.append(c.attend(q, k, v, SCALE))
check("growth without capacity == pre-allocated", bool(mx.array_equal(outs[0], outs[1]).item()))
PagedKVCache.step_tokens = 16384

# ---------------------------------------------------------------- 8 session round trip
tmpd = tempfile.mkdtemp(prefix="longctx_toy_")
try:
    for bits in (None, 8, 4, (8, 4), (8, 3)):
        pol = SparsePolicy(top_k=6)
        cache = []
        for i in range(8):
            if (i + 1) % 4:
                a = ArraysCache(2)
                a.cache = [rand(1, 3, 64, seed=60 + i), mx.random.normal((1, 4, 8, 8), key=mx.random.key(70 + i))]
                cache.append(a)
            else:
                pc = PagedKVCache(pol, i, bits=bits)
                fill(pc, 1500 + 13 * i, seed=80 + i)
                cache.append(pc)
        logits = mx.random.normal((1, 1000))
        tag = "x".join(map(str, bits)) if isinstance(bits, tuple) else bits
        st = session.save_state(f"{tmpd}/s{tag}", cache, list(range(1500)), logits, {"note": "toy"})
        c2, toks, lg, meta, ls = session.load_state(f"{tmpd}/s{tag}", SparsePolicy(top_k=6), reserve=100)
        ok = toks == list(range(1500)) and bool(mx.array_equal(lg, logits).item()) and lg.shape == logits.shape \
            and meta["note"] == "toy"
        for a, b in zip(cache, c2):
            if isinstance(a, ArraysCache):
                ok &= all(bool(mx.array_equal(x, y).item()) for x, y in zip(a.cache, b.cache))
            else:
                n = a.offset
                ok &= b.offset == n and bool(mx.array_equal(a.summ[:, :, :n // P], b.summ[:, :, :n // P]).item())
                ok &= (b.k_bits, b.v_bits) == (a.k_bits, a.v_bits)
                if a.bits is not None:            # stored arrays identical (each at its own width)
                    ok &= all(bool(mx.array_equal(x[..., :n, :], y[..., :n, :]).item())
                              for x, y in zip((*a.k, *a.v), (*b.k, *b.v)))
                q = rand(1, HQ, 1, D, seed=90); k = rand(1, H, 1, D, seed=91); v = rand(1, H, 1, D, seed=92)
                ok &= bool(mx.array_equal(a.attend(q, k, v, SCALE), b.attend(q, k, v, SCALE)).item())
        check(f"session save/load round trip, bits={bits}", ok,
              f"{st['bytes'] / 1e6:.1f} MB, save {st['seconds']:.2f} s, load {ls['seconds']:.2f} s")
finally:
    shutil.rmtree(tmpd, ignore_errors=True)

print(f"\n{'ALL PASS' if not FAIL else 'FAILED: ' + ', '.join(FAIL)}")
sys.exit(1 if FAIL else 0)

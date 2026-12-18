"""Toy-shape tests of the long-window / remap / windowed-prefill / shared-selection paths (no model).

  python nibbler/longctx/test_toy2.py
"""
import os, sys
import numpy as np
import mlx.core as mx
import mlx.nn as nn

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from paged_cache import PagedKVCache, SparsePolicy
H, HQ, D, P = 2, 16, 256, 64
SCALE = D ** -0.5
FAIL = []


def check(name, ok, detail=""):
    print(f"{'PASS' if ok else 'FAIL'}  {name}  {detail}", flush=True)
    if not ok:
        FAIL.append(name)


def rand(*shape, seed=None):
    return mx.random.normal(shape, key=mx.random.key(seed) if seed is not None else None).astype(mx.bfloat16)


def maxdiff(a, b):
    return float(np.abs(np.array(a.astype(mx.float32)) - np.asarray(b, dtype=np.float32)).max())


ROPE = nn.RoPE(64, traditional=False, base=1e7)


def ref_attn(q, Ks, Vs, causal_from=None):
    """float32: q (1,HQ,L,D); Ks/Vs per KV head lists of (n_h, D) numpy; causal_from: for query row i, keys with index
    >= causal_from + i + 1 masked (the last L keys are the chunk itself, bottom-right)"""
    q = np.array(q.astype(mx.float32))
    L = q.shape[2]
    out = np.zeros_like(q)
    for hq in range(HQ):
        h = hq // (HQ // H)
        K, V = Ks[h], Vs[h]
        s = q[0, hq] @ K.T * SCALE
        if causal_from is not None:
            n = K.shape[0]
            s = np.where(np.arange(n)[None] <= (n - L + np.arange(L)[:, None]), s, -np.inf)
        s -= s.max(-1, keepdims=True); p = np.exp(s); p /= p.sum(-1, keepdims=True)
        out[0, hq] = p @ V
    return out


def build(n, policy, bits=None, seed=0, chunk=1500):
    """cache filled with keys rotated at their true positions; returns cache, raw keys, values (bf16)"""
    c = PagedKVCache(policy, 3, bits=bits)
    Kraw = rand(1, H, n, D, seed=seed); V = rand(1, H, n, D, seed=seed + 1); Q = rand(1, HQ, n, D, seed=seed + 2)
    mode = policy.mode; pw = policy.prefill_window
    policy.mode, policy.prefill_window = "dense", 0
    for a in range(0, n, chunk):
        b = min(n, a + chunk)
        mx.eval(c.attend(ROPE(Q[:, :, a:b], offset=a), ROPE(Kraw[:, :, a:b], offset=a), V[:, :, a:b], SCALE, rope=ROPE))
    policy.mode, policy.prefill_window = mode, pw
    return c, Kraw, V


# 9 two-part attention (window read in place) == float32 reference over the attended set
for bits in (None, 8, 4):
    pol = SparsePolicy(top_k=6, window_pages=40, big_window=1024)
    c, Kraw, V = build(6000, pol, bits, seed=101)
    q = ROPE(rand(1, HQ, 1, D, seed=102), offset=6000); k = ROPE(rand(1, H, 1, D, seed=103), offset=6000)
    v = rand(1, H, 1, D, seed=104)
    o = c.attend(q, k, v, SCALE, rope=ROPE); mx.eval(o)
    far = np.array(c.last_selected)[0]
    n = c.offset; w0 = (-(-n // P) - 40) * P
    Ks_all, Vs_all = c.dense_kv(0, n)
    Kn, Vn = np.array(Ks_all.astype(mx.float32))[0], np.array(Vs_all.astype(mx.float32))[0]
    Ks, Vs = [], []
    for h in range(H):
        tok_idx = np.concatenate([np.arange(p * P, (p + 1) * P) for p in far[h]] + [np.arange(w0, n)])
        Ks.append(Kn[h, tok_idx]); Vs.append(Vn[h, tok_idx])
    d = maxdiff(o, ref_attn(q, Ks, Vs))
    check(f"two-part attention (window {n - w0} tokens in place) == reference, bits={bits}", d < 2e-2, f"max|diff| {d:.2e}")

# 10 remap: re-rotated far keys == keys rotated directly at the new positions; decode output == reference
pol = SparsePolicy(top_k=5, window_pages=4, remap=True)
c, Kraw, V = build(5000, pol, None, seed=111)
far = mx.array(np.array([[[0, 7, 20, 33, 50, 61]] * H], dtype=np.uint32).reshape(1, H, 6))
KA, _ = c._gather_kv(far)
end = 4800
got = c._remap_keys(KA, far, end, ROPE)
pages = [0, 7, 20, 33, 50, 61]
raw = mx.concatenate([Kraw[:, :, p * P:(p + 1) * P] for p in pages], axis=2)
want = ROPE(raw, offset=end - 6 * P)
d = maxdiff(got, np.array(want.astype(mx.float32)))
rel = d / float(mx.abs(want).max())
check("remap: R(delta) applied to stored keys == keys rotated at the new positions", rel < 1e-2,
      f"max|diff| {d:.2e} = {rel:.1e} of max|key| (two bf16 roundings)")
q_raw = rand(1, HQ, 1, D, seed=112); k_raw = rand(1, H, 1, D, seed=113); v1 = rand(1, H, 1, D, seed=114)
n0 = c.offset
o = c.attend(ROPE(q_raw, offset=n0), ROPE(k_raw, offset=n0), v1, SCALE, rope=ROPE); mx.eval(o)
far = np.array(c.last_selected)[0]
n = c.offset; w0 = (-(-n // P) - 4) * P
Kfull = mx.concatenate([Kraw, k_raw], axis=2); Vfull = mx.concatenate([V, v1], axis=2)
Ks, Vs = [], []
for h in range(H):
    tok_far = np.concatenate([np.arange(p * P, (p + 1) * P) for p in far[h]])
    nA = len(tok_far)
    kf = ROPE(Kfull[:, h:h + 1, mx.array(tok_far)], offset=w0 - nA)            # far keys at [w0 - nA, w0)
    kw = ROPE(Kfull[:, h:h + 1, w0:n], offset=w0)                              # window keys at true positions
    Ks.append(np.array(mx.concatenate([kf, kw], axis=2).astype(mx.float32))[0, 0])
    Vs.append(np.array(Vfull[0, h, mx.array(np.concatenate([tok_far, np.arange(w0, n)]))].astype(mx.float32)))
d = maxdiff(o, ref_attn(ROPE(q_raw, offset=n0), Ks, Vs))
check("remapped sparse decode == reference with far pages placed before the window", d < 3e-2, f"max|diff| {d:.2e}")

# 11 windowed prefill with remap == reference
for bits in (None, 4):
    pol = SparsePolicy(mode="sparse", top_k=4, window_pages=4, remap=False, prefill_window=1024, prefill_top_k=3,
                       prefill_rep=128, prefill_remap=True)
    c, Kraw, V = build(4000, pol, bits, seed=121)
    L = 1100
    Qr = rand(1, HQ, L, D, seed=122); Kr = rand(1, H, L, D, seed=123); Vr = rand(1, H, L, D, seed=124)
    a = c.offset
    o = c.attend(ROPE(Qr, offset=a), ROPE(Kr, offset=a), Vr, SCALE, rope=ROPE); mx.eval(o)
    far = np.array(c.last_selected)[0]
    n = c.offset
    w0 = max(1, (a - 1024) // P) * P
    Kst, Vst = c.dense_kv(0, n)                     # stored (dequantized) keys/values, rotated at true positions
    Ks, Vs = [], []
    for h in range(H):
        tok_far = np.concatenate([np.arange(p * P, (p + 1) * P) for p in far[h]])
        nA = len(tok_far)
        # stored far keys re-rotated by (new - old) positions == rotate the stored keys by delta per page
        kf = []
        for j, p in enumerate(far[h]):
            delta = (w0 - nA + j * P) - p * P
            page = Kst[0, h, p * P:(p + 1) * P].astype(mx.float32).reshape(P, 1, 1, D)    # one row per token
            kf.append(ROPE(page, offset=delta).reshape(1, 1, P, D))                       # every token by delta
        kf = mx.concatenate(kf, axis=2)
        Ks.append(np.concatenate([np.array(kf)[0, 0], np.array(Kst[0, h, w0:n].astype(mx.float32))]))
        Vs.append(np.concatenate([np.array(Vst[0, h].astype(mx.float32))[tok_far], np.array(Vst[0, h, w0:n].astype(mx.float32))]))
    d = maxdiff(o, ref_attn(ROPE(Qr, offset=a), Ks, Vs, causal_from=True))
    check(f"windowed prefill (remap) == reference, bits={bits}", d < 3e-2,
          f"max|diff| {d:.2e}, far pages {far.shape[1]}, window {n - w0} tokens")

# 12 shared selection: the second layer reuses the first layer's pages at the same step
pol = SparsePolicy(top_k=5, window_pages=3, share=True)
c3, _, _ = build(4000, pol, None, seed=131)
c7, _, _ = build(4000, pol, None, seed=132)
c7.layer_idx = 7
q = rand(1, HQ, 1, D, seed=133); k = rand(1, H, 1, D, seed=134); v = rand(1, H, 1, D, seed=135)
mx.eval(c3.attend(q, k, v, SCALE)); s3 = np.array(c3.last_selected)
mx.eval(c7.attend(rand(1, HQ, 1, D, seed=136), k, v, SCALE)); s7 = np.array(c7.last_selected)
pol.share = False; pol._shared = None
c7.trim(1); mx.eval(c7.attend(rand(1, HQ, 1, D, seed=136), k, v, SCALE)); s7own = np.array(c7.last_selected)
check("shared selection: layer 7 attends layer 3's pages", np.array_equal(s3, s7) and not np.array_equal(s7, s7own))

print(f"\n{'ALL PASS' if not FAIL else 'FAILED: ' + ', '.join(FAIL)}")
sys.exit(1 if FAIL else 0)

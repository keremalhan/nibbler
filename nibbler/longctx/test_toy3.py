"""Toy-shape tests of the exact (bf16) sinks + recent window kept next to a quantized store (no model).

  python nibbler/longctx/test_toy3.py [module]      (module: paged_cache (default) or paged_cache_dev)
"""
import importlib, os, shutil, sys, tempfile
import numpy as np
import mlx.core as mx
import mlx.nn as nn

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
pc = importlib.import_module(sys.argv[1] if len(sys.argv) > 1 else "paged_cache")
sys.modules["paged_cache"] = pc
PagedKVCache, SparsePolicy = pc.PagedKVCache, pc.SparsePolicy
import session  # noqa: E402  (uses the module chosen above)
from mlx_lm.models.cache import ArraysCache  # noqa: E402

H, HQ, D, P = 2, 16, 256, 64
SCALE = D ** -0.5
FAIL = []
ROPE = nn.RoPE(64, traditional=False, base=1e7)


def check(name, ok, detail=""):
    print(f"{'PASS' if ok else 'FAIL'}  {name}  {detail}", flush=True)
    if not ok:
        FAIL.append(name)


def rand(*shape, seed=None):
    return mx.random.normal(shape, key=mx.random.key(seed)).astype(mx.bfloat16)


def ref(q, K, V, mask=None):
    """float32 attention of q (1,HQ,1,D) over K, V (1,H,n,D) arrays; mask (H, n) bool"""
    q = np.array(q.astype(mx.float32)); K = np.array(K.astype(mx.float32)); V = np.array(V.astype(mx.float32))
    out = np.zeros_like(q)
    for hq in range(HQ):
        h = hq // (HQ // H)
        s = q[0, hq] @ K[0, h].T * SCALE
        if mask is not None:
            s = np.where(mask[h][None], s, -np.inf)
        s -= s.max(-1, keepdims=True); p = np.exp(s); p /= p.sum(-1, keepdims=True)
        out[0, hq] = p @ V[0, h]
    return out


def md(a, b):
    return float(np.abs(np.array(a.astype(mx.float32)) - b).max())


def expected_kv(c, Kb, Vb):
    """what the cache should attend with: exact first page + exact [xbase, n) + dequantized store elsewhere"""
    n = c.offset
    Kq, Vq = (pc.mx.dequantize(*t[:3], group_size=64, bits=c.bits) for t in (tuple(x[..., :n, :] for x in c.k),
                                                                               tuple(x[..., :n, :] for x in c.v)))
    K = np.array(Kq.astype(mx.float32)); V = np.array(Vq.astype(mx.float32))
    Kb = np.array(Kb.astype(mx.float32)); Vb = np.array(Vb.astype(mx.float32))
    for a, b in ((0, min(n, P)), (c.xbase, n)):
        K[..., a:b, :] = Kb[..., a:b, :]; V[..., a:b, :] = Vb[..., a:b, :]
    return mx.array(K), mx.array(V)


def fill(c, n, seed, chunks=(300, 1100, 1, 1, 777)):
    K = rand(1, H, n, D, seed=seed); V = rand(1, H, n, D, seed=seed + 1); Q = rand(1, HQ, n, D, seed=seed + 2)
    pol = c.policy; m = pol.mode; pol.mode = "dense"
    a, i = 0, 0
    while a < n:
        b = min(n, a + chunks[i % len(chunks)]); i += 1
        mx.eval(c.attend(Q[:, :, a:b], K[:, :, a:b], V[:, :, a:b], SCALE, rope=ROPE))
        a = b
    pol.mode = m
    return K, V


for bits in (8, 4):
    # 1 buffer content after prefill chunks + many single-token appends (shifts happen)
    pol = SparsePolicy(mode="dense", top_k=5, window_pages=3)
    c = PagedKVCache(pol, 3, bits=bits, exact=256, exact_slack=128)
    K, V = fill(c, 3000, seed=bits)
    n = c.offset
    okb = bool(mx.array_equal(c.xk[..., :n - c.xbase, :], K[..., c.xbase:n, :]).item()) and \
        bool(mx.array_equal(c.sk, K[..., :P, :]).item()) and c.xbase % P == 0 and n - c.xbase >= 256
    check(f"exact buffers hold the bf16 first page and the last tokens, bits={bits}", okb,
          f"xbase {c.xbase}, n {n}, kept {n - c.xbase}")
    # 2 dense decode
    q = rand(1, HQ, 1, D, seed=50); k = rand(1, H, 1, D, seed=51); v = rand(1, H, 1, D, seed=52)
    o = c.attend(q, k, v, SCALE, rope=ROPE); mx.eval(o)
    Ke, Ve = expected_kv(c, mx.concatenate([K, k], axis=2), mx.concatenate([V, v], axis=2))
    d = md(o, ref(q, Ke, Ve))
    check(f"dense decode with exact sinks/window == reference, bits={bits}", d < 2e-2, f"max|diff| {d:.2e}")
    # 3 sparse decode (window inside and partly outside the exact buffer)
    for wp in (3, 12):
        pol.mode, pol.window_pages = "sparse", wp
        c.trim(1)
        o = c.attend(q, k, v, SCALE, rope=ROPE); mx.eval(o)
        far = np.array(c.last_selected)[0]
        n = c.offset; w0 = (-(-n // P) - wp) * P
        mask = np.zeros((H, n), bool)
        for h in range(H):
            for p_ in far[h]:
                mask[h, p_ * P:(p_ + 1) * P] = True
            mask[h, w0:n] = True
        d = md(o, ref(q, Ke, Ve, mask))
        check(f"sparse decode with exact parts == reference, bits={bits}, window {n - w0} (exact from {n - c.xbase})",
              d < 2e-2, f"max|diff| {d:.2e}")
    # 4 prefill chunk attention uses exact parts
    pol.mode = "dense"
    c.trim(1)
    L = 1024
    Qc = rand(1, HQ, L, D, seed=60); Kc = rand(1, H, L, D, seed=61); Vc = rand(1, H, L, D, seed=62)
    a = c.offset
    o = c.attend(Qc, Kc, Vc, SCALE, rope=ROPE); mx.eval(o)
    Kall = mx.concatenate([K, Kc], axis=2); Vall = mx.concatenate([V, Vc], axis=2)
    Ke, Ve = expected_kv(c, Kall, Vall)
    Kn, Vn, qn = np.array(Ke), np.array(Ve), np.array(Qc.astype(mx.float32))
    worst = 0.0
    for hq in range(HQ):
        h = hq // 8
        s_ = qn[0, hq] @ Kn[0, h].T * SCALE
        s_ = np.where(np.arange(c.offset)[None] <= (a + np.arange(L)[:, None]), s_, -np.inf)
        s_ -= s_.max(-1, keepdims=True); p_ = np.exp(s_); p_ /= p_.sum(-1, keepdims=True)
        worst = max(worst, float(np.abs(np.array(o[0, hq].astype(mx.float32)) - p_ @ Vn[0, h]).max()))
    check(f"prefill attention over exact + dequantized history == reference, bits={bits}", worst < 2e-2,
          f"max|diff| {worst:.2e}")
    # 5 trim below the exact buffer -> refilled from the store
    c.trim(c.offset - (c.xbase - 100))
    ok5 = c.xbase <= c.offset - 256 or c.xbase == 0
    Kd = mx.dequantize(*tuple(x[..., c.xbase:c.offset, :] for x in c.k), group_size=64, bits=bits)
    ok5 &= bool(mx.array_equal(c.xk[..., :c.offset - c.xbase, :], Kd).item())
    check(f"trim below the exact window refills it from the store, bits={bits}", ok5)
    # 6 to_bits with exact from a bf16 cache
    cb = PagedKVCache(SparsePolicy(mode="dense"), 3, bits=None)
    Kb, Vb = fill(cb, 2000, seed=70)
    cq = cb.to_bits(bits, exact=300)
    ok6 = bool(mx.array_equal(cq.xk[..., :2000 - cq.xbase, :], Kb[..., cq.xbase:2000, :]).item()) and \
        bool(mx.array_equal(cq.sk, Kb[..., :P, :]).item()) and 2000 - cq.xbase >= 300
    check(f"to_bits(exact) copies the first page and the window from the bf16 cache, bits={bits}", ok6)

# 7 session round trip with exact buffers
tmpd = tempfile.mkdtemp(prefix="longctx_toy3_")
try:
    pol = SparsePolicy(top_k=4, window_pages=3)
    cache = [ArraysCache(2)]
    cache[0].cache = [rand(1, 3, 64, seed=80), mx.random.normal((1, 4, 8, 8), key=mx.random.key(81))]
    for bits in (4, (8, 4), (8, 3)):
        c = PagedKVCache(pol, 3, bits=bits, exact=256, exact_slack=128)
        fill(c, 1700, seed=82)
        cache = cache[:1] + [c]
        st = session.save_state(f"{tmpd}/s", cache, list(range(10)), mx.zeros((1, 5)), {})
        c2l, _, _, _, _ = session.load_state(f"{tmpd}/s", SparsePolicy(top_k=4, window_pages=3), reserve=64)
        c2 = c2l[1]
        q = rand(1, HQ, 1, D, seed=83); k = rand(1, H, 1, D, seed=84); v = rand(1, H, 1, D, seed=85)
        for kern in (False, True):        # MLX-op path, then the fused kernel (same decode step on both caches)
            pol.kernel = c2.policy.kernel = kern
            same = bool(mx.array_equal(c.attend(q, k, v, SCALE, rope=ROPE), c2.attend(q, k, v, SCALE, rope=ROPE)).item())
            c.trim(1); c2.trim(1)
            check(f"session round trip keeps the exact buffers (identical sparse decode), bits={bits}, "
                  f"{'kernel' if kern else 'MLX ops'}", same and c2.xbase == c.xbase and c2.bits == c.bits)
        pol.kernel = False
finally:
    shutil.rmtree(tmpd, ignore_errors=True)

print(f"\n{'ALL PASS' if not FAIL else 'FAILED: ' + ', '.join(FAIL)}")
sys.exit(1 if FAIL else 0)

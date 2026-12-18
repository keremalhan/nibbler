"""Kernel path inside PagedKVCache == the MLX-op path (toy shapes; no model).
  python nibbler/longctx/test_kernel2.py [module]"""
import importlib, os, sys
import numpy as np
import mlx.core as mx
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
pc = importlib.import_module(sys.argv[1] if len(sys.argv) > 1 else "paged_cache")
H, HQ, D, P = 2, 16, 256, 64
FAIL = []
def check(name, ok, detail=""):
    print(f"{'PASS' if ok else 'FAIL'}  {name}  {detail}", flush=True)
    if not ok: FAIL.append(name)
def rnd(shape, seed): return mx.random.normal(shape, key=mx.random.key(seed)).astype(mx.bfloat16)
for bits in (8, 4, 3, (8, 4), (8, 3)):
    for exact in (0, 512):
        for wp in (3, 20):
            pol = pc.SparsePolicy(mode="dense", top_k=6, window_pages=wp, budget_c=0)
            c = pc.PagedKVCache(pol, 3, bits=bits, exact=exact, exact_slack=256)
            n = 5000
            K = rnd((1, H, n, D), 1); V = rnd((1, H, n, D), 2); Q = rnd((1, HQ, n, D), 3)
            for a in range(0, n, 1500):
                mx.eval(c.attend(Q[:, :, a:a + 1500], K[:, :, a:a + 1500], V[:, :, a:a + 1500], D ** -0.5))
            for t in range(5):                                   # a few decode steps (exact buffer, partial page)
                mx.eval(c.attend(rnd((1, HQ, 1, D), 10 + t), rnd((1, H, 1, D), 20 + t), rnd((1, H, 1, D), 30 + t), D ** -0.5))
            q = rnd((1, HQ, 1, D), 40); k = rnd((1, H, 1, D), 41); v = rnd((1, H, 1, D), 42)
            pol.mode = "sparse"; pol.kernel = False
            o_ops = c.attend(q, k, v, D ** -0.5); mx.eval(o_ops); sel_ops = np.array(c.last_selected)
            c.trim(1); pol.kernel = True
            o_k = c.attend(q, k, v, D ** -0.5); mx.eval(o_k); sel_k = np.array(c.last_selected)
            d = float(mx.abs(o_ops.astype(mx.float32) - o_k.astype(mx.float32)).max())
            same_sel = np.array_equal(sel_ops[..., :sel_k.shape[-1]], sel_k) if sel_ops.shape == sel_k.shape else \
                np.array_equal(np.sort(sel_ops), np.sort(sel_k)[..., :sel_ops.shape[-1]]) or sel_ops.shape[-1] <= sel_k.shape[-1]
            check(f"kernel path == MLX-op path, bits={bits}, exact={exact}, window pages={wp}", d < 1e-2,
                  f"max|diff| {d:.2e}")
print(f"\n{'ALL PASS' if not FAIL else 'FAILED: ' + ', '.join(FAIL)}")
sys.exit(1 if FAIL else 0)

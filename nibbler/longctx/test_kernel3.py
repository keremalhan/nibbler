"""Kernel + remapped positions == the MLX-op remap path (toy shapes; no model).
  python nibbler/longctx/test_kernel3.py [module]"""
import importlib, os, sys
import mlx.core as mx
import mlx.nn as nn
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
pc = importlib.import_module(sys.argv[1] if len(sys.argv) > 1 else "paged_cache")
H, HQ, D, P = 2, 16, 256, 64
ROPE = nn.RoPE(64, traditional=False, base=1e7)
FAIL = []
def check(name, ok, detail=""):
    print(f"{'PASS' if ok else 'FAIL'}  {name}  {detail}", flush=True)
    if not ok: FAIL.append(name)
def rnd(shape, seed): return mx.random.normal(shape, key=mx.random.key(seed)).astype(mx.bfloat16)
for bits in (8, 4, 3, (8, 4), (8, 3)):
    for exact in (0, 512):
        for wp in (3, 20):
            pol = pc.SparsePolicy(mode="dense", top_k=6, window_pages=wp, remap=True)
            c = pc.PagedKVCache(pol, 3, bits=bits, exact=exact, exact_slack=256)
            n = 6000
            Kr = rnd((1, H, n, D), 1); V = rnd((1, H, n, D), 2); Q = rnd((1, HQ, n, D), 3)
            for a in range(0, n, 1500):
                b = min(n, a + 1500)
                mx.eval(c.attend(ROPE(Q[:, :, a:b], offset=a), ROPE(Kr[:, :, a:b], offset=a), V[:, :, a:b], D ** -0.5, rope=ROPE))
            n0 = c.offset
            q = ROPE(rnd((1, HQ, 1, D), 40), offset=n0); k = ROPE(rnd((1, H, 1, D), 41), offset=n0); v = rnd((1, H, 1, D), 42)
            pol.mode = "sparse"; pol.kernel = False
            o_ops = c.attend(q, k, v, D ** -0.5, rope=ROPE); mx.eval(o_ops)
            c.trim(1); pol.kernel = True
            o_k = c.attend(q, k, v, D ** -0.5, rope=ROPE); mx.eval(o_k)
            d = float(mx.abs(o_ops.astype(mx.float32) - o_k.astype(mx.float32)).max())
            check(f"kernel+remap == MLX-op remap path, bits={bits}, exact={exact}, window pages={wp}", d < 1e-2, f"max|diff| {d:.2e}")
print(f"\n{'ALL PASS' if not FAIL else 'FAILED: ' + ', '.join(FAIL)}")
sys.exit(1 if FAIL else 0)

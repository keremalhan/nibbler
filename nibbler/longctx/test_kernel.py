"""Correctness of the fused Metal decode kernel (paged_kernel.py) against a float32 reference on toy shapes
(no model).   python nibbler/longctx/test_kernel.py"""
import os, sys
import numpy as np
import mlx.core as mx

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from paged_kernel import paged_decode

H, G, D, P = 2, 8, 256, 64
FAIL = []


def check(name, ok, detail=""):
    print(f"{'PASS' if ok else 'FAIL'}  {name}  {detail}", flush=True)
    if not ok:
        FAIL.append(name)


def rnd(shape, seed):
    return mx.random.normal(shape, key=mx.random.key(seed)).astype(mx.bfloat16)


for kbits, vbits in ((8, 8), (4, 4), (3, 3), (8, 4), (8, 3), (4, 3), (4, 8)):    # (key, value) widths
    bits = kbits if kbits == vbits else (kbits, vbits)
    for case in ("pages", "pages+sinks+window", "window only"):
        cap = 4096
        K = rnd((1, H, cap, D), 1); V = rnd((1, H, cap, D), 2)
        kq = mx.quantize(K, group_size=64, bits=kbits); vq = mx.quantize(V, group_size=64, bits=vbits)
        Kd = np.array(mx.dequantize(*kq, group_size=64, bits=kbits).astype(mx.float32))[0]
        Vd = np.array(mx.dequantize(*vq, group_size=64, bits=vbits).astype(mx.float32))[0]
        q = rnd((1, H * G, 1, D), 3)
        scale = D ** -0.5
        rng = np.random.default_rng(kbits * 10 + vbits)
        nsel = 0 if case == "window only" else 9
        pages = np.stack([np.sort(rng.choice(cap // P, nsel, replace=False)) for _ in range(H)]).astype(np.uint32) \
            if nsel else np.zeros((H, 1), np.uint32)
        n_a = nsel * P - (17 if case == "pages" else 0)          # partial last page in the pure-pages case
        sinks = window = None; ns = 0
        rowsK = [[] for _ in range(H)]; rowsV = [[] for _ in range(H)]
        for h in range(H):
            toks = np.concatenate([np.arange(p * P, (p + 1) * P) for p in pages[h]])[:n_a] if nsel else np.array([], int)
            rowsK[h].append(Kd[h, toks]); rowsV[h].append(Vd[h, toks])
        if case != "pages":
            Ks = rnd((1, H, P, D), 4); Vs = rnd((1, H, P, D), 5)
            Kw = rnd((1, H, 700, D), 6); Vw = rnd((1, H, 700, D), 7)
            ns = 64 if case != "window only" else 0
            x0, nw = 33, 600
            sinks = (Ks, Vs) if ns else None
            window = (Kw, Vw, x0, nw)
            for h in range(H):
                if ns:
                    rowsK[h].append(np.array(Ks.astype(mx.float32))[0, h, :ns]); rowsV[h].append(np.array(Vs.astype(mx.float32))[0, h, :ns])
                rowsK[h].append(np.array(Kw.astype(mx.float32))[0, h, x0:x0 + nw]); rowsV[h].append(np.array(Vw.astype(mx.float32))[0, h, x0:x0 + nw])
        vers = (1, 2) if (kbits == vbits and kbits != 3) else (2,)
        outs = [paged_decode(q, scale, kq, vq, mx.array(pages)[None], max(n_a, 0), bits, sinks=sinks, ns=ns, window=window,
                             version=ver) for ver in vers]
        mx.eval(outs)
        qn = np.array(q.astype(mx.float32))[0, :, 0]
        ref = np.zeros((H * G, D), np.float32)
        for hq in range(H * G):
            h = hq // G
            Kh = np.concatenate(rowsK[h]); Vh = np.concatenate(rowsV[h])
            s = Kh @ qn[hq] * scale
            p = np.exp(s - s.max()); p /= p.sum()
            ref[hq] = p @ Vh
        for ver, o in zip(vers, outs):
            d = float(np.abs(np.array(o.astype(mx.float32))[0, :, 0] - ref).max())
            check(f"fused kernel v{ver} == reference, bits={bits}, {case}", d < 1e-2, f"max|diff| {d:.2e}")

print(f"\n{'ALL PASS' if not FAIL else 'FAILED: ' + ', '.join(FAIL)}")
sys.exit(1 if FAIL else 0)

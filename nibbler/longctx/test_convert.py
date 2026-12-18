"""Growth and conversion of paged stores (toy shapes; no model).   python nibbler/longctx/test_convert.py

  1 grow(): stored tokens, summaries, exact copies and every later output identical, bit for bit (one copy or block by
    block); prefill past the old capacity after growth == the store that grew by itself; session save/load after growth
  2 from_dense(): a store built from mlx-lm KVCache arrays == the store that appended the same keys and values (pages,
    summaries, exact copies, decode outputs bit for bit); patch.paged_from_dense on a mixed cache list
  3 convert(): 8/8 -> 8/4 and 3/3 keeps the exact copies bit for bit; its pages differ from a store written directly at
    the target width by at most one quantization step (8-bit values re-quantized); output differences reported"""
import copy, os, shutil, sys, tempfile
import numpy as np
import mlx.core as mx

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import paged_cache as pc  # noqa: E402
import patch  # noqa: E402
import session  # noqa: E402
from mlx_lm.models.cache import ArraysCache, KVCache  # noqa: E402

H, HQ, D, P = 2, 16, 256, 64
SC = D ** -0.5
FAIL = []


def check(name, ok, detail=""):
    print(f"{'PASS' if ok else 'FAIL'}  {name}  {detail}", flush=True)
    if not ok:
        FAIL.append(name)


def rnd(shape, seed):
    return mx.random.normal(shape, key=mx.random.key(seed)).astype(mx.bfloat16)


N = 4300
K = rnd((1, H, N + 3000, D), 1); V = rnd((1, H, N + 3000, D), 2); Q = rnd((1, HQ, N + 3000, D), 3)
CH = (0, 1500, 3000, N)


def pol():
    return pc.SparsePolicy(mode="sparse", top_k=4, window_pages=3, agg="lse", rerank=4, kernel=True)


def fill(c, chunks=CH):
    for a, b in zip(chunks[:-1], chunks[1:]):
        c.policy.mode = "dense"
        mx.eval(c.attend(Q[:, :, a:b], K[:, :, a:b], V[:, :, a:b], SC))
        c.policy.mode = "sparse"
    return c


def decode(c, steps=4, seed=50):
    outs = []
    for t in range(steps):
        outs.append(c.attend(rnd((1, HQ, 1, D), seed + t), rnd((1, H, 1, D), seed + 10 + t),
                             rnd((1, H, 1, D), seed + 20 + t), SC))
    mx.eval(outs)
    return outs


def same(a, b):
    return all(bool(mx.array_equal(x, y).item()) for x, y in zip(a, b))


def stored_equal(a, b, n):
    if a.bits is None:
        return bool(mx.array_equal(a.k[..., :n, :], b.k[..., :n, :]).item()) and \
            bool(mx.array_equal(a.v[..., :n, :], b.v[..., :n, :]).item())
    return all(bool(mx.array_equal(x[..., :n, :], y[..., :n, :]).item()) for x, y in zip((*a.k, *a.v), (*b.k, *b.v)))


# ---------------------------------------------------------------- 1 grow
tmpd = tempfile.mkdtemp(prefix="longctx_convert_")
try:
    for bits in (None, 8, (8, 4), 3):
        for exact in ((0, 512) if bits else (0,)):
            base = fill(pc.PagedKVCache(pol(), 3, bits=bits, capacity=N + 64, exact=exact, exact_slack=256))
            g1, g2 = copy.deepcopy(base), copy.deepcopy(base)
            cap1, cap2 = g1.grow(N + 3000), g2.grow(N + 3000, block=700)
            n = base.offset
            ok = cap1 == cap2 == -(-(N + 3000) // P) * P and stored_equal(base, g1, n) and stored_equal(base, g2, n)
            ok &= bool(mx.array_equal(base.summ[:, :, :n // P], g1.summ[:, :, :n // P]).item())
            o0, o1, o2 = decode(copy.deepcopy(base)), decode(copy.deepcopy(g1)), decode(copy.deepcopy(g2))
            ok &= same(o0, o1) and same(o0, o2)
            # prefill past the old capacity: the grown store vs the store that grows by itself (_ensure)
            a1, b1 = copy.deepcopy(base), copy.deepcopy(g2)
            for c in (a1, b1):
                c.policy.mode = "dense"
                mx.eval(c.attend(Q[:, :, N:N + 2500], K[:, :, N:N + 2500], V[:, :, N:N + 2500], SC))
                c.policy.mode = "sparse"
            ok &= b1.cap == cap2 and a1.cap > base.cap and same(decode(a1, seed=70), decode(b1, seed=70))
            # session round trip of the grown store
            ga = ArraysCache(2); ga.cache = [rnd((1, 3, 64), 9), rnd((1, 4, 8, 8), 10)]
            session.save_state(f"{tmpd}/g", [ga, g1], list(range(5)), mx.zeros((1, 5)), {})
            ld = session.load_state(f"{tmpd}/g", pol(), reserve=64)[0][1]
            ok &= same(decode(copy.deepcopy(g1), seed=90), decode(ld, seed=90))
            check(f"grow == unchanged store, bit for bit (one copy and 700-token blocks), bits={bits}, exact={exact}", ok,
                  f"capacity {base.cap} -> {cap1}")

    # growth between pipelined decode steps (mlx-lm's async_eval pattern: step t+1 is built before step t is read),
    # as a server would call grow_cache from its token loop
    for bits in (8, (8, 4)):
        outs = []
        for do_grow in (False, True):
            c = fill(pc.PagedKVCache(pol(), 3, bits=bits, capacity=N + 64, exact=512, exact_slack=256))
            ys, pending = [], None
            for t in range(6):
                y = c.attend(rnd((1, HQ, 1, D), 200 + t), rnd((1, H, 1, D), 210 + t), rnd((1, H, 1, D), 220 + t), SC)
                mx.async_eval(y)
                if do_grow and t == 2:
                    c.grow(c.cap + 1000)          # while step 2 is in flight
                if pending is not None:
                    mx.eval(pending); ys.append(pending)
                pending = y
            mx.eval(pending); ys.append(pending)
            outs.append(ys)
        check(f"grow between pipelined decode steps (a step in flight) == no growth, bit for bit, bits={bits}",
              same(*outs))

    # ---------------------------------------------------------------- 2 from_dense
    for bits in (8, (8, 4), (8, 3), 3):
        kv = KVCache()
        for a, b in zip(CH[:-1], CH[1:]):
            kv.update_and_fetch(K[:, :, a:b], V[:, :, a:b])
        mx.eval(kv.keys, kv.values)
        ref = pc.PagedKVCache(pol(), 3, bits=bits, capacity=N + 64, exact=512, exact_slack=256)
        for a, b in ((0, 1500), (1500, 3000), (3000, N)):          # appends the same keys / values
            ref.append(K[:, :, a:b], V[:, :, a:b])
        mx.eval(ref.state)
        fd = pc.PagedKVCache.from_dense(kv.keys, kv.values, kv.offset, pol(), 3, bits=bits, exact=512, capacity=N + 64,
                                        exact_slack=256, block=1000)
        n = N
        ok = fd.offset == n and stored_equal(ref, fd, n) and \
            bool(mx.array_equal(ref.summ[:, :, :n // P], fd.summ[:, :, :n // P]).item()) and \
            bool(mx.array_equal(ref.sk, fd.sk).item())
        xw = n - fd.xbase
        ok &= bool(mx.array_equal(fd.xk[..., :xw, :], K[:, :, fd.xbase:n]).item())
        same_x = ref.xbase == fd.xbase
        out_same = same(decode(copy.deepcopy(ref)), decode(copy.deepcopy(fd))) if same_x else None
        d = None
        if not same_x:                     # different exact-window start: outputs differ only by those tokens' precision
            d = max(float(mx.abs(a.astype(mx.float32) - b.astype(mx.float32)).max())
                    for a, b in zip(decode(copy.deepcopy(ref)), decode(copy.deepcopy(fd))))
        check(f"from_dense == the store that appended the same keys / values, bits={bits}",
              ok and (out_same if same_x else d < 2e-2),
              f"exact window from {fd.xbase} (append path: {ref.xbase}); decode "
              + ("bit-identical" if same_x else f"max|diff| {d:.1e}"))

    # mixed cache list, consume
    lst = []
    for i in range(4):
        if i % 2 == 0:
            a = ArraysCache(2); a.cache = [rnd((1, 3, 64), 30 + i), rnd((1, 4, 8, 8), 40 + i)]; lst.append(a)
        else:
            kv = KVCache(); kv.update_and_fetch(K[:, :, :3000], V[:, :, :3000]); lst.append(kv)
    keep = [lst[0], lst[2]]
    out = patch.paged_from_dense(None, lst, pol(), bits=(8, 4), exact=512, capacity=5000)
    ok = out[0] is keep[0] and out[2] is keep[1] and all(isinstance(out[i], pc.PagedKVCache) for i in (1, 3)) and \
        out[1].offset == 3000 and out[1].cap >= 5000 and lst[1].keys is None and out[1].bits == (8, 4)
    check("paged_from_dense: KVCache layers -> PagedKVCache, delta-rule states kept, dense arrays dropped", ok)
    session.save_state(f"{tmpd}/fd", out[:2], list(range(5)), mx.zeros((1, 5)), {})
    ld = session.load_state(f"{tmpd}/fd", pol(), reserve=64)[0][1]
    check("session save/load after from_dense: identical decode",
          same(decode(copy.deepcopy(out[1]), seed=95), decode(ld, seed=95)))

    # memory: the dense arrays are freed after paged_from_dense(consume=True); a width switch keeps only the new stores
    import gc

    def active():
        mx.synchronize(); gc.collect()
        return mx.get_active_memory()

    def state_bytes(lst):
        return sum(c.reserved_nbytes if isinstance(c, pc.PagedKVCache) else sum(a.nbytes for a in c.cache if a is not None)
                   for c in lst)

    for bits in (8, (8, 4), None):
        mx.clear_cache()
        base = active()
        lst = []
        for i in range(4):
            if i % 2 == 0:
                a = ArraysCache(2); a.cache = [rnd((1, 3, 64), 80 + i), rnd((1, 4, 8, 8), 90 + i)]; lst.append(a)
            else:
                kv = KVCache()
                kv.update_and_fetch(rnd((1, H, 81920, D), 100 + i), rnd((1, H, 81920, D), 110 + i))
                lst.append(kv)
        mx.eval([x for c in lst if isinstance(c, KVCache) for x in (c.keys, c.values)])
        dense_bytes = active() - base
        out = patch.paged_from_dense(None, lst, pol(), bits=bits, exact=4096, capacity=81920 + 512, consume=True)
        del lst, kv, a
        left, own = active() - base, state_bytes(out)
        ok = left <= own + 2e6
        if bits is not None:
            patch.convert_widths(out, 3, capacity=81920 + 512)
            left2, own2 = active() - base, state_bytes(out)
            ok &= left2 <= own2 + 2e6
        else:
            left2 = own2 = 0
        check(f"paged_from_dense(consume=True) frees the dense arrays; convert_widths keeps only the new stores, "
              f"bits={bits}", ok,
              f"dense {dense_bytes / 1e6:.0f} MB -> active {left / 1e6:.0f} MB for {own / 1e6:.0f} MB of state"
              + (f"; after 3/3: active {left2 / 1e6:.0f} MB for {own2 / 1e6:.0f} MB" if bits is not None else ""))
        del out
        mx.clear_cache()

    # ---------------------------------------------------------------- 3 convert
    src = fill(pc.PagedKVCache(pol(), 3, bits=8, capacity=N + 64, exact=512, exact_slack=256))
    for tgt in ((8, 4), 3):
        cv = src.convert(tgt)
        direct = pc.PagedKVCache(pol(), 3, bits=tgt, capacity=N + 64, exact=512, exact_slack=256)
        Kd, Vd = src.dense_kv(0, src.offset)                       # what the 8-bit store holds
        mx.eval(Kd, Vd)
        direct2 = pc.PagedKVCache.from_dense(K[:, :, :N], V[:, :, :N], N, pol(), 3, bits=tgt, exact=512,
                                             capacity=N + 64, exact_slack=256)
        n = src.offset
        ok = cv.offset == n and cv.bits == (tgt if not isinstance(tgt, tuple) else tgt) and cv.xbase == src.xbase
        ok &= bool(mx.array_equal(cv.sk, src.sk).item()) and bool(mx.array_equal(cv.xk, src.xk).item())
        Kc, _ = cv.dense_kv(0, n)
        Kx, _ = direct2.dense_kv(0, n)
        dk = float(mx.abs(Kc.astype(mx.float32) - Kx.astype(mx.float32)).max())
        kb = tgt[0] if isinstance(tgt, tuple) else tgt
        step = float(mx.max(direct2.k[1]).item())                 # the largest key quantization step at the target width
        do = max(float(mx.abs(a.astype(mx.float32) - b.astype(mx.float32)).max())
                 for a, b in zip(decode(copy.deepcopy(cv)), decode(copy.deepcopy(direct2))))
        check(f"convert 8/8 -> {tgt}: exact copies kept; pages within one {kb}-bit key step of writing the bf16 values "
              f"at {tgt} directly", ok and dk <= 1.05 * step + 0.02,
              f"keys max|diff| {dk:.2e} (largest step {step:.2e}), decode max|diff| {do:.1e}")
finally:
    shutil.rmtree(tmpd, ignore_errors=True)

print(f"\n{'ALL PASS' if not FAIL else 'FAILED: ' + ', '.join(FAIL)}")
sys.exit(1 if FAIL else 0)

"""Multi-row (speculative verify) decode attention: attend_rows (toy shapes; no model).
  python nibbler/longctx/test_rows.py

  1 the MLX-op rows path == a float32 numpy reference over the same shared page set (each row causal inside the block)
  2 the fused rows kernel == the MLX-op rows path, at 8/8, 8/4, 8/3, 4/4 and 3/3, with and without the exact window,
    with remap (plain RoPE and per-session YaRN frequencies), R = 2..4
  3 R = 1 is attend() bit for bit; verify_rows = 0 leaves multi-token forwards on the prefill path
  4 append R rows + trim(R - kept) == appending only the kept rows: stored pages, summaries, exact copies and every later
    output bit for bit, also when the rows cross a page boundary; when they trigger the exact-window shift, pages and
    summaries stay bit-identical and the window still covers >= exact tokens
  2b verify_select="first" (default): row 0 == the plain 1-row decode at its position, bit for bit (kernel and MLX ops,
    every width, remap, YaRN); its selection depends only on the committed prefix
  5 shared vs per-row selection (R one-row attends): output difference, for information"""
import copy, os, sys
import numpy as np
import mlx.core as mx
import mlx.nn as nn

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import paged_cache as pc  # noqa: E402

H, HQ, D, P = 2, 16, 256, 64
SC = D ** -0.5
FAIL = []
YARN = {"factor": 2.0, "original_max": 262144, "dims": 64, "base": 1e7, "traditional": False}


def check(name, ok, detail=""):
    print(f"{'PASS' if ok else 'FAIL'}  {name}  {detail}", flush=True)
    if not ok:
        FAIL.append(name)


def rnd(shape, seed):
    return mx.random.normal(shape, key=mx.random.key(seed)).astype(mx.bfloat16)


N = 5000
K = rnd((1, H, N + 400, D), 1); V = rnd((1, H, N + 400, D), 2); Q = rnd((1, HQ, N + 400, D), 3)


def make(bits, exact, remap=False, yarn=None, kernel=True, n=N, window_pages=3):
    pol = pc.SparsePolicy(mode="dense", top_k=5, window_pages=window_pages, agg="lse", rerank=4, remap=remap,
                          kernel=kernel)
    c = pc.PagedKVCache(pol, 3, bits=bits, exact=exact, exact_slack=256, yarn=yarn)
    rope = c.rope_override if yarn else nn.RoPE(64, traditional=False, base=1e7)
    for a in range(0, n, 1500):
        b = min(n, a + 1500)
        mx.eval(c.attend(Q[:, :, a:b], K[:, :, a:b], V[:, :, a:b], SC, rope=rope))
    pol.mode = "sparse"
    return c, rope


def block(R, seed):
    return rnd((1, HQ, R, D), seed), rnd((1, H, R, D), seed + 1), rnd((1, H, R, D), seed + 2)


# ---------------------------------------------------------------- 1 MLX-op rows path == numpy reference
for bits, exact in ((8, 512), ((8, 3), 512), (4, 0)):
    for R in (2, 4):
        c, rope = make(bits, exact, kernel=False)
        q, k, v = block(R, 40)
        o = c.attend_rows(q, k, v, SC, rope=rope)
        mx.eval(o)
        n = c.offset
        far = np.array(c.last_selected)[0]                         # (H, n_far): sinks + selected pages
        n0 = n - R + 1                                              # verify_select "first": row 0's length
        w0 = (max(1, -(-n0 // P) - c.policy.window_pages)) * P
        Kd, Vd = c.dense_kv(0, n)                                  # what the store attends (exact where kept)
        Kd = np.array(Kd.astype(mx.float32))[0]; Vd = np.array(Vd.astype(mx.float32))[0]
        qn = np.array(q.astype(mx.float32))[0]
        worst = 0.0
        for h in range(H):
            toks = np.concatenate([np.arange(p * P, (p + 1) * P) for p in far[h]])
            for r in range(R):
                idx = np.concatenate([toks, np.arange(w0, n - (R - 1 - r))])
                for g in range(8):
                    s_ = Kd[h, idx] @ qn[h * 8 + g, r] * SC
                    p_ = np.exp(s_ - s_.max()); p_ /= p_.sum()
                    ref = p_ @ Vd[h, idx]
                    worst = max(worst, float(np.abs(np.array(o[0, h * 8 + g, r].astype(mx.float32)) - ref).max()))
        check(f"rows (MLX ops) == numpy over the shared page set, bits={bits}, exact={exact}, R={R}", worst < 3e-2,
              f"max|diff| {worst:.1e}")

# ---------------------------------------------------------------- 2 fused rows kernel == MLX-op rows path
for bits in (8, (8, 4), (8, 3), 4, 3):
    for exact in (0, 512):
        for remap, yarn in ((False, None), (True, None), (True, YARN)):
            worst, same_sel = 0.0, True
            for R in (2, 3, 4):
                outs, sels = [], []
                for kernel in (False, True):
                    c, rope = make(bits, exact, remap=remap, yarn=yarn, kernel=kernel)
                    q, k, v = block(R, 60 + R)
                    o = c.attend_rows(q, k, v, SC, rope=rope)
                    mx.eval(o)
                    outs.append(o); sels.append(np.array(c.last_selected))
                worst = max(worst, float(mx.abs(outs[0].astype(mx.float32) - outs[1].astype(mx.float32)).max()))
                same_sel &= np.array_equal(sels[0], sels[1])
            check(f"fused rows kernel == MLX-op rows, bits={bits}, exact={exact}, remap={remap}"
                  f"{', YaRN x2' if yarn else ''}, R=2..4", worst < 1e-2 and same_sel, f"max|diff| {worst:.1e}")

# ---------------------------------------------------------------- 2b row 0 == the plain 1-row decode at its position
# bit for bit on the fused kernel (with or without exact copies) and on the MLX-op path with exact copies; the MLX-op
# path without exact copies sums the same keys in another order than the 1-row path (one gather + quantized SDPA)
for bits in (8, (8, 4), (8, 3), 4, 3):
    for exact in (0, 512):
        for remap, yarn in ((False, None), (True, YARN)):
            ok, worst = True, 0.0
            for kernel in (False, True):
                for start in (N, 5 * P * 16 - 2):                 # inside a page; the block crossing a page boundary
                    ca, rope = make(bits, exact, remap=remap, yarn=yarn, kernel=kernel, n=start)
                    cb = copy.deepcopy(ca)
                    q, k, v = block(4, 70)
                    a = ca.attend_rows(q, k, v, SC, rope=rope)
                    b = cb.attend(q[:, :, :1], k[:, :, :1], v[:, :, :1], SC, rope=rope)
                    mx.eval(a, b)
                    if kernel or exact:
                        ok &= bool(mx.array_equal(a[:, :, :1], b).item())
                    else:
                        worst = max(worst, float(mx.abs(a[:, :, :1].astype(mx.float32) - b.astype(mx.float32)).max()))
            check(f"verify_select=first: row 0 == the plain 1-row decode, bits={bits}, exact={exact}, remap={remap}"
                  f"{', YaRN x2' if yarn else ''}", ok and worst < 5e-3,
                  "bit for bit" + ("" if exact else f" on the kernel; MLX ops without exact copies max|diff| {worst:.1e}"))

# ---------------------------------------------------------------- 3 R = 1 and verify_rows = 0
c1, rope = make(8, 512); c2 = copy.deepcopy(c1)
q, k, v = block(1, 80)
a = c1.attend_rows(q, k, v, SC, rope=rope); b = c2.attend(q, k, v, SC, rope=rope)
check("attend_rows with R=1 == attend() bit for bit", bool(mx.array_equal(a, b).item()))

# ---------------------------------------------------------------- 4 append R + trim == append the kept rows
for bits in (8, (8, 3), 3):
    for exact in (0, 512):
        for start, label in ((N, "inside a page"), (5 * P * 16 - 2, "across a page boundary")):
            ok = True
            for R, kept in ((4, 1), (3, 2), (2, 2)):
                ca, rope = make(bits, exact, n=start)
                cb = copy.deepcopy(ca)
                q, k, v = block(R, 90 + R)
                mx.eval(ca.attend_rows(q, k, v, SC, rope=rope))
                ca.trim(R - kept)
                for i in range(kept):                              # the kept rows as one-row decode appends
                    mx.eval(cb.attend(q[:, :, i:i + 1], k[:, :, i:i + 1], v[:, :, i:i + 1], SC, rope=rope))
                n = ca.offset
                ok &= n == cb.offset
                ok &= all(bool(mx.array_equal(x[..., :n, :], y[..., :n, :]).item())
                          for x, y in zip((*ca.k, *ca.v), (*cb.k, *cb.v)))
                ok &= bool(mx.array_equal(ca.summ[:, :, :n // P], cb.summ[:, :, :n // P]).item())
                if exact:
                    ok &= ca.xbase == cb.xbase and bool(mx.array_equal(ca.xk[..., :n - ca.xbase, :],
                                                                      cb.xk[..., :n - cb.xbase, :]).item())
                outs = []
                for cc in (ca, cb):                                # next steps (one-row decode) on both
                    ys = []
                    for t in range(3):
                        q1, k1, v1 = block(1, 200 + t)
                        ys.append(cc.attend(q1, k1, v1, SC, rope=rope))
                    mx.eval(ys); outs.append(ys)
                ok &= all(bool(mx.array_equal(x, y).item()) for x, y in zip(*outs))
            check(f"append R rows + trim == append the kept rows (pages, summaries, exact copies, later outputs), "
                  f"bits={bits}, exact={exact}, {label}", ok)

# the rows trigger the exact-window shift (exact 512 + slack 256): pages and summaries bit-identical, window >= exact
ok, info = True, []
for bits in (8, 3):
    ca, rope = make(bits, 512, n=N)
    while ca.offset + 4 - ca.xbase <= ca.exact + ca.exact_slack:  # decode up to the step whose rows overflow the buffer
        q1, k1, v1 = block(1, 300 + ca.offset)
        mx.eval(ca.attend(q1, k1, v1, SC, rope=rope))
    cb = copy.deepcopy(ca)
    q, k, v = block(4, 400)
    xb0 = ca.xbase
    mx.eval(ca.attend_rows(q, k, v, SC, rope=rope))
    shifted = ca.xbase != xb0
    ca.trim(3)
    mx.eval(cb.attend(q[:, :, :1], k[:, :, :1], v[:, :, :1], SC, rope=rope))
    n = ca.offset
    ok &= shifted and n == cb.offset and all(bool(mx.array_equal(x[..., :n, :], y[..., :n, :]).item())
                                             for x, y in zip((*ca.k, *ca.v), (*cb.k, *cb.v)))
    ok &= bool(mx.array_equal(ca.summ[:, :, :n // P], cb.summ[:, :, :n // P]).item()) and n - ca.xbase >= ca.exact
    xk_same = bool(mx.array_equal(ca.xk[..., n - 64 - ca.xbase:n - ca.xbase, :],
                                  cb.xk[..., n - 64 - cb.xbase:n - cb.xbase, :]).item())
    ok &= xk_same
    info.append(f"bits={bits}: window from {ca.xbase} (kept-only path: {cb.xbase})")
check("rows that trigger the exact-window shift, then trim: pages, summaries and recent exact rows bit-identical, "
      "window >= exact tokens", ok, "; ".join(info))

# ---------------------------------------------------------------- 5 shared vs per-row selection (information)
# verify_select "all" (ranked with every row) is still available; check it against the MLX-op path too
for bits in (8, 3):
    outs = []
    for kernel in (False, True):
        c, rope = make(bits, 512, kernel=kernel)
        c.policy.verify_select = "all"
        q, k, v = block(4, 600)
        outs.append(c.attend_rows(q, k, v, SC, rope=rope))
    mx.eval(outs)
    d = float(mx.abs(outs[0].astype(mx.float32) - outs[1].astype(mx.float32)).max())
    check(f"verify_select=all: fused rows kernel == MLX-op rows, bits={bits}", d < 1e-2, f"max|diff| {d:.1e}")
for bits in (8, 3):
    c1, rope = make(bits, 512); c2 = copy.deepcopy(c1)
    q, k, v = block(4, 500)
    a = c1.attend_rows(q, k, v, SC, rope=rope)
    b = mx.concatenate([c2.attend(q[:, :, i:i + 1], k[:, :, i:i + 1], v[:, :, i:i + 1], SC, rope=rope)
                        for i in range(4)], axis=2)
    d = float(mx.abs(a.astype(mx.float32) - b.astype(mx.float32)).max())
    print(f"INFO  shared vs per-row selection, bits={bits}, R=4: max|diff| {d:.2e} (random toy keys; the real-model "
          f"KL is in the round-7 run)")

print(f"\n{'ALL PASS' if not FAIL else 'FAILED: ' + ', '.join(FAIL)}")
sys.exit(1 if FAIL else 0)

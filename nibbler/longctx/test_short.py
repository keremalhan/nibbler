"""policy.short_rows: a chunk of 2..short_rows rows attends like that many 1-row decode steps (toy shapes; no model).
  python nibbler/longctx/test_short.py

  1 short_rows = 0 (default): a 3-row chunk takes the prefill path exactly as before (bit for bit)
  2 short_rows = 8: each row of an L-row chunk (L = 2, 3, 5, 8) == L sequential 1-row attend() calls, bit for bit, when
    neither run shifts the exact window: fused kernels and MLX ops; 8/8, 8/4, 8/3, 4/4, 3/3 and bf16; exact copies on
    and off; remap with plain RoPE and with per-session YaRN; the dense_below regime; sinks and no sinks
  3 the stores after the chunk == the stores after the L one-row appends (pages, summaries, exact copies), bit for bit
  4 a chunk that shifts the exact window: the window still holds >= exact tokens; outputs vs the sequential run (where
    the shift lands one page apart), for information
  5 L = 1 and L > short_rows keep their paths (decode; prefill)"""
import copy, os, sys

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


def make(bits, exact, remap=False, yarn=None, kernel=True, n=N, short=8, dense_below=0, sink=1):
    pol = pc.SparsePolicy(mode="dense", top_k=5, sink_pages=sink, window_pages=3, agg="lse", rerank=4, remap=remap,
                          kernel=kernel, dense_below=dense_below)
    c = pc.PagedKVCache(pol, 3, bits=bits, exact=exact, exact_slack=256, yarn=yarn)
    rope = c.rope_override if yarn else nn.RoPE(64, traditional=False, base=1e7)
    for a in range(0, n, 1500):
        b = min(n, a + 1500)
        mx.eval(c.attend(Q[:, :, a:b], K[:, :, a:b], V[:, :, a:b], SC, rope=rope))
    pol.mode = "sparse"
    pol.short_rows = short
    return c, rope


def same_state(a, b):
    return all(mx.array_equal(x, y).item() for x, y in zip(a.state, b.state)) and a.offset == b.offset and \
        a.xbase == b.xbase


def run(ca, rope, L, seed):
    """the chunk on ca (one attend call) and the same rows one at a time on a copy -> (chunk out, row outs, copy,
    shifted)"""
    cb = copy.deepcopy(ca)
    xb = ca.xbase
    q, k, v = rnd((1, HQ, L, D), seed), rnd((1, H, L, D), seed + 1), rnd((1, H, L, D), seed + 2)
    a = ca.attend(q, k, v, SC, rope=rope)
    b = mx.concatenate([cb.attend(q[:, :, i:i + 1], k[:, :, i:i + 1], v[:, :, i:i + 1], SC, rope=rope)
                        for i in range(L)], axis=2)
    mx.eval(a, b, ca.state, cb.state)
    return a, b, cb, (ca.xbase != xb or cb.xbase != xb)


# 1 default off: unchanged prefill path
ca, rope = make(8, 512, short=0); cb = copy.deepcopy(ca)
q, k, v = rnd((1, HQ, 3, D), 50), rnd((1, H, 3, D), 51), rnd((1, H, 3, D), 52)
a = ca.attend(q, k, v, SC, rope=rope)
cb.offset += 0
ref = None
cb.append(k, v); ref = cb._prefill_attention(q, SC)
check("short_rows=0: a 3-row chunk = the prefill path, bit for bit", mx.array_equal(a, ref).item())

# 2 + 3: rows == sequential one-row decodes, stores identical (no shift)
for bits in (8, (8, 4), (8, 3), 4, 3, None):
    for exact in ((0, 512) if bits is not None else (0,)):
        for remap, yarn in ((False, None), (True, None), (True, YARN)):
            for kernel in ((True, False) if bits is not None else (False,)):
                worst_ok, shifted_any, n_cases = True, False, 0
                for L, start in ((2, 5000), (3, 5003), (5, 5010), (8, 5020)):
                    ca, rope = make(bits, exact, remap=remap, yarn=yarn, kernel=kernel, n=start)
                    a, b, cb, shifted = run(ca, rope, L, 100 + L)
                    if shifted:
                        shifted_any = True
                        continue
                    n_cases += 1
                    worst_ok &= mx.array_equal(a, b).item() and same_state(ca, cb)
                check(f"rows == 1-row decodes + same stores: bits={bits} exact={exact} remap={remap}"
                      f"{' YaRN' if yarn else ''} kernel={kernel}", worst_ok and n_cases >= 3,
                      f"({n_cases} chunk lengths{', 1 skipped: shift' if shifted_any else ''})")

for sink in (0, 1):
    ok = True
    for L, start in ((3, 5003), (8, 5020)):
        ca, rope = make(8, 512, n=start, sink=sink)
        a, b, cb, shifted = run(ca, rope, L, 200 + L)
        ok &= shifted or (mx.array_equal(a, b).item() and same_state(ca, cb))
    check(f"sink_pages={sink}: rows == 1-row decodes", ok)

ok = True
for L, start in ((3, 5003), (8, 5020)):
    ca, rope = make(8, 512, n=start, dense_below=10 ** 9)
    a, b, cb, shifted = run(ca, rope, L, 300 + L)
    ok &= shifted or (mx.array_equal(a, b).item() and same_state(ca, cb))
check("dense_below regime: rows == 1-row dense decodes", ok)

# 4 a chunk that shifts the exact window
for bits in (8, 3):
    ca, rope = make(bits, 512, n=5000)
    room = 512 + 256 - (ca.offset - ca.xbase)        # rows that still fit before the window shifts
    a0 = ca.offset
    adv = room - 3                                    # leave 3: an 8-row chunk then shifts
    mx.eval(ca.attend(Q[:, :, a0:a0 + adv], K[:, :, a0:a0 + adv], V[:, :, a0:a0 + adv], SC, rope=rope))
    found = ca.offset + 8 - ca.xbase > 512 + 256
    a, b, cb, shifted = run(ca, rope, 8, 400)
    held = ca.offset - ca.xbase >= 512
    d = mx.abs(a.astype(mx.float32) - b.astype(mx.float32)).max().item()
    check(f"bits={bits}: a shifting 8-row chunk keeps >= exact tokens in the window", found and shifted and held,
          f"(xbase chunk {ca.xbase} vs row by row {cb.xbase}; outputs max|diff| {d:.1e}, for information)")

# 5 L = 1 and L > short_rows: unchanged
ca, rope = make(8, 512, n=5003); cb = copy.deepcopy(ca)
q, k, v = rnd((1, HQ, 1, D), 60), rnd((1, H, 1, D), 61), rnd((1, H, 1, D), 62)
a = ca.attend(q, k, v, SC, rope=rope)
cb.append(k, v); b = cb._sparse_decode(q, SC, rope)
check("L = 1: the decode path, bit for bit", mx.array_equal(a, b).item())
ca, rope = make(8, 512, n=5003); cb = copy.deepcopy(ca)
q, k, v = rnd((1, HQ, 9, D), 63), rnd((1, H, 9, D), 64), rnd((1, H, 9, D), 65)
a = ca.attend(q, k, v, SC, rope=rope)
cb.append(k, v); b = cb._prefill_attention(q, SC)
check("L = 9 > short_rows: the prefill path, bit for bit", mx.array_equal(a, b).item())

print("ALL PASS" if not FAIL else f"FAILED: {FAIL}")
sys.exit(1 if FAIL else 0)

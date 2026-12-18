"""Page selection paths inside PagedKVCache (toy shapes; no model).
    python nibbler/longctx/test_select2.py

  1 compile_select: the mx.compile'd MLX-op selection == the MLX ops, bit for bit (pages), every width and bf16,
    agg lse / max / sum, rerank on and off, budgets below and above the candidate count, a verify block's row 0
  2 fused_select in select_pages == paged_select.fused_select called directly (same pages); vs the MLX ops: the share
    of pages that differ (float32 vs bf16 scores; for information)
  3 fused_select, attend_rows (verify_select "first"): row 0 == the plain 1-row decode at its position, bit for bit
    (fused kernels and MLX ops attention; 8/8, 8/4, 8/3, 4/4, 3/3; exact on/off; remap with RoPE and YaRN)
  4 fused_select: decode output == the ops-selection decode output whenever both pick the same pages (bit for bit)
  5 fallbacks: bf16 store with rerank, agg "max", qtop, 128-dim heads -> the MLX ops (no error)"""
import copy, os, sys

import mlx.core as mx
import mlx.nn as nn
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import paged_cache as pc  # noqa: E402
from paged_select import fused_select  # noqa: E402

H, HQ, D, P = 2, 16, 256, 64
SC = D ** -0.5
FAIL = []
YARN = {"factor": 2.0, "original_max": 262144, "dims": 64, "base": 1e7, "traditional": False}


def check(name, ok, detail=""):
    print(f"{'PASS' if ok else 'FAIL'}  {name}  {detail}", flush=True)
    if not ok:
        FAIL.append(name)


def rnd(shape, seed, s=1.0):
    return (mx.random.normal(shape, key=mx.random.key(seed)) * s).astype(mx.bfloat16)


N = 20000
K = rnd((1, H, N + 400, D), 1); V = rnd((1, H, N + 400, D), 2); Q = rnd((1, HQ, N + 400, D), 3, 1.5)


def make(bits, exact, remap=False, yarn=None, kernel=True, n=N, d=D, **kw):
    pol = pc.SparsePolicy(mode="dense", top_k=8, budget_c=12.7, window_pages=3, agg="lse", rerank=4, remap=remap,
                          kernel=kernel, **kw)
    c = pc.PagedKVCache(pol, 3, bits=bits, exact=exact, exact_slack=256, yarn=yarn)
    rope = c.rope_override if yarn else nn.RoPE(64, traditional=False, base=1e7)
    kk, vv, qq = (K, V, Q) if d == D else (K[..., :d], V[..., :d], Q[..., :d])
    for a in range(0, n, 4000):
        b = min(n, a + 4000)
        mx.eval(c.attend(qq[:, :, a:b], kk[:, :, a:b], vv[:, :, a:b], SC, rope=rope))
    pol.mode = "sparse"
    return c, rope


# 1 compiled == ops
ok_all, n_cases = True, 0
for bits in (8, (8, 4), (8, 3), 4, 3, None):
    c, _ = make(bits, 512 if bits else 0)
    for agg in ("lse", "max", "sum"):
        for rerank in (4, 0):
            for top_k in (8, 1000):              # 1000 > candidates: every candidate
                for rows in (1, 4):
                    c.policy.agg, c.policy.rerank, c.policy.top_k, c.policy.budget_c = agg, rerank, top_k, 0.0
                    q = rnd((1, HQ, rows, D), 10 + rows + top_k)
                    c.policy.compile_select = False
                    a, c1a = c.select_pages(q, SC, first=rows > 1)
                    c.policy.compile_select = True
                    b, c1b = c.select_pages(q, SC, first=rows > 1)
                    mx.eval(a, b)
                    ok_all &= c1a == c1b and mx.array_equal(a, b).item()
                    n_cases += 1
c.policy.compile_select = False
check("compile_select == MLX ops, pages bit for bit", ok_all, f"({n_cases} cases)")

# 2 fused in select_pages == direct kernel call; vs ops
diff, tot = 0, 0
ok_direct = True
for bits in (8, (8, 4), (8, 3), 4, 3):
    c, _ = make(bits, 512)
    pol = c.policy
    for seed in range(6):
        q = rnd((1, HQ, 1, D), 100 + seed, 1.5)
        pol.fused_select = True
        a, c1 = c.select_pages(q, SC)
        n = c.offset
        s = 1
        kk = min(pol.k_pages(n, P), c1 - s)
        direct = fused_select(q, c.summ, c.k, c.k_bits, s, c1, kk, pol.rerank * kk, SC, rerank=True)
        ok_direct &= mx.array_equal(a[..., s:], direct).item()
        pol.fused_select = False
        b, _ = c.select_pages(q, SC)
        mx.eval(a, b)
        A, B = np.array(a)[0], np.array(b)[0]
        for h in range(H):
            diff += len(set(A[h].tolist()) - set(B[h].tolist())); tot += A.shape[-1]
check("fused_select in select_pages == the kernels called directly", ok_direct)
print(f"      fused vs MLX-op selection: {diff} of {tot} selected pages differ ({100 * diff / tot:.2f}%, float32 vs bf16 "
      f"scores; for information)")

# 3 row 0 == plain decode, fused selection (attention bit for bit on the kernels, and on the MLX ops with exact copies,
#   the selection bit for bit everywhere)
for bits in (8, (8, 4), (8, 3), 4, 3):
    out_ok, sel_ok = True, True
    for exact in (0, 512):
        for remap, yarn in ((False, None), (True, None), (True, YARN)):
            for kernel in (True, False):
                ca, rope = make(bits, exact, remap=remap, yarn=yarn, kernel=kernel, n=N)
                ca.policy.fused_select = True
                for R in (2, 4):
                    cx, cy = copy.deepcopy(ca), copy.deepcopy(ca)
                    q, k, v = rnd((1, HQ, R, D), 200 + R, 1.5), rnd((1, H, R, D), 201 + R), rnd((1, H, R, D), 202 + R)
                    n0 = ca.offset
                    a = cx.attend_rows(q, k, v, SC, rope=rope)
                    b = cy.attend(q[:, :, :1], k[:, :, :1], v[:, :, :1], SC, rope=rope)
                    fa, _ = cx.select_pages(q, SC, n0 + 1, first=True)
                    fb, _ = cy.select_pages(q[:, :, :1], SC)
                    mx.eval(a, b, fa, fb)
                    sel_ok &= mx.array_equal(fa, fb).item()
                    if kernel or exact:
                        out_ok &= mx.array_equal(a[:, :, :1], b).item()
    check(f"fused_select: verify row 0 == plain 1-row decode, bits={bits}: pages (all paths), output (kernels; ops "
          f"with exact copies)", out_ok and sel_ok)

# 4 the attention does not depend on which path chose the pages: ops selection forced to the fused pages
same_out = True
for bits in (8, (8, 3), 3):
    for exact in (0, 512):
        c, rope = make(bits, exact)
        for seed in range(4):
            q, k, v = rnd((1, HQ, 1, D), 300 + seed, 1.5), rnd((1, H, 1, D), 301 + seed), rnd((1, H, 1, D), 302 + seed)
            cx, cy = copy.deepcopy(c), copy.deepcopy(c)
            cx.policy = copy.copy(c.policy); cx.policy.fused_select = True; cx.policy.share = True
            cy.policy = copy.copy(c.policy); cy.policy.share = True
            a = cx.attend(q, k, v, SC, rope=rope)
            mx.eval(a)
            cy.policy._shared = cx.policy._shared            # the fused pages, handed to the ops path
            b = cy.attend(q, k, v, SC, rope=rope)
            mx.eval(b)
            same_out &= mx.array_equal(a, b).item()
check("same pages -> the same decode output whichever path selected them, bit for bit", same_out)
same_rows = True
for bits in (8, (8, 4), 3):
    for exact in (0, 512):
        c, rope = make(bits, exact)
        for R in (2, 4):
            q, k, v = rnd((1, HQ, R, D), 500 + R, 1.5), rnd((1, H, R, D), 501 + R), rnd((1, H, R, D), 502 + R)
            cx, cy = copy.deepcopy(c), copy.deepcopy(c)
            cx.policy = copy.copy(c.policy); cx.policy.fused_select = True; cx.policy.share = True
            cy.policy = copy.copy(c.policy); cy.policy.share = True
            a = cx.attend_rows(q, k, v, SC, rope=rope)      # fused: the kernels' page list
            mx.eval(a)
            cy.policy._shared = cx.policy._shared            # same pages, list rebuilt from them (MLX ops)
            b = cy.attend_rows(q, k, v, SC, rope=rope)
            mx.eval(b)
            same_rows &= mx.array_equal(a, b).item()
check("verify rows: the fused kernels' page list == the list rebuilt from the same pages (outputs bit for bit)",
      same_rows)

# 5 fallbacks
ok = True
try:
    c, rope = make(None, 0, fused_select=True)                  # bf16 store: rerank needs the quantized store
    mx.eval(c.attend(*[rnd((1, x, 1, D), 400 + i) for i, x in enumerate((HQ, H, H))], SC, rope=rope))
    c, rope = make(8, 512, fused_select=True)
    c.policy.agg = "max"
    mx.eval(c.attend(*[rnd((1, x, 1, D), 410 + i) for i, x in enumerate((HQ, H, H))], SC, rope=rope))
    c.policy.agg, c.policy.qtop = "lse", 64
    mx.eval(c.attend(*[rnd((1, x, 1, D), 420 + i) for i, x in enumerate((HQ, H, H))], SC, rope=rope))
    c, rope = make(8, 512, d=128, fused_select=True)
    mx.eval(c.attend(*[rnd((1, x, 1, 128), 430 + i) for i, x in enumerate((HQ, H, H))], SC, rope=rope))
except Exception as e:  # noqa: BLE001
    ok = False
    print("     ", repr(e))
check("fallbacks to the MLX ops (bf16 store + rerank, agg max, qtop, 128-dim heads)", ok)

print("ALL PASS" if not FAIL else f"FAILED: {FAIL}")
sys.exit(1 if FAIL else 0)

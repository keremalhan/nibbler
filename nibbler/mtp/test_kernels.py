"""Kernel-level exactness checks (toy shapes):
 1. qmv_rows: every row of a 2-8 row product == MLX's 1-row quantized matmul, for the model's projection shapes at
    4, 5 and 8 bits (the DWQ checkpoint: 8-bit attention / GDN projections and output layer, 4-bit experts)
    (and MLX's own multi-row kernel is NOT, which is why qmv_rows exists);
 2. FusedRows: stacked projections (incl. the 1-output shared-expert gate) == separate 1-row calls;
 3. gdn_step: deferred-commit delta-rule step == stock kernel run token by token (states and outputs);
 4. fast SDPA: a padded, masked verify block == 1-row decode calls unless the key count straddles a plan switch
    (spec_engine.SDPA_SWITCH), where the engine falls back to row-exact attention.
  python nibbler/mtp/test_kernels.py
"""
import os, random, sys
import mlx.core as mx
import mlx.nn as nn

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from gdn_replay import gdn_step  # noqa: E402
from qmv_rows import FusedRows, qmv_rows  # noqa: E402
from spec_engine import SDPA_SWITCH, straddles  # noqa: E402
from mlx_lm.models.gated_delta import compute_g, gated_delta_kernel, normalize_qk  # noqa: E402

mx.random.seed(0)
random.seed(0)
ok = True


def qlin(K, N, bits):
    l = nn.Linear(K, N, bias=False)
    l.weight = (mx.random.normal((N, K)) * 0.02).astype(mx.bfloat16)
    return nn.QuantizedLinear.from_linear(l, group_size=64, bits=bits)


# 1. qmv_rows
for K, N, bits in [(2048, 8192, 5), (2048, 4096, 5), (2048, 32, 8), (4096, 2048, 5), (2048, 512, 5), (2048, 256, 8),
                   (2048, 512, 4), (512, 2048, 4), (2048, 248320, 4),
                   (2048, 8192, 8), (2048, 4096, 8), (4096, 2048, 8), (2048, 512, 8), (2048, 248320, 8)]:
    lin = qlin(K, N, bits)
    x = (mx.random.normal((1, 8, K)) * 2).astype(mx.bfloat16)
    ref = mx.concatenate([lin(x[:, i:i + 1]) for i in range(8)], axis=1)
    rows = [mx.array_equal(qmv_rows(x[:, :L], lin.weight, lin.scales, lin.biases, 64, bits), ref[:, :L]).item()
            for L in (2, 3, 4, 8)]
    stock = [mx.array_equal(lin(x[:, :L]), ref[:, :L]).item() for L in (2, 3, 4, 8)]
    ok &= all(rows)
    print(f"qmv_rows K={K} N={N} {bits}-bit: rows==1-row {rows}  (MLX multi-row==1-row {stock})")

# 2. FusedRows (router + 1-output gate; qkv + z)
a, b, c = qlin(2048, 256, 8), qlin(2048, 1, 8), qlin(2048, 4096, 5)
x = (mx.random.normal((1, 3, 2048)) * 2).astype(mx.bfloat16)
refs = [mx.concatenate([l(x[:, i:i + 1]) for i in range(3)], axis=1) for l in (a, b)]
F = FusedRows([a, b])
outs = F(x)
same = all(mx.array_equal(o, r).item() for o, r in zip(outs, refs)) and mx.array_equal(a(x[:, :1]), refs[0][:, :1]).item()
ok &= same
print("FusedRows router + 1-output gate == separate 1-row calls (and the re-pointed layers still give the same):", same)
for name, shapes in (("GDN qkv + z, 8-bit", [8192, 4096]), ("attention q + k + v, 8-bit", [8192, 512, 512]),
                     ("GDN b + a, 8-bit", [32, 32])):
    ls = [qlin(2048, n, 8) for n in shapes]
    refs = [mx.concatenate([l(x[:, i:i + 1]) for i in range(3)], axis=1) for l in ls]
    outs = FusedRows(ls)(x)
    same = all(mx.array_equal(o, r).item() for o, r in zip(outs, refs))
    ok &= same
    print(f"FusedRows {name} == separate 1-row calls:", same)

# 3. gdn_step
B, Hk, Hv, D = 1, 16, 32, 128


def toks(n):
    q, k = [mx.random.normal((B, n, Hk, D)).astype(mx.bfloat16) for _ in range(2)]
    q, k = normalize_qk(q, k, inv_scale=D ** -0.5, eps=1e-6)
    v = mx.random.normal((B, n, Hv, D)).astype(mx.bfloat16)
    a_, b_ = [mx.random.normal((B, n, Hv)).astype(mx.bfloat16) for _ in range(2)]
    g = compute_g(mx.random.normal((Hv,)), a_, mx.random.normal((Hv,)).astype(mx.bfloat16))
    return q, k, v, g, mx.sigmoid(b_)


S0 = mx.random.normal((B, Hv, D, D)) * 0.1
for keep in (1, 2, 3):
    A_, B_ = toks(3), toks(3)
    s = S0
    for i in range(keep):
        _, s = gated_delta_kernel(*(t[:, i:i + 1] for t in A_), s)
    S_ref, ys = s, []
    for i in range(3):
        y, s = gated_delta_kernel(*(t[:, i:i + 1] for t in B_), s)
        ys.append(y)
    _, SA = gdn_step(*A_, prev=toks(3), nrep=mx.array([0], mx.int32), state=S0)
    yB, SB = gdn_step(*B_, prev=A_, nrep=mx.array([keep], mx.int32), state=SA)
    same = mx.array_equal(yB, mx.concatenate(ys, 1)).item() and mx.array_equal(SB, S_ref).item()
    ok &= same
    print(f"gdn_step keep {keep} of 3 previous tokens: outputs and committed state bit-identical: {same}")

# 4. SDPA verify block vs 1-row decode
Hq, Hkv, Dh = 16, 2, 256
K = mx.random.normal((1, Hkv, 9000, Dh)).astype(mx.bfloat16)
V = mx.random.normal((1, Hkv, 9000, Dh)).astype(mx.bfloat16)
safe_bad = unsafe_bad = unsafe_n = 0
for trial in range(300):
    L = random.choice([2, 3, 4])
    pos = random.choice([random.randint(1, 1010), random.randint(1010, 1030), random.randint(1031, 8100),
                         random.randint(8180, 8200)])
    S = pos + L + random.choice([0, 1, 3, 9, 40])
    q = mx.random.normal((1, Hq, L, Dh)).astype(mx.bfloat16)
    m = mx.arange(S)[None, :] <= (pos + mx.arange(L))[:, None]
    o = mx.fast.scaled_dot_product_attention(q, K[:, :, :S], V[:, :, :S], scale=Dh ** -0.5, mask=m)
    bad = sum(not mx.array_equal(o[:, :, i:i + 1], mx.fast.scaled_dot_product_attention(
        q[:, :, i:i + 1], K[:, :, :pos + 1 + i], V[:, :, :pos + 1 + i], scale=Dh ** -0.5)).item() for i in range(L))
    if straddles(pos + 1, S):
        unsafe_n += 1
        unsafe_bad += bad > 0
    else:
        safe_bad += bad > 0
ok &= safe_bad == 0
print(f"SDPA padded verify block: mismatching blocks where the engine uses it: {safe_bad} (must be 0); "
      f"in straddling blocks (engine goes row-exact): {unsafe_bad} of {unsafe_n}; switch points {SDPA_SWITCH}")
print("KERNEL TESTS PASSED" if ok else "KERNEL TESTS FAILED")

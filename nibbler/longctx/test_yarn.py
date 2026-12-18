"""Per-session YaRN (toy shapes; no model weights).   python nibbler/longctx/test_yarn.py

  1 below the threshold the patched attention is bit-identical to the attention without YaRN (its __call__ kept here verbatim), for
    bf16 / 8 / 8+4 / 3-bit stores, dense, sparse + kernel, remap and windowed prefill; plans <= 262,144 carry no YaRN
  2 YarnRoPE == the official YaRN formula (transformers' _compute_yarn_parameters: rotary dims 64 of 256, base 1e7,
    original 262,144, beta_fast 32, beta_slow 1, temperature 0.1 ln(factor) + 1 on the rotary dims)
  3 a YaRN session: the patched attention rotates queries and keys with the session's YaRN, nothing else changes
  4 re-rotation under YaRN (remap) composes: R(d) R(p) k == R(p + d) k with the scaled frequencies, no second
    temperature; the fused kernel's remap with YaRN frequencies == the MLX-op remap path
  5 session save / load, deepcopy and to_bits keep the YaRN spec (identical decode)"""
import copy, math, os, shutil, sys, tempfile
import numpy as np
import mlx.core as mx
import mlx.nn as nn

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import paged_cache as pc  # noqa: E402
import patch  # noqa: E402
import session  # noqa: E402
from mlx_lm.models.cache import ArraysCache  # noqa: E402
from mlx_lm.models.rope_utils import YarnRoPE  # noqa: E402

H, HQ, D, HID, P = 2, 16, 256, 256, 64
FAIL = []


def check(name, ok, detail=""):
    print(f"{'PASS' if ok else 'FAIL'}  {name}  {detail}", flush=True)
    if not ok:
        FAIL.append(name)


def rnd(shape, seed, dtype=mx.bfloat16):
    return mx.random.normal(shape, key=mx.random.key(seed)).astype(dtype)


class FakeGatedAttention(nn.Module):
    """the attributes of nibbler.model.GatedAttention that the patch reads (random weights, hidden size 256)"""

    def __init__(self, seed=0):
        super().__init__()
        mx.random.seed(seed)
        self.n_heads, self.n_kv, self.head_dim = HQ, H, D
        self.scale = D ** -0.5
        self.q_proj = nn.Linear(HID, HQ * D * 2, bias=False)
        self.k_proj = nn.Linear(HID, H * D, bias=False)
        self.v_proj = nn.Linear(HID, H * D, bias=False)
        self.o_proj = nn.Linear(HQ * D, HID, bias=False)
        self.q_norm = nn.RMSNorm(D, eps=1e-6)
        self.k_norm = nn.RMSNorm(D, eps=1e-6)
        self.rope = nn.RoPE(64, traditional=False, base=1e7)
        self.update(nn.utils.tree_map(lambda a: a.astype(mx.bfloat16), self.parameters()))

    def __call__(self, x, mask=None, cache=None):
        raise NotImplementedError


def round4_call(self, x, cache):
    """the patched GatedAttention.__call__ without YaRN, verbatim (the reference for bit identity)"""
    B, L, _ = x.shape
    q, gate = mx.split(self.q_proj(x).reshape(B, L, self.n_heads, -1), 2, axis=-1)
    gate = gate.reshape(B, L, -1)
    k, v = self.k_proj(x), self.v_proj(x)
    q = self.q_norm(q).transpose(0, 2, 1, 3)
    k = self.k_norm(k.reshape(B, L, self.n_kv, -1)).transpose(0, 2, 1, 3)
    v = v.reshape(B, L, self.n_kv, -1).transpose(0, 2, 1, 3)
    q = self.rope(q, offset=cache.offset)
    k = self.rope(k, offset=cache.offset)
    o = cache.attend(q, k, v, self.scale, rope=getattr(self, "_rope_plain", None) or self.rope)
    return self.o_proj(o.transpose(0, 2, 1, 3).reshape(B, L, -1) * mx.sigmoid(gate))


attn = FakeGatedAttention()
attn.__class__ = patch._make_class(FakeGatedAttention)
X = rnd((1, 4300, HID), 1)
XD = [rnd((1, 1, HID), 100 + t) for t in range(6)]

# ---------------------------------------------------------------- 1 below the threshold: bit-identical to the attention without YaRN
POLICIES = {
    "dense": dict(mode="dense"),
    "sparse+kernel": dict(mode="sparse", top_k=4, window_pages=3, agg="lse", rerank=4, kernel=True),
    "sparse+remap": dict(mode="sparse", top_k=4, window_pages=3, agg="lse", rerank=4, remap=True),
    "sparse+remap+kernel": dict(mode="sparse", top_k=4, window_pages=3, agg="lse", rerank=4, remap=True, kernel=True),
    "windowed prefill+remap": dict(mode="sparse", top_k=4, window_pages=3, agg="lse", rerank=4, remap=True, kernel=True,
                                   prefill_window=1024, prefill_top_k=3, prefill_rep=128, prefill_remap=True),
}
for bits in (None, 8, (8, 4), 3):
    for pname, pk in POLICIES.items():
        outs = []
        for impl in ("new", "round4"):
            pol = pc.SparsePolicy(**pk)
            ex = 512 if bits else 0
            c = pc.PagedKVCache(pol, 3, bits=bits, exact=ex, exact_slack=256)
            ys = []
            for a, b in ((0, 1500), (1500, 3000), (3000, 4300)):
                xs = X[:, a:b]
                ys.append(attn(xs, cache=c) if impl == "new" else round4_call(attn, xs, c))
            for t in range(6):
                ys.append(attn(XD[t], cache=c) if impl == "new" else round4_call(attn, XD[t], c))
            mx.eval(ys)
            outs.append(ys)
        same = all(bool(mx.array_equal(a, b).item()) for a, b in zip(*outs))
        check(f"no YaRN == the attention without YaRN, bit for bit, bits={bits}, {pname}", same)

ok = True
for n in (1000, 131072, 200000, 258048):
    r = patch.plan_for_length(n)
    ok &= r is not None and r["yarn_factor"] is None
ok &= patch.yarn_factor_for(262144) is None and patch.yarn_factor_for(262145) == 2 and patch.yarn_factor_for(786432) == 3
c0 = pc.PagedKVCache(pc.SparsePolicy(), 3, bits=8)
ok &= c0.yarn is None and c0.rope_override is None
check("plans up to 262,144 positions carry no YaRN; factor = ceil(planned / 262,144) past them", ok)

# ---------------------------------------------------------------- 2 YarnRoPE == the official formula
def hf_yarn(dim, base, factor, orig, beta_fast=32, beta_slow=1):
    """transformers' _compute_yarn_parameters (truncate=True), numpy float64"""
    def corr_dim(rot):
        return (dim * math.log(orig / (rot * 2 * math.pi))) / (2 * math.log(base))
    low, high = max(math.floor(corr_dim(beta_fast)), 0), min(math.ceil(corr_dim(beta_slow)), dim - 1)
    pos = base ** (np.arange(0, dim, 2) / dim)
    extra, inter = 1.0 / pos, 1.0 / (factor * pos)
    hi = high + 0.001 if low == high else high
    ramp = np.clip((np.arange(dim // 2) - low) / (hi - low), 0, 1)
    ef = 1 - ramp
    return inter * (1 - ef) + extra * ef, (0.1 * math.log(factor) + 1.0 if factor > 1 else 1.0)


for f in (2, 3, 4):
    spec = {"factor": float(f), "original_max": 262144, "dims": 64, "base": 1e7, "traditional": False}
    y = pc.yarn_rope(spec)
    inv_ref, af = hf_yarn(64, 1e7, f, 262144)
    inv = np.array(pc.rope_inv_freq(y)).astype(np.float64)
    rel = float(np.max(np.abs(inv - inv_ref) / inv_ref))
    xq = rnd((1, 1, 3, D), 7 + f, mx.float32)
    pos0 = 37 * f                        # small: float32 angles exact enough to check the formula itself
    got = np.array(y(xq, offset=pos0))[0, 0]
    xn = np.array(xq)[0, 0].astype(np.float64)
    ref = xn.copy()
    for t in range(3):
        ang = (pos0 + t) * inv_ref
        c_, s_ = np.cos(ang), np.sin(ang)
        x1, x2 = xn[t, :32], xn[t, 32:64]
        ref[t, :32] = (x1 * c_ - x2 * s_) * af
        ref[t, 32:64] = (x2 * c_ + x1 * s_) * af
    d_rot = float(np.abs(got[:, :64] - ref[:, :64]).max())
    d_pass = float(np.abs(got[:, 64:] - xn[:, 64:]).max())
    check(f"YaRN x{f} == official formula (inverse frequencies, temperature, rotation at {pos0:,})",
          rel < 1e-5 and abs(y.mscale - af) < 1e-12 and d_rot < 2e-3 and d_pass == 0.0,
          f"max rel inv_freq diff {rel:.1e}, temperature {y.mscale:.6f}, rotary max|diff| {d_rot:.1e}, "
          f"position-free dims unchanged")

# ---------------------------------------------------------------- 3 a YaRN session through the patched attention
spec2 = {"factor": 2.0, "original_max": 262144, "dims": 64, "base": 1e7, "traditional": False}
Y2 = pc.yarn_rope(spec2)
for pname in ("dense", "sparse+remap+kernel", "windowed prefill+remap"):
    outs = []
    for impl in ("patched", "manual"):
        pol = pc.SparsePolicy(**POLICIES[pname])
        c = pc.PagedKVCache(pol, 3, bits=8, exact=512, exact_slack=256, yarn=spec2)
        ys = []
        for xs in [X[:, 0:1500], X[:, 1500:3000], X[:, 3000:4300]] + XD:
            if impl == "patched":
                ys.append(attn(xs, cache=c))
            else:                         # the same code with the session's YaRN in place of the model's RoPE
                B, L, _ = xs.shape
                q, gate = mx.split(attn.q_proj(xs).reshape(B, L, HQ, -1), 2, axis=-1)
                gate = gate.reshape(B, L, -1)
                k, v = attn.k_proj(xs), attn.v_proj(xs)
                q = attn.q_norm(q).transpose(0, 2, 1, 3)
                k = attn.k_norm(k.reshape(B, L, H, -1)).transpose(0, 2, 1, 3)
                v = v.reshape(B, L, H, -1).transpose(0, 2, 1, 3)
                q, k = Y2(q, offset=c.offset), Y2(k, offset=c.offset)
                o = c.attend(q, k, v, attn.scale, rope=Y2)
                ys.append(attn.o_proj(o.transpose(0, 2, 1, 3).reshape(B, L, -1) * mx.sigmoid(gate)))
        mx.eval(ys)
        outs.append(ys)
    same = all(bool(mx.array_equal(a, b).item()) for a, b in zip(*outs))
    check(f"YaRN session: the patched attention uses the session's YaRN for q, k and remap, {pname}", same)

# ---------------------------------------------------------------- 4 re-rotation under YaRN
k0 = rnd((1, H, P, D), 31, mx.float32)
PLAIN = nn.RoPE(64, traditional=False, base=1e7)


def compose_err(rope, p0, dlt):
    stored = rope(k0, offset=p0)                                 # rows at p0, p0 + 1, ... (YaRN: temperature applied)
    a = pc.rope_rotate(stored.reshape(H * P, 1, 1, D), rope, mx.full((H * P,), dlt, mx.int32))   # as _remap_keys
    b = rope(k0, offset=p0 + dlt).reshape(H * P, 1, 1, D)
    return float(mx.abs(a - b).max())


small = max(compose_err(Y2, p0, d) for p0, d in ((5, 7), (100, 1000), (3000, 20000)))   # deltas >= 0, as in remap
big = [(compose_err(Y2, p0, d), compose_err(PLAIN, p0, d)) for p0, d in ((60000, 540000), (300000, 123), (5, 400000))]
check("remap under YaRN: R(d) R(p) k == R(p + d) k with the scaled frequencies, temperature applied once",
      small < 5e-3 and all(y <= 1.5 * pl + 5e-3 for y, pl in big),
      f"max|diff| {small:.1e} below 24K; at 400K-600K {max(y for y, _ in big):.1e} vs plain RoPE "
      f"{max(pl for _, pl in big):.1e} (float32 angles)")

for bits in (8, (8, 3), 3):
    for exact in (0, 512):
        res = []
        for kern in (False, True):
            pol = pc.SparsePolicy(mode="dense", top_k=6, window_pages=3, agg="lse", rerank=4, remap=True)
            c = pc.PagedKVCache(pol, 3, bits=bits, exact=exact, exact_slack=256, yarn=spec2)
            K = rnd((1, H, 5000, D), 41); V = rnd((1, H, 5000, D), 42); Q = rnd((1, HQ, 5000, D), 43)
            for a in range(0, 5000, 1500):
                b = min(5000, a + 1500)
                mx.eval(c.attend(Y2(Q[:, :, a:b], offset=a), Y2(K[:, :, a:b], offset=a), V[:, :, a:b], D ** -0.5, rope=Y2))
            pol.mode = "sparse"; pol.kernel = kern
            q = Y2(rnd((1, HQ, 1, D), 44), offset=5000); k = Y2(rnd((1, H, 1, D), 45), offset=5000)
            o = c.attend(q, k, rnd((1, H, 1, D), 46), D ** -0.5, rope=Y2)
            mx.eval(o)
            res.append(o)
        d = float(mx.abs(res[0].astype(mx.float32) - res[1].astype(mx.float32)).max())
        check(f"kernel remap with YaRN frequencies == MLX-op remap path, bits={bits}, exact={exact}", d < 1e-2,
              f"max|diff| {d:.2e}")

# ---------------------------------------------------------------- 5 session / deepcopy / to_bits keep the spec
tmpd = tempfile.mkdtemp(prefix="longctx_yarn_")
try:
    pol = pc.SparsePolicy(mode="sparse", top_k=4, window_pages=3, agg="lse", rerank=4, remap=True, kernel=True)
    c = pc.PagedKVCache(pol, 3, bits=(8, 4), exact=256, exact_slack=128, yarn=spec2)
    K = rnd((1, H, 2000, D), 51); V = rnd((1, H, 2000, D), 52)
    for a in range(0, 2000, 1000):
        mx.eval(c.attend(Y2(rnd((1, HQ, 1000, D), 53 + a), offset=a), Y2(K[:, :, a:a + 1000], offset=a),
                         V[:, :, a:a + 1000], D ** -0.5, rope=Y2))
    ga = ArraysCache(2); ga.cache = [rnd((1, 3, 64), 60), rnd((1, 4, 8, 8), 61)]
    session.save_state(f"{tmpd}/s", [ga, c], list(range(10)), mx.zeros((1, 5)), {})
    loaded, _, _, _, _ = session.load_state(f"{tmpd}/s", pc.SparsePolicy(**{k: getattr(pol, k) for k in (
        "mode", "top_k", "window_pages", "agg", "rerank", "remap", "kernel")}), reserve=64)
    c2 = loaded[1]
    c3 = copy.deepcopy(c)
    c4 = c.to_bits((8, 4), exact=256)
    q = Y2(rnd((1, HQ, 1, D), 70), offset=2000); k = Y2(rnd((1, H, 1, D), 71), offset=2000); v = rnd((1, H, 1, D), 72)
    outs = []
    for cc in (c, c2, c3, c4):
        outs.append(cc.attend(q, k, v, D ** -0.5, rope=cc.rope_override))
        cc.trim(1)
    mx.eval(outs)
    same = all(bool(mx.array_equal(outs[0], o).item()) for o in outs[1:3])
    near = float(mx.abs(outs[0].astype(mx.float32) - outs[3].astype(mx.float32)).max())
    check("session save/load and deepcopy keep the YaRN spec (identical decode); to_bits keeps it",
          same and c2.yarn == c.yarn and c3.yarn == c.yarn and c4.yarn == c.yarn and near < 2e-2,
          f"to_bits max|diff| {near:.1e} (re-quantized store)")
    ok = (not patch.needs_reprefill([c0], 262144)) and patch.needs_reprefill([c0], 262145) and \
        (not patch.needs_reprefill([c], 524288)) and patch.needs_reprefill([c], 524289)
    check("re-prefill rule: plain RoPE past 262,144 or a YaRN factor too small for the planned length", ok)
finally:
    shutil.rmtree(tmpd, ignore_errors=True)

print(f"\n{'ALL PASS' if not FAIL else 'FAILED: ' + ', '.join(FAIL)}")
sys.exit(1 if FAIL else 0)

"""Two-stage (rerank) page selection == an independent float32 recomputation (toy shapes; no model).
  python nibbler/longctx/test_toy4.py [module]"""
import importlib, os, sys
import numpy as np
import mlx.core as mx
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
pc = importlib.import_module(sys.argv[1] if len(sys.argv) > 1 else "paged_cache")
H, HQ, D, P = 2, 16, 256, 64
SC = D ** -0.5
FAIL = []
def check(name, ok, detail=""):
    print(f"{'PASS' if ok else 'FAIL'}  {name}  {detail}", flush=True)
    if not ok: FAIL.append(name)
def rnd(shape, seed): return mx.random.normal(shape, key=mx.random.key(seed)).astype(mx.bfloat16)
for bits in (None, 8, 4):
    pol = pc.SparsePolicy(mode="dense", top_k=6, window_pages=3, rerank=4)
    c = pc.PagedKVCache(pol, 3, bits=bits)
    n = 9000
    K = rnd((1, H, n, D), 1); V = rnd((1, H, n, D), 2)
    q = rnd((1, HQ, 1, D), 3)
    Kn = np.array(K.astype(mx.float32)); qn = np.array(q.astype(mx.float32))[0, :, 0]
    Kn[0, 0, 70 * P + 10: 70 * P + 14] += 0.6 * qn[2]           # planted: page 70, KV head 0, query head 2
    Kn[0, 1, 33 * P + 50: 33 * P + 52] += 0.6 * qn[12]          # planted: page 33, KV head 1, query head 12
    K = mx.array(Kn).astype(mx.bfloat16)
    for a in range(0, n, 2048):
        mx.eval(c.attend(rnd((1, HQ, min(n, a + 2048) - a, D), 10 + a), K[:, :, a:a + 2048], V[:, :, a:a + 2048], SC))
    # stage 2 alone on a fixed candidate set (every 3rd page + the planted ones)
    cand_np = np.array([sorted(set(range(1, 130, 3)) | {70, 33})] * H, dtype=np.uint32)
    sel = np.array(c._rerank(q.reshape(1, H, 8, D), mx.array(cand_np)[None], 6, SC))[0]
    Ks = np.array(c.dense_kv(0, c.offset)[0].astype(mx.float32))[0]
    ok = True
    for h in range(H):
        Kp = Ks[h, : (c.offset // P) * P].reshape(-1, P, D)
        qh = qn[h * 8:(h + 1) * 8]
        cand = cand_np[h].astype(int)
        logits = np.einsum("gd,ptd->gpt", qh, Kp[cand]) * SC
        z = logits.reshape(8, -1)
        z = (z - (np.log(np.exp(z - z.max(1, keepdims=True)).sum(1, keepdims=True)) + z.max(1, keepdims=True)))
        score = z.reshape(8, len(cand), P).max(axis=(0, 2))
        want = set(cand[np.argsort(-score)[:6]].tolist())
        got = set(int(p) for p in sel[h])
        ok &= len(want & got) >= 5 and (70 if h == 0 else 33) in got
    check(f"rerank stage 2 == exact top-k among given candidates, finds the planted pages, bits={bits}", ok)

# score options: qtop / mid change only the stage-1 score; check against numpy
for score, qtop in (("quest", 32), ("mid", 0), ("mid", 64)):
    pol = pc.SparsePolicy(mode="dense", top_k=6, window_pages=3, score=score, qtop=qtop)
    c = pc.PagedKVCache(pol, 3, bits=None)
    K = rnd((1, H, 5000, D), 21); V = rnd((1, H, 5000, D), 22)
    for a in range(0, 5000, 2048):
        mx.eval(c.attend(rnd((1, HQ, min(5000, a + 2048) - a, D), 30 + a), K[:, :, a:a + 2048], V[:, :, a:a + 2048], SC))
    pol.mode = "sparse"
    q = rnd((1, HQ, 1, D), 23)
    mx.eval(c.attend(q, rnd((1, H, 1, D), 24), rnd((1, H, 1, D), 25), SC))
    far = np.array(c.last_selected)[0]
    qn = np.array(q.astype(mx.float32))[0, :, 0]
    Ks = np.array(c.dense_kv(0, c.offset)[0].astype(mx.float32))[0]
    n_pages = -(-c.offset // P); c1 = n_pages - 3
    ok = True
    for h in range(H):
        Kp = Ks[h, : (c.offset // P) * P].reshape(-1, P, D)
        per = []
        for g in range(8):
            qv = qn[h * 8 + g].copy()
            if qtop:
                qv[np.argsort(-np.abs(qv))[qtop:]] = 0
            per.append(np.maximum(qv * Kp.max(1), qv * Kp.min(1)).sum(-1) if score == "quest" else ((Kp.max(1) + Kp.min(1)) / 2) @ qv)
        sc = np.stack(per, -1)[1:c1].max(-1)
        want = set((np.argsort(-sc)[:6] + 1).tolist())
        got = set(int(p) for p in far[h] if 1 <= p < c1)
        ok &= len(want & got) >= 5
    check(f"page score {score} qtop={qtop} == numpy", ok)
# windowed prefill with rerank: output == reference attention over [sinks + selected far pages remapped | window]
import mlx.nn as nn
ROPE = nn.RoPE(64, traditional=False, base=1e7)
for bits in (None, 4, 3, 2):
    pol = pc.SparsePolicy(mode="dense", top_k=4, window_pages=4, prefill_window=1024, prefill_top_k=3, prefill_rep=128,
                          prefill_remap=True, rerank=4, agg="lse")
    c = pc.PagedKVCache(pol, 3, bits=bits)
    n0 = 4000
    Kr = rnd((1, H, n0, D), 61); Vr = rnd((1, H, n0, D), 62); Qr = rnd((1, HQ, n0, D), 63)
    pw = pol.prefill_window; pol.prefill_window = 0
    for a in range(0, n0, 1500):
        b = min(n0, a + 1500)
        mx.eval(c.attend(ROPE(Qr[:, :, a:b], offset=a), ROPE(Kr[:, :, a:b], offset=a), Vr[:, :, a:b], SC, rope=ROPE))
    pol.prefill_window = pw
    L = 1100
    Qc = rnd((1, HQ, L, D), 64); Kc = rnd((1, H, L, D), 65); Vc = rnd((1, H, L, D), 66)
    a = c.offset
    o = c.attend(ROPE(Qc, offset=a), ROPE(Kc, offset=a), Vc, SC, rope=ROPE); mx.eval(o)
    far = np.array(c.last_selected)[0]
    n = c.offset; w0 = max(1, (a - 1024) // P) * P
    Kst, Vst = c.dense_kv(0, n)
    qn = np.array(ROPE(Qc, offset=a).astype(mx.float32))[0]
    worst = 0.0
    for h in range(H):
        tok_far = np.concatenate([np.arange(p * P, (p + 1) * P) for p in far[h]])
        nA = len(tok_far)
        kf = []
        for j, p in enumerate(far[h]):
            delta = (w0 - nA + j * P) - p * P
            page = Kst[0, h, p * P:(p + 1) * P].astype(mx.float32).reshape(P, 1, 1, D)
            kf.append(np.array(ROPE(page, offset=delta)).reshape(P, D))
        Kh = np.concatenate(kf + [np.array(Kst[0, h, w0:n].astype(mx.float32))])
        Vh = np.concatenate([np.array(Vst[0, h].astype(mx.float32))[tok_far], np.array(Vst[0, h, w0:n].astype(mx.float32))])
        for g in range(8):
            sc = qn[h * 8 + g] @ Kh.T * SC
            sc = np.where(np.arange(Kh.shape[0])[None] <= (Kh.shape[0] - L + np.arange(L)[:, None]), sc, -np.inf)
            sc -= sc.max(-1, keepdims=True); pr = np.exp(sc); pr /= pr.sum(-1, keepdims=True)
            worst = max(worst, float(np.abs(np.array(o[0, h * 8 + g].astype(mx.float32)) - pr @ Vh).max()))
    check(f"windowed prefill with rerank selection == reference, bits={bits}", worst < 3e-2 and far.shape[1] == 4,
          f"max|diff| {worst:.2e}, far pages {far.shape[1]}")

# late-layer selection: layer 31 publishes, the others reuse it within the same candidate range, own selection otherwise
pol = pc.SparsePolicy(mode="dense", top_k=5, window_pages=3, share_from=31)
cs = {L: pc.PagedKVCache(pol, L, bits=8) for L in (3, 31, 35)}
K = rnd((1, H, 4000, D), 71); V = rnd((1, H, 4000, D), 72)
for c in cs.values():
    for a in range(0, 4000, 2048):
        mx.eval(c.attend(rnd((1, HQ, min(4000, a + 2048) - a, D), 73 + a), K[:, :, a:a + 2048], V[:, :, a:a + 2048], SC))
pol.mode = "sparse"
k1 = rnd((1, H, 1, D), 74); v1 = rnd((1, H, 1, D), 75)
def step(seed):
    sel = {}
    for L in (3, 31, 35):                                  # model order within one decode step
        mx.eval(cs[L].attend(rnd((1, HQ, 1, D), seed + L), k1, v1, SC)); sel[L] = np.array(cs[L].last_selected)
    return sel
s1 = step(80)                                              # step 1: layer 3 has nothing published yet -> own pages
s2 = step(90)                                              # step 2: layer 3 reuses layer 31's step-1 pages
own3 = s1[3]
ok = np.array_equal(s1[35], s1[31]) and np.array_equal(s2[3], s1[31]) and np.array_equal(s2[35], s2[31])
ok &= not np.array_equal(own3, s1[31])
for c in cs.values():
    c.trim(1)                                              # restore -> nothing published
ok &= pol._pub is None
check("late-layer selection: published pages reused by earlier (next step) and later (same step) layers", ok)

# prefill_rerank: the windowed prefill's own rerank factor (a server keeps one policy for prefill and decode)
outs = []
for rr, prr in ((4, 0), (8, 4)):
    pol = pc.SparsePolicy(mode="dense", top_k=4, window_pages=4, prefill_window=1024, prefill_top_k=3, prefill_rep=128,
                          prefill_remap=True, rerank=rr, prefill_rerank=prr, agg="lse")
    c = pc.PagedKVCache(pol, 3, bits=3)
    Kr = rnd((1, H, 4000, D), 61); Vr = rnd((1, H, 4000, D), 62); Qr = rnd((1, HQ, 4000, D), 63)
    pol.prefill_window = 0
    for a in range(0, 4000, 1500):
        b = min(4000, a + 1500)
        mx.eval(c.attend(ROPE(Qr[:, :, a:b], offset=a), ROPE(Kr[:, :, a:b], offset=a), Vr[:, :, a:b], SC, rope=ROPE))
    pol.prefill_window = 1024
    o = c.attend(ROPE(rnd((1, HQ, 1100, D), 64), offset=4000), ROPE(rnd((1, H, 1100, D), 65), offset=4000),
                 rnd((1, H, 1100, D), 66), SC, rope=ROPE); mx.eval(o)
    outs.append((np.array(o.astype(mx.float32)), np.array(c.last_selected)))
check("prefill_rerank=4 with rerank=8 == rerank=4 (windowed prefill output and pages)",
      np.array_equal(outs[0][1], outs[1][1]) and np.array_equal(outs[0][0], outs[1][0]))

print(f"\n{'ALL PASS' if not FAIL else 'FAILED: ' + ', '.join(FAIL)}")
sys.exit(1 if FAIL else 0)

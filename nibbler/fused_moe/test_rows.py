"""Exactness of the multi-row path (fused_block / RowsBlock on R rows, as the speculative verify forward calls it).
The reference of a row is the T = 1 reference of that row alone: h_r + SparseMoE(post_attention_layernorm(h_r)) on
shape (1, 1, 2048), i.e. what single-token decoding computes.

 1. router kernel: per row, the 257 logits (256 router + shared-expert gate) == MLX's 1-row quantized matmuls on
    rms_norm(h), and the kernel's rms_norm(h) == nn.RMSNorm, for 6,144 rows at 3 scales on 2 random blocks;
 2. selection (K2 prologue): softmax(precise) -> top-8 -> renormalised scores == MLX's ops, 131,072 random logit rows,
    half of them drawn from a few values (heavy ties);
 3. 528 row batches, R = 1 .. 8, each run as shape (R, 2048) and (1, R, 2048), on 3 random blocks (routers plain /
    ties / near, see test_layers.py): rows random, identical (same experts), scaled copies, zero (all gates tie), 1e-4
    (near-uniform gates), mixed, boundary (8th and 9th logits equal before rounding), more random and boundary rows.
    Every batch is compared with the per-row T = 1 reference, with fused_block on each row alone, and with
    fused_block inside mx.compile;
 4. after the speculative engine's FusedRows (nibbler/mtp/qmv_rows.py, if present) re-points the router, shared-expert
    gate and shared-expert projections at views of stacked arrays: RowsBlock built afterwards gives the same bits;
 5. --real PATH: row batches (R = 1 .. 8 in turn) of the post-mixer hidden states of a text prefill through blocks
    0 .. --layers - 1 of an MLX checkpoint (only those tensors are loaded).

    python nibbler/fused_moe/test_rows.py [--real path/to/Qwen3.6-35B-A3B-4bit-DWQ] [--layers 3]"""
import argparse
import os
import sys
import time

import mlx.core as mx

import testlib as T
from fused_moe import HEADER, RowsBlock, _kernels, fused_block


def check_router(blk, scales, n):
    rb = RowsBlock(blk)
    K = _kernels()
    m, nl = blk.mlp, 0
    tot_l = tot_x = 0
    for scale in scales:
        H = (mx.random.normal((n, 2048)) * scale).astype(mx.bfloat16)
        logits, xn = K["norm_router"](inputs=[H, rb.nw, *rb.w.router, *rb.w.sgate], grid=(33 * 64, n, 1),
                                      threadgroup=(64, 1, 1), output_shapes=[(n, 257), (n, 2048)],
                                      output_dtypes=[mx.bfloat16, mx.bfloat16])
        XN = blk.post_attention_layernorm(H)
        ref = mx.concatenate([mx.concatenate([m.gate(XN[i:i + 1]), m.shared_expert_gate(XN[i:i + 1])], axis=-1)
                              for i in range(n)], axis=0)
        mx.eval(logits, xn, ref, XN)
        tot_l += T.bits_neq(logits, ref)
        tot_x += T.bits_neq(xn, XN)
        nl += n
    return nl, tot_l, tot_x


SEL_SRC = r"""
  uint lid = thread_position_in_threadgroup.x;
  uint row = threadgroup_position_in_grid.y;
  threadgroup float tg_f[4];
  threadgroup uint tg_k[16];
  uint sel_key[8];
  fm_select(logits + row * 257, lid, tg_f, tg_k, sel_key);
  if (lid == 0) {
    bfloat16_t score[8];
    fm_scores(sel_key, score);
    for (int k = 0; k < 8; k++) { idx[row * 8 + k] = sel_key[k] & 0xffu; sc[row * 8 + k] = score[k]; }
  }
"""


def check_selection():
    sel = mx.fast.metal_kernel(name="qwen_moe_test_select", input_names=["logits"], output_names=["idx", "sc"],
                               source=SEL_SRC, header=HEADER)
    mi = ms = n = 0
    for trial in range(8):
        N = 16384
        if trial % 2:
            L = mx.random.randint(-3, 3, (N, 256)).astype(mx.bfloat16) * 0.5            # heavy ties
        else:
            L = (mx.random.normal((N, 256)) * [0.5, 2.0, 6.0, 1.0][trial // 2]).astype(mx.bfloat16)
        Lp = mx.concatenate([L, mx.zeros((N, 1), dtype=mx.bfloat16)], axis=-1)   # column 256: shared gate (unused)
        idx, sc = sel(inputs=[Lp], grid=(64, N, 1), threadgroup=(64, 1, 1), output_shapes=[(N, 8), (N, 8)],
                      output_dtypes=[mx.uint32, mx.bfloat16])
        gates = mx.softmax(L, axis=-1, precise=True)
        inds = mx.argpartition(gates, kth=-8, axis=-1)[..., -8:]
        s = mx.take_along_axis(gates, inds, axis=-1)
        s = s / s.sum(axis=-1, keepdims=True)
        mx.eval(idx, sc, inds, s)
        mi += T.bits_neq(idx, inds.astype(mx.uint32))
        ms += T.bits_neq(sc, s)
        n += N
    return n, mi, ms


def row_sets(blk, R):
    base = (mx.random.normal((1, 2048)) * 0.8).astype(mx.bfloat16)
    rnd = (mx.random.normal((R, 2048)) * mx.random.uniform(0.05, 4.0, (R, 1))).astype(mx.bfloat16)
    sets = {
        "random": rnd,
        "identical": mx.repeat(base, R, axis=0),
        "scaled copies": (base.astype(mx.float32) * (1 + 0.01 * mx.arange(R)[:, None])).astype(mx.bfloat16),
        "zero": mx.zeros((R, 2048), dtype=mx.bfloat16),
        "1e-4": (mx.random.normal((R, 2048)) * 1e-4).astype(mx.bfloat16),
        "mixed": mx.concatenate(([rnd[0:1], mx.zeros((1, 2048), dtype=mx.bfloat16), base, base] * 2)[:R], axis=0),
        "boundary": T.boundary_inputs(blk, mx.random.normal((R, 2048)) * mx.random.uniform(0.1, 4.0, (R, 1))),
    }
    for j in range(15):                                   # more random and boundary batches
        scale = [0.03, 0.2, 0.5, 1.0, 3.0, 12.0][j % 6]
        x = mx.random.normal((R, 2048)) * scale
        sets[f"extra {j}"] = T.boundary_inputs(blk, x) if j % 3 == 2 else x.astype(mx.bfloat16)
    return sets


def check_batches(blk, batches, compiled=True):
    """batches: list of (R, 2048) arrays; each is run with shape (R, 2048) and with shape (1, R, 2048)"""
    rb = RowsBlock(blk)
    comp = mx.compile(rb.__call__) if compiled else None
    res = {"bits rows vs reference": 0, "bits rows vs T=1 kernel": 0, "bits compiled vs eager": 0,
           "runs with array_equal false": 0}
    nb = nr = 0
    for H in batches:
        R = H.shape[0]
        for shape in ((R, 2048), (1, R, 2048)):
            h = H.reshape(shape)
            out = rb(h)
            ref = T.ffn_ref_rows(blk, h)
            t1 = mx.concatenate([rb(H[r].reshape(1, 1, 2048)).reshape(1, 2048) for r in range(R)], axis=0)
            eq = mx.array_equal(out, ref)
            outs = [out, ref, t1, eq]
            if comp is not None:
                outs.append(comp(h))
            mx.eval(outs)
            assert out.shape == shape
            res["bits rows vs reference"] += T.bits_neq(out, ref)
            res["bits rows vs T=1 kernel"] += T.bits_neq(out.reshape(R, 2048), t1)
            res["runs with array_equal false"] += 0 if eq.item() else 1
            if comp is not None:
                res["bits compiled vs eager"] += T.bits_neq(outs[-1], out)
        nb += 1
        nr += R
    return nb, nr, res


def check_fused_rows(blk):
    """the speculative engine's FusedRows re-pointing, if its module is present; None otherwise"""
    d = os.path.join(T.ROOT, "nibbler", "mtp")
    if not os.path.isfile(os.path.join(d, "qmv_rows.py")):
        return None
    sys.path.insert(0, d)
    from qmv_rows import FusedRows
    H = (mx.random.normal((4, 2048)) * 0.8).astype(mx.bfloat16)
    before = RowsBlock(blk)(H)
    mx.eval(before)
    m = blk.mlp
    FusedRows([m.gate, m.shared_expert_gate])
    FusedRows([m.shared_expert.gate_proj, m.shared_expert.up_proj])
    after = RowsBlock(blk)(H)                     # built after the re-pointing, as the engine does
    ref = T.ffn_ref_rows(blk, H)
    mx.eval(after, ref)
    return T.bits_neq(after, before) + T.bits_neq(after, ref)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--real", default=None, help="path of an MLX Qwen3.6-35B-A3B checkpoint (optional)")
    ap.add_argument("--layers", type=int, default=3, help="--real: blocks 0 .. N-1")
    A = ap.parse_args()
    t0 = time.time()
    ok = True
    mx.random.seed(5)

    nl = tl = tx = 0
    for seed, router in enumerate(("plain", "ties")):
        blk = T.random_block(0, router=router, seed=200 + seed)
        a, b, c = check_router(blk, (0.05, 1.0, 10.0), 1024)
        nl, tl, tx = nl + a, tl + b, tx + c
        del blk
        mx.clear_cache()
    ok &= tl == 0 and tx == 0
    print(f"1. router kernel: {nl} rows x 257 logits, differing bits vs MLX 1-row router + shared gate {tl}; "
          f"rms_norm differing bits {tx}", flush=True)

    n, mi, ms = check_selection()
    ok &= mi == 0 and ms == 0
    print(f"2. selection: {n} logit rows (half with heavy ties), index mismatches {mi}, score mismatches {ms}",
          flush=True)

    tot = {}
    nb = nr = 0
    fr = None
    for seed, router in enumerate(("plain", "ties", "near")):
        blk = T.random_block(seed, router=router, seed=300 + seed)
        batches = [H for R in range(1, 9) for H in row_sets(blk, R).values()]
        b, r, res = check_batches(blk, batches)
        nb, nr = nb + b, nr + r
        tot = {k: tot.get(k, 0) + v for k, v in res.items()}
        print(f"   random block, router {router}: {b} batches ({r} rows), each as (R, 2048) and (1, R, 2048): "
              f"{res}", flush=True)
        if router == "plain":
            fr = check_fused_rows(blk)
        del blk
        mx.clear_cache()
    ok &= all(v == 0 for v in tot.values())
    print(f"3. random weights: {nb} row batches (R = 1..8, {nr} rows), each as (R, 2048) and (1, R, 2048): "
          f"{tot}", flush=True)
    if fr is None:
        print("4. FusedRows re-pointing: skipped (nibbler/mtp/qmv_rows.py not found)")
    else:
        ok &= fr == 0
        print(f"4. RowsBlock after FusedRows re-pointing: differing bits vs before and vs reference {fr}")

    if A.real:
        embed, blocks, tok = T.load_real(A.real, A.layers)
        ids = T.real_token_ids(tok)
        hs, _ = T.real_hidden_states(embed, blocks, ids)
        for i, (blk, h) in enumerate(zip(blocks, hs)):
            H = h.reshape(-1, 2048)
            batches, s, R = [], 0, 1
            while s < H.shape[0]:
                batches.append(H[s:s + R])
                s += R
                R = R % 8 + 1
            b, r, res = check_batches(blk, batches, compiled=False)
            ok &= all(v == 0 for v in res.values())
            print(f"5. real block {i}: {b} batches ({r} rows: the {len(ids)}-token text prefill), each as (R, 2048) "
                  f"and (1, R, 2048): {res}", flush=True)
        print(f"   real weights: peak memory {mx.get_peak_memory() / 1e9:.2f} GB")
    print(f"{'PASS' if ok else 'FAIL'} ({time.time() - t0:.0f} s, peak memory {mx.get_peak_memory() / 1e9:.2f} GB)")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())

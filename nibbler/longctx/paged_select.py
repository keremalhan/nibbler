"""Fused page selection for paged sparse decode: Quest candidates + exact rerank in 4 Metal dispatches per layer
(instead of ~25 small MLX ops). Same math as PagedKVCache's ops path with agg="lse", score="quest" (rank, then rerank),
scores summed in float32 and (bf16=True, the default) rounded to bf16 where the ops path's matmuls round them,
top-k by a deterministic radix select (ties: the lower page first).
4 dispatches (3 without rerank).

  K1 qscore   one simdgroup per 4 candidate pages: Quest upper bound of each page for the selection rows (z)
  K2 quest    one threadgroup per KV head: per-row log-sum-exp of z over the candidates, page score
              max_r(z - lse_r), top KC pages (sorted)
  K3 rerank   one simdgroup per candidate page: exact logits of its 64 stored keys (dequantized from the store) for the
              selection rows: per-row max and sum-exp over the page
  K4 final    one threadgroup per KV head: per-row lse over all candidate tokens, page score max_r(max_t z - lse_r),
              top kk pages (sorted)
Selection rows: the G = 8 query heads of each KV head (attend_rows: row 0's). D = 256, page = 64."""
import mlx.core as mx

D, G, P = 256, 8, 64

_HEADER = r"""
inline uint fkey(float f) {                 // order-preserving uint of a float (larger float -> larger key)
    uint u = as_type<uint>(f);
    return (u & 0x80000000u) ? ~u : (u | 0x80000000u);
}
"""

# top-k of vals[0, n) by key, ties to the lower index; writes the chosen indices (ascending) through EMIT(j, i).
# Expects: uint t (thread in a 1024-thread threadgroup), int n, int kk; vals indexed VAL(i); contiguous blocks per thread.
_TOPK = r"""
    {
        const int B = (n + 1023) / 1024;
        const int i0 = min(n, (int)t * B), i1 = min(n, i0 + B);
        threadgroup atomic_uint hist[256];
        threadgroup uint sh[4];                 // prefix, mask, remaining
        threadgroup uint part[32];
        uint T = 0, need = 0;
        bool all = (kk >= n);
        if (!all) {
            if (t == 0) { sh[0] = 0u; sh[1] = 0u; sh[2] = (uint)kk; }
            for (int pass = 0; pass < 4; pass++) {
                const uint shift = 24u - 8u * (uint)pass;
                if (t < 256) atomic_store_explicit(&hist[t], 0u, memory_order_relaxed);
                threadgroup_barrier(mem_flags::mem_threadgroup);
                const uint prefix = sh[0], mask = sh[1];
                for (int i = i0; i < i1; i++) {
                    uint kv = fkey(VAL(i));
                    if ((kv & mask) == prefix) atomic_fetch_add_explicit(&hist[(kv >> shift) & 255u], 1u, memory_order_relaxed);
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                if (t == 0) {
                    uint rem = sh[2], cum = 0u; int b = 255;
                    for (; b > 0; b--) {
                        uint c = atomic_load_explicit(&hist[b], memory_order_relaxed);
                        if (cum + c >= rem) break;
                        cum += c;
                    }
                    sh[2] = rem - cum; sh[0] = prefix | ((uint)b << shift); sh[1] = mask | (255u << shift);
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
            T = sh[0]; need = sh[2];
        }
        // per thread: keys above T are taken; keys equal to T in index order until `need` of them
        uint c_eq = 0, c_gt = 0;
        for (int i = i0; i < i1; i++) {
            uint kv = all ? 0u : fkey(VAL(i));
            c_gt += (all || kv > T) ? 1u : 0u;
            c_eq += (!all && kv == T) ? 1u : 0u;
        }
        // exclusive scan of c_eq over threads (thread order = index order)
        uint lane = t & 31u, sg = t >> 5;
        uint pre = simd_prefix_exclusive_sum(c_eq);
        if (lane == 31u) part[sg] = pre + c_eq;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        uint off = 0;
        for (uint s2 = 0; s2 < sg; s2++) off += part[s2];
        const uint eq_before = off + pre;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const uint take_eq = (need > eq_before) ? min(c_eq, need - eq_before) : 0u;
        const uint mine = c_gt + take_eq;
        pre = simd_prefix_exclusive_sum(mine);
        if (lane == 31u) part[sg] = pre + mine;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        off = 0;
        for (uint s2 = 0; s2 < sg; s2++) off += part[s2];
        uint j = off + pre, eq_seen = 0;
        for (int i = i0; i < i1; i++) {
            uint kv = all ? 0u : fkey(VAL(i));
            bool take = all || kv > T;
            if (!all && kv == T) { take = eq_seen < take_eq; eq_seen++; }
            if (take) { EMIT(j, i); j++; }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
"""

_QSCORE = r"""
    // grid (32, NSG, H), threadgroup (32, SPT, 1): simdgroup g scores candidate pages [g*PPS, (g+1)*PPS) for the NR
    // selection rows (lane: dims 8*lane .. 8*lane+7 of both summary halves; coalesced reads)
    uint lane = thread_position_in_threadgroup.x;
    uint g = threadgroup_position_in_grid.y * SPT + thread_position_in_threadgroup.y;
    uint h = threadgroup_position_in_grid.z;
    const int S0 = meta[0], NCAND = meta[1], CPG = meta[3], RQ = meta[4], PPS = meta[5];
    const float scale = fmeta[0];
    const int i0 = (int)g * PPS;
    if (i0 >= NCAND) return;
    const int i1 = min(NCAND, i0 + PPS);
    float qv[NR][8];
    for (int r = 0; r < NR; r++)
        for (int k = 0; k < 8; k++) qv[r][k] = (float)q[(((size_t)(h * NR + r)) * RQ) * 256 + lane * 8 + k];
    for (int i = i0; i < i1; i++) {
        const device bfloat16_t* sp = summ + ((size_t)h * CPG + (S0 + i)) * 512;
        float mxv[8], mnv[8];
        for (int k = 0; k < 8; k++) { mxv[k] = (float)sp[lane * 8 + k]; mnv[k] = (float)sp[256 + lane * 8 + k]; }
        for (int r = 0; r < NR; r++) {
            float sc = 0.0f;
            for (int k = 0; k < 8; k++) sc += (qv[r][k] > 0.0f) ? qv[r][k] * mxv[k] : qv[r][k] * mnv[k];
            float zs = simd_sum(sc);
            if (BF16S) zs = (float)(bfloat16_t)zs;     // the MLX-op path's bf16 matmul output
            float z = zs * scale;
            if (lane == 0) zbuf[((size_t)h * NCAND + i) * NR + r] = z;
        }
    }
"""

_QUEST = r"""
    // grid (1024, 1, H), threadgroup (1024, 1, 1): one threadgroup per KV head: per-row log-sum-exp of the Quest
    // logits over all candidates, page score max_r(z - lse_r), the KC best pages (ascending)
    uint t = thread_position_in_threadgroup.x;
    uint h = threadgroup_position_in_grid.z;
    const int S0 = meta[0], NCAND = meta[1], KC = meta[2];
    const int B = (NCAND + 1023) / 1024;
    const int i0 = min(NCAND, (int)t * B), i1 = min(NCAND, i0 + B);
    float m[NR], l[NR];
    for (int r = 0; r < NR; r++) { m[r] = -INFINITY; l[r] = 0.0f; }
    for (int i = i0; i < i1; i++) {
        for (int r = 0; r < NR; r++) {
            float z = zbuf[((size_t)h * NCAND + i) * NR + r];
            float mn = max(m[r], z);
            l[r] = l[r] * metal::exp(m[r] - mn) + metal::exp(z - mn);
            m[r] = mn;
        }
    }
    threadgroup float rm[32 * NR], rl[32 * NR];
    threadgroup float lse[NR];
    uint lane = t & 31u, sg = t >> 5;
    for (int r = 0; r < NR; r++) {
        float M = simd_max(m[r]);
        float L = simd_sum((m[r] == -INFINITY) ? 0.0f : l[r] * metal::exp(m[r] - M));
        if (lane == 0) { rm[sg * NR + r] = M; rl[sg * NR + r] = L; }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (t < NR) {
        float M = -INFINITY;
        for (int s2 = 0; s2 < 32; s2++) M = max(M, rm[s2 * NR + t]);
        float L = 0.0f;
        for (int s2 = 0; s2 < 32; s2++) L += (rm[s2 * NR + t] == -INFINITY) ? 0.0f : rl[s2 * NR + t] * metal::exp(rm[s2 * NR + t] - M);
        lse[t] = M + metal::log(L);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (int i = i0; i < i1; i++) {
        float a = -INFINITY;
        for (int r = 0; r < NR; r++) a = max(a, zbuf[((size_t)h * NCAND + i) * NR + r] - lse[r]);
        abuf[(size_t)h * NCAND + i] = a;
    }
    threadgroup_barrier(mem_flags::mem_device);
    if (PL) {                                 // the attention kernel's page list: sinks | selected | window pages
        const int NS1 = meta[6], SP0 = meta[7], NW = meta[8], C1 = meta[9], NL = meta[10];
        for (int x = t; x < NS1; x += 1024) plist[(size_t)h * NL + x] = (uint)(SP0 + x);
        for (int x = t; x < NW; x += 1024) plist[(size_t)h * NL + NS1 + KC + x] = (uint)(C1 + x);
    }
    const int n = NCAND, kk = KC;
#define VAL(i) abuf[(size_t)h * NCAND + (i)]
#define EMIT(j, i) { cand[(size_t)h * KC + (j)] = (uint)(S0 + (i)); \
                     if (PL) plist[(size_t)h * meta[10] + meta[6] + (j)] = (uint)(S0 + (i)); }
""" + _TOPK + r"""
#undef VAL
#undef EMIT
"""

_RERANK = r"""
    // grid (32, NSLOT, H), threadgroup (32, PPT, 1): one simdgroup per candidate page
    uint lane = thread_position_in_threadgroup.x;
    uint idx = threadgroup_position_in_grid.y * PPT + thread_position_in_threadgroup.y;
    uint h = threadgroup_position_in_grid.z;
    const int KC = meta[0], CAP = meta[1], RQ = meta[2];
    const float scale = fmeta[0];
    if ((int)idx >= KC) return;
    constexpr int WK = 256 * BITS_K / 32, NG = 4;
    uint page = cand[(size_t)h * KC + idx];
    float qr[NR][8];
    for (int r = 0; r < NR; r++)
        for (int i = 0; i < 8; i++) qr[r][i] = (float)q[(((size_t)(h * NR + r)) * RQ) * 256 + lane * 8 + i];
    float m[NR], l[NR];
    for (int r = 0; r < NR; r++) { m[r] = -INFINITY; l[r] = 0.0f; }
    for (int t = 0; t < 64; t++) {
        size_t row = (size_t)h * CAP + (size_t)page * 64 + t;
        float sk = (float)ks[row * NG + lane / 8], bk = (float)kb[row * NG + lane / 8];
        float k[8];
        if (BITS_K == 8) {
            uint a0 = kq[row * WK + lane * 2], a1 = kq[row * WK + lane * 2 + 1];
            for (int i = 0; i < 4; i++) { k[i] = sk * (float)((a0 >> (8 * i)) & 0xffu) + bk;
                                          k[i + 4] = sk * (float)((a1 >> (8 * i)) & 0xffu) + bk; }
        } else if (BITS_K == 3) {
            uint bit0 = lane * 24, w0 = bit0 >> 5, sh = bit0 & 31;
            ulong v64 = (ulong)kq[row * WK + w0];
            if (sh + 24 > 32) v64 |= ((ulong)kq[row * WK + w0 + 1]) << 32;
            for (int i = 0; i < 8; i++) k[i] = sk * (float)((v64 >> (sh + 3 * i)) & 0x7ul) + bk;
        } else {
            uint a0 = kq[row * WK + lane];
            for (int i = 0; i < 8; i++) k[i] = sk * (float)((a0 >> (4 * i)) & 0xfu) + bk;
        }
        for (int r = 0; r < NR; r++) {
            float s = 0.0f;
            for (int i = 0; i < 8; i++) s += qr[r][i] * k[i];
            float zs = simd_sum(s);
            if (BF16S) zs = (float)(bfloat16_t)zs;     // the MLX-op path's bf16 quantized-matmul output
            float z = zs * scale;
            float mn = max(m[r], z);
            l[r] = l[r] * metal::exp(m[r] - mn) + metal::exp(z - mn);
            m[r] = mn;
        }
    }
    if (lane == 0)
        for (int r = 0; r < NR; r++) { pm[((size_t)h * KC + idx) * NR + r] = m[r]; pl[((size_t)h * KC + idx) * NR + r] = l[r]; }
"""

_FINAL = r"""
    // grid (1024, 1, H), threadgroup (1024, 1, 1): one threadgroup per KV head
    uint t = thread_position_in_threadgroup.x;
    uint h = threadgroup_position_in_grid.z;
    const int KC = meta[0], KK = meta[1];
    threadgroup float lse[NR];
    threadgroup float rm[32 * NR], rl[32 * NR];
    uint lane = t & 31u, sg = t >> 5;
    const int B = (KC + 1023) / 1024;
    const int i0 = min(KC, (int)t * B), i1 = min(KC, i0 + B);
    for (int r = 0; r < NR; r++) {
        float M = -INFINITY;
        for (int i = i0; i < i1; i++) M = max(M, pm[((size_t)h * KC + i) * NR + r]);
        float L = 0.0f;
        for (int i = i0; i < i1; i++) L += pl[((size_t)h * KC + i) * NR + r] * metal::exp(pm[((size_t)h * KC + i) * NR + r] - M);
        float SM = simd_max(M);
        float SL = simd_sum((M == -INFINITY) ? 0.0f : L * metal::exp(M - SM));
        if (lane == 0) { rm[sg * NR + r] = SM; rl[sg * NR + r] = SL; }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (t < NR) {
        float M = -INFINITY;
        for (int s2 = 0; s2 < 32; s2++) M = max(M, rm[s2 * NR + t]);
        float L = 0.0f;
        for (int s2 = 0; s2 < 32; s2++) L += (rm[s2 * NR + t] == -INFINITY) ? 0.0f : rl[s2 * NR + t] * metal::exp(rm[s2 * NR + t] - M);
        lse[t] = M + metal::log(L);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (int i = i0; i < i1; i++) {
        float a = -INFINITY;
        for (int r = 0; r < NR; r++) a = max(a, pm[((size_t)h * KC + i) * NR + r] - lse[r]);
        abuf[(size_t)h * KC + i] = a;
    }
    threadgroup_barrier(mem_flags::mem_device);
    if (PL) {                                 // the attention kernel's page list: sinks | selected | window pages
        const int NS1 = meta[2], SP0 = meta[3], NW = meta[4], C1 = meta[5], NL = meta[6];
        for (int x = t; x < NS1; x += 1024) plist[(size_t)h * NL + x] = (uint)(SP0 + x);
        for (int x = t; x < NW; x += 1024) plist[(size_t)h * NL + NS1 + KK + x] = (uint)(C1 + x);
    }
    const int n = KC, kk = KK;
#define VAL(i) abuf[(size_t)h * KC + (i)]
#define EMIT(j, i) { uint pg_ = cand[(size_t)h * KC + (i)]; sel[(size_t)h * KK + (j)] = pg_; \
                     if (PL) plist[(size_t)h * meta[6] + meta[2] + (j)] = pg_; }
""" + _TOPK + r"""
#undef VAL
#undef EMIT
"""

_K = {}


def _kernels():
    if not _K:
        _K["qscore"] = mx.fast.metal_kernel(name="longctx_sel_qscore", input_names=["q", "summ", "meta", "fmeta"],
                                            output_names=["zbuf"], source=_QSCORE, header=_HEADER)
        _K["quest"] = mx.fast.metal_kernel(name="longctx_sel_quest", input_names=["zbuf", "meta"],
                                           output_names=["abuf", "cand", "plist"], source=_QUEST, header=_HEADER)
        _K["rerank"] = mx.fast.metal_kernel(name="longctx_sel_rerank",
                                            input_names=["q", "kq", "ks", "kb", "cand", "meta", "fmeta"],
                                            output_names=["pm", "pl"], source=_RERANK, header=_HEADER)
        _K["final"] = mx.fast.metal_kernel(name="longctx_sel_final", input_names=["pm", "pl", "cand", "meta"],
                                           output_names=["abuf", "sel", "plist"], source=_FINAL, header=_HEADER)
    return _K


def fused_select(q, summ, store_k, k_bits, s, c1, kk, kc, scale, rerank=True, debug=False, plist=None, bf16=True):
    """q (1, H*G, Rq, D): queries (selection rows: row 0 of every query head); summ (1, H, cap/P, 2D) page summaries;
    store_k the quantized key store (packed, scales, biases). Candidates: pages [s, c1). Returns the kk selected pages
    (1, H, kk) uint32, ascending (rerank: the kk best of the kc Quest candidates by exact score).
    bf16: round the two score sums to bf16 where the MLX-op path's matmuls do (float32 accumulation, bf16 output);
    False: float32 scores throughout.
    plist (sp0, nw): also return the attention kernel's page list (1, H, (s - sp0) + kk + nw) = sink pages sp0..s-1,
    the selected pages, window pages c1..c1+nw-1, written by the last kernel (no extra dispatch)."""
    kern = _kernels()
    H, CPG = summ.shape[1], summ.shape[2]
    Rq = q.shape[2]
    ncand = c1 - s
    fm = mx.array([scale], dtype=mx.float32)
    kc_ = min(kc if rerank else kk, ncand)
    last_quest = not rerank or kk >= kc_
    if plist is not None:
        sp0, nw = plist
        ns1 = s - sp0
        nl = ns1 + min(kk, kc_) + nw
        pmeta = [ns1, sp0, nw, c1, nl]
    else:
        nl, pmeta = 0, [0, 0, 0, 0, 0]
    pps = 4                                          # candidate pages per simdgroup in the scoring pass
    nsg = -(-ncand // pps)
    spt = 8
    meta = mx.array([s, ncand, kc_, CPG, Rq, pps] + pmeta, dtype=mx.int32)
    zbuf = kern["qscore"](inputs=[q.reshape(-1), summ, meta, fm], template=[("NR", G), ("SPT", spt), ("BF16S", int(bf16))],
                          grid=(32, -(-nsg // spt) * spt, H), threadgroup=(32, spt, 1),
                          output_shapes=[(H * ncand * G,)], output_dtypes=[mx.float32])[0]
    pl_q = int(plist is not None and last_quest)
    qa, cand, plq = kern["quest"](inputs=[zbuf, meta], template=[("NR", G), ("PL", pl_q)], grid=(1024, 1, H),
                                  threadgroup=(1024, 1, 1),
                                  output_shapes=[(H * ncand,), (H * kc_,), (H * nl,) if pl_q else (1,)],
                                  output_dtypes=[mx.float32, mx.uint32, mx.uint32])
    if last_quest:
        out = cand.reshape(1, H, kc_)
        if debug:
            return out, qa.reshape(H, ncand), cand.reshape(H, kc_), None, zbuf.reshape(H, ncand, G)
        return (out, plq.reshape(1, H, nl)) if plist is not None else out
    ppt = 8
    nslot = -(-kc_ // ppt) * ppt
    meta2 = mx.array([kc_, store_k[0].shape[2], Rq], dtype=mx.int32)
    pm, pl = kern["rerank"](inputs=[q.reshape(-1), store_k[0], store_k[1], store_k[2], cand, meta2, fm],
                            template=[("NR", G), ("BITS_K", k_bits), ("PPT", ppt), ("BF16S", int(bf16))],
                            grid=(32, nslot, H),
                            threadgroup=(32, ppt, 1), output_shapes=[(H * kc_ * G,), (H * kc_ * G,)],
                            output_dtypes=[mx.float32, mx.float32])
    pl_f = int(plist is not None)
    meta3 = mx.array([kc_, kk] + pmeta, dtype=mx.int32)
    ra, sel, plf = kern["final"](inputs=[pm, pl, cand, meta3], template=[("NR", G), ("PL", pl_f)], grid=(1024, 1, H),
                                 threadgroup=(1024, 1, 1),
                                 output_shapes=[(H * kc_,), (H * kk,), (H * nl,) if pl_f else (1,)],
                                 output_dtypes=[mx.float32, mx.uint32, mx.uint32])
    if debug:
        return sel.reshape(1, H, kk), qa.reshape(H, ncand), cand.reshape(H, kc_), ra.reshape(H, kc_), \
            zbuf.reshape(H, ncand, G)
    return (sel.reshape(1, H, kk), plf.reshape(1, H, nl)) if plist is not None else sel.reshape(1, H, kk)

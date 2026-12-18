"""Fused Metal decode attention over a page list (mx.fast.metal_kernel): 2 dispatches per layer instead of ~25 MLX ops.

paged_decode(q, scale, store_k, store_v, pages, n_a, bits, sinks, window)
  q        (1, H*G, 1, D) bf16 query of one decode step (D = 256, G = 8 query heads per KV head)
  store_k  quantized store (packed uint32 (1, H, cap, D*bits/32), scales, biases (1, H, cap, D/64) bf16)
  bits     one width for both stores, or a (key, value) pair; kernel v2 reads 8 / 4 / 3 bits for each
           independently, kernel v1 one width of 8 or 4
  pages    (1, H, n_sel) uint32 page indices; the first n_a tokens of their concatenation are attended (segment A)
  sinks    optional (Ks, Vs) bf16 (1, H, >= ns, D) rows [0, ns) (segment S: the exact first page)
  window   optional (Kw, Vw, x0, nw) bf16 buffers (1, H, XC, D), rows [x0, x0 + nw) (segment W: exact recent tokens)
Kernel 1: one simdgroup (32 lanes, 8 dims each) per chunk of CHUNK tokens of one KV head; all 8 query heads at once;
          online softmax; writes partial (o, max, sum) per chunk. Kernel 2: merges the chunks (log-sum-exp).
Dequantization follows mx.dequantize (affine, group 64: w = scale * q + bias, low bits first)."""
import mlx.core as mx

D, G, P, GS = 256, 8, 64, 64

_PARTIAL = r"""
    uint lane = thread_position_in_threadgroup.x;
    uint c = threadgroup_position_in_grid.x;
    uint h = threadgroup_position_in_grid.y;
    const int NSEL = meta[0], NA = meta[1], CAP = meta[2], NS = meta[3], XC = meta[4], XW0 = meta[5], NW = meta[6];
    const int NCA = meta[7], NCS = meta[8], NC = meta[9], SROWS = meta[10], SDELTA = meta[11];
    constexpr int D = 256, G = 8, P = 64, GS = 64;
    constexpr int W = D * BITS / 32;           // packed words per row
    constexpr int NG = D / GS;                 // groups per row
    float qr[G][8];
    for (int g = 0; g < G; g++)
        for (int i = 0; i < 8; i++) qr[g][i] = (float)q[(h * G + g) * D + lane * 8 + i] * fmeta[0];
    // remap (REMAP == 1): keys of a far page sit rotated at their true position p but are attended as if at p + delta;
    // q . R(delta) k == R(-delta) q . k, so the query's 64 rotary dims (lanes 0..7) are rotated by -delta per page
    float qx[G][8];
    for (int g = 0; g < G; g++) for (int i = 0; i < 8; i++) qx[g][i] = qr[g][i];
    int cur_delta = 0;
    float m[G], l[G], acc[G][8];
    for (int g = 0; g < G; g++) { m[g] = -INFINITY; l[g] = 0.0f; for (int i = 0; i < 8; i++) acc[g][i] = 0.0f; }
    int seg, j0, j1;
    if ((int)c < NCA) { seg = 0; j0 = c * CHUNK; j1 = min(NA, j0 + CHUNK); }
    else if ((int)c < NCA + NCS) { seg = 1; j0 = (c - NCA) * CHUNK; j1 = min(NS, j0 + CHUNK); }
    else { seg = 2; j0 = (c - NCA - NCS) * CHUNK; j1 = min(NW, j0 + CHUNK); }
    for (int j = j0; j < j1; j++) {
        float k[8], v[8];
        if (REMAP) {
            int dl = (seg == 0) ? deltas[h * NSEL + j / P] : ((seg == 1) ? SDELTA : 0);
            if (dl != cur_delta || j == j0) {
                cur_delta = dl;
                for (int g = 0; g < G; g++) {
                    for (int i = 0; i < 8; i++) {
                        float x = qr[g][i];
                        float other = simd_shuffle_xor(x, 4);          // pair partner: dim d <-> d +/- 32
                        if (lane < 8) {
                            int pair = (lane & 3) * 8 + i;
                            float ang = -(float)dl * inv_freq[pair];
                            float cs = metal::precise::cos(ang), sn = metal::precise::sin(ang);
                            qx[g][i] = (lane < 4) ? (x * cs - other * sn) : (x * cs + other * sn);
                        } else {
                            qx[g][i] = x;
                        }
                    }
                }
            }
        }
        if (seg == 0) {
            uint page = pages[h * NSEL + j / P];
            size_t row = (size_t)h * CAP + (size_t)page * P + (j % P);
            float sk = (float)ks[row * NG + lane / 8], bk = (float)kb[row * NG + lane / 8];
            float sv = (float)vs[row * NG + lane / 8], bv = (float)vb[row * NG + lane / 8];
            if (BITS == 8) {
                uint a0 = kq[row * W + lane * 2], a1 = kq[row * W + lane * 2 + 1];
                uint c0 = vq[row * W + lane * 2], c1 = vq[row * W + lane * 2 + 1];
                for (int i = 0; i < 4; i++) {
                    k[i] = sk * (float)((a0 >> (8 * i)) & 0xffu) + bk; k[i + 4] = sk * (float)((a1 >> (8 * i)) & 0xffu) + bk;
                    v[i] = sv * (float)((c0 >> (8 * i)) & 0xffu) + bv; v[i + 4] = sv * (float)((c1 >> (8 * i)) & 0xffu) + bv;
                }
            } else {
                uint a0 = kq[row * W + lane], c0 = vq[row * W + lane];
                for (int i = 0; i < 8; i++) {
                    k[i] = sk * (float)((a0 >> (4 * i)) & 0xfu) + bk;
                    v[i] = sv * (float)((c0 >> (4 * i)) & 0xfu) + bv;
                }
            }
        } else {
            size_t row = (seg == 1) ? ((size_t)h * SROWS + j) : ((size_t)h * XC + XW0 + j);
            for (int i = 0; i < 8; i++) {
                k[i] = (seg == 1) ? (float)xsk[row * D + lane * 8 + i] : (float)xwk[row * D + lane * 8 + i];
                v[i] = (seg == 1) ? (float)xsv[row * D + lane * 8 + i] : (float)xwv[row * D + lane * 8 + i];
            }
        }
        for (int g = 0; g < G; g++) {
            float s = 0.0f;
            for (int i = 0; i < 8; i++) s += (REMAP ? qx[g][i] : qr[g][i]) * k[i];
            s = simd_sum(s);
            float mn = max(m[g], s);
            float al = metal::exp(m[g] - mn), p = metal::exp(s - mn);
            l[g] = l[g] * al + p;
            for (int i = 0; i < 8; i++) acc[g][i] = acc[g][i] * al + p * v[i];
            m[g] = mn;
        }
    }
    for (int g = 0; g < G; g++) {
        size_t base = ((size_t)(h * NC + c) * G + g);
        for (int i = 0; i < 8; i++) o_part[base * D + lane * 8 + i] = acc[g][i];
        if (lane == 0) { ml_part[base * 2] = m[g]; ml_part[base * 2 + 1] = l[g]; }
    }
"""


_PARTIAL2 = r"""
    // v2: chunks of exactly 32 tokens; pass 1 scores (lane t keeps token t's 8 head scores), one softmax per chunk
    // computed in parallel over lanes, pass 2 accumulates V with the broadcast weights.
    uint lane = thread_position_in_threadgroup.x;
    uint c = threadgroup_position_in_grid.x;
    uint h = threadgroup_position_in_grid.y;
    const int NSEL = meta[0], NA = meta[1], CAP = meta[2], NS = meta[3], XC = meta[4], XW0 = meta[5], NW = meta[6];
    const int NCA = meta[7], NCS = meta[8], NC = meta[9], SROWS = meta[10], SDELTA = meta[11];
    constexpr int D = 256, G = 8, P = 64, GS = 64;
    constexpr int WK = D * BITS_K / 32, WV = D * BITS_V / 32;   // packed words per key / value row
    constexpr int NG = D / GS;
    int seg, j0, j1;
    if ((int)c < NCA) { seg = 0; j0 = c * 32; j1 = min(NA, j0 + 32); }
    else if ((int)c < NCA + NCS) { seg = 1; j0 = (c - NCA) * 32; j1 = min(NS, j0 + 32); }
    else { seg = 2; j0 = (c - NCA - NCS) * 32; j1 = min(NW, j0 + 32); }
    float qr[G][8];
    for (int g = 0; g < G; g++)
        for (int i = 0; i < 8; i++) qr[g][i] = (float)q[(h * G + g) * D + lane * 8 + i] * fmeta[0];
    if (REMAP) {   // one page per chunk (32 | 64): rotate the query's rotary dims by -delta once
        int dl = (seg == 0) ? deltas[h * NSEL + j0 / P] : ((seg == 1) ? SDELTA : 0);
        if (dl != 0) {
            for (int g = 0; g < G; g++) {
                for (int i = 0; i < 8; i++) {
                    float x = qr[g][i];
                    float other = simd_shuffle_xor(x, 4);
                    if (lane < 8) {
                        float ang = -(float)dl * inv_freq[(lane & 3) * 8 + i];
                        float cs = metal::precise::cos(ang), sn = metal::precise::sin(ang);
                        qr[g][i] = (lane < 4) ? (x * cs - other * sn) : (x * cs + other * sn);
                    }
                }
            }
        }
    }
    // row of token j (segment-relative) in its buffer
    auto row_of = [&](int j) -> size_t {
        if (seg == 0) { uint page = pages[h * NSEL + j / P]; return (size_t)h * CAP + (size_t)page * P + (j % P); }
        if (seg == 1) return (size_t)h * SROWS + j;
        return (size_t)h * XC + XW0 + j;
    };
    float sc[G];
    for (int g = 0; g < G; g++) sc[g] = -1e30f;
    for (int t = 0; t < j1 - j0; t++) {
        size_t row = row_of(j0 + t);
        float k[8];
        if (seg == 0) {
            float sk = (float)ks[row * NG + lane / 8], bk = (float)kb[row * NG + lane / 8];
            if (BITS_K == 8) {
                uint a0 = kq[row * WK + lane * 2], a1 = kq[row * WK + lane * 2 + 1];
                for (int i = 0; i < 4; i++) { k[i] = sk * (float)((a0 >> (8 * i)) & 0xffu) + bk;
                                              k[i + 4] = sk * (float)((a1 >> (8 * i)) & 0xffu) + bk; }
            } else if (BITS_K == 3) {         // little-endian bit stream: this lane's 8 values = bits [24 lane, +24)
                uint bit0 = lane * 24, w0 = bit0 >> 5, sh = bit0 & 31;
                ulong v64 = (ulong)kq[row * WK + w0];
                if (sh + 24 > 32) v64 |= ((ulong)kq[row * WK + w0 + 1]) << 32;
                for (int i = 0; i < 8; i++) k[i] = sk * (float)((v64 >> (sh + 3 * i)) & 0x7ul) + bk;
            } else {
                uint a0 = kq[row * WK + lane];
                for (int i = 0; i < 8; i++) k[i] = sk * (float)((a0 >> (4 * i)) & 0xfu) + bk;
            }
        } else {
            for (int i = 0; i < 8; i++) k[i] = (seg == 1) ? (float)xsk[row * D + lane * 8 + i] : (float)xwk[row * D + lane * 8 + i];
        }
        for (int g = 0; g < G; g++) {
            float s = 0.0f;
            for (int i = 0; i < 8; i++) s += qr[g][i] * k[i];
            s = simd_sum(s);
            if ((int)lane == t) sc[g] = s;
        }
    }
    float m[G], l[G], p[G];
    for (int g = 0; g < G; g++) {
        m[g] = simd_max(sc[g]);
        p[g] = ((int)lane < j1 - j0) ? metal::exp(sc[g] - m[g]) : 0.0f;
        l[g] = simd_sum(p[g]);
    }
    float acc[G][8];
    for (int g = 0; g < G; g++) for (int i = 0; i < 8; i++) acc[g][i] = 0.0f;
    for (int t = 0; t < j1 - j0; t++) {
        size_t row = row_of(j0 + t);
        float v[8];
        if (seg == 0) {
            float sv = (float)vs[row * NG + lane / 8], bv = (float)vb[row * NG + lane / 8];
            if (BITS_V == 8) {
                uint c0 = vq[row * WV + lane * 2], c1 = vq[row * WV + lane * 2 + 1];
                for (int i = 0; i < 4; i++) { v[i] = sv * (float)((c0 >> (8 * i)) & 0xffu) + bv;
                                              v[i + 4] = sv * (float)((c1 >> (8 * i)) & 0xffu) + bv; }
            } else if (BITS_V == 3) {
                uint bit0 = lane * 24, w0 = bit0 >> 5, sh = bit0 & 31;
                ulong v64 = (ulong)vq[row * WV + w0];
                if (sh + 24 > 32) v64 |= ((ulong)vq[row * WV + w0 + 1]) << 32;
                for (int i = 0; i < 8; i++) v[i] = sv * (float)((v64 >> (sh + 3 * i)) & 0x7ul) + bv;
            } else {
                uint c0 = vq[row * WV + lane];
                for (int i = 0; i < 8; i++) v[i] = sv * (float)((c0 >> (4 * i)) & 0xfu) + bv;
            }
        } else {
            for (int i = 0; i < 8; i++) v[i] = (seg == 1) ? (float)xsv[row * D + lane * 8 + i] : (float)xwv[row * D + lane * 8 + i];
        }
        for (int g = 0; g < G; g++) {
            float pg = simd_broadcast(p[g], (ushort)t);
            for (int i = 0; i < 8; i++) acc[g][i] += pg * v[i];
        }
    }
    for (int g = 0; g < G; g++) {
        size_t base = ((size_t)(h * NC + c) * G + g);
        for (int i = 0; i < 8; i++) o_part[base * D + lane * 8 + i] = acc[g][i];
        if (lane == 0) { ml_part[base * 2] = (j1 > j0) ? m[g] : -1e30f; ml_part[base * 2 + 1] = l[g]; }
    }
"""

_COMBINE = r"""
    uint d = thread_position_in_grid.x, g = thread_position_in_grid.y, h = thread_position_in_grid.z;
    const int NC = meta[9];
    constexpr int D = 256, G = 8;
    float M = -INFINITY;
    for (int c = 0; c < NC; c++) M = max(M, ml_part[((size_t)(h * NC + c) * G + g) * 2]);
    float L = 0.0f, O = 0.0f;
    for (int c = 0; c < NC; c++) {
        size_t base = (size_t)(h * NC + c) * G + g;
        float w = metal::exp(ml_part[base * 2] - M);
        L += w * ml_part[base * 2 + 1];
        O += w * o_part[base * D + d];
    }
    out[(h * G + g) * D + d] = (bfloat16_t)(O / L);
"""


_PARTIAL_ROWS = r"""
    // R verify rows (one simdgroup each) of one KV head over the same 32-token chunk: the rows read the same pages at
    // the same time (shared through the cache), each with its own causal limit inside the block (CSEG: the segment
    // that holds the block's R tokens at its end; row r does not see the R - 1 - r block tokens after it)
    uint lane = thread_position_in_threadgroup.x;
    uint r = thread_position_in_threadgroup.y;
    uint c = threadgroup_position_in_grid.x;
    uint h = threadgroup_position_in_grid.z;
    const int NSEL = meta[0], NA = meta[1], CAP = meta[2], NS = meta[3], XC = meta[4], XW0 = meta[5], NW = meta[6];
    const int NCA = meta[7], NCS = meta[8], NC = meta[9], SROWS = meta[10], SDELTA = meta[11];
    const int R = meta[12], CSEG = meta[13];
    constexpr int D = 256, G = 8, P = 64, GS = 64;
    constexpr int WK = D * BITS_K / 32, WV = D * BITS_V / 32;
    constexpr int NG = D / GS;
    const int back = R - 1 - (int)r;
    int seg, j0, j1;
    if ((int)c < NCA) { seg = 0; j0 = c * 32; j1 = min(NA - (CSEG == 0 ? back : 0), j0 + 32); }
    else if ((int)c < NCA + NCS) { seg = 1; j0 = (c - NCA) * 32; j1 = min(NS, j0 + 32); }
    else { seg = 2; j0 = (c - NCA - NCS) * 32; j1 = min(NW - (CSEG == 2 ? back : 0), j0 + 32); }
    float qr[G][8];
    for (int g = 0; g < G; g++)
        for (int i = 0; i < 8; i++) qr[g][i] = (float)q[(((size_t)(h * G + g)) * R + r) * D + lane * 8 + i] * fmeta[0];
    if (REMAP) {
        int dl = (seg == 0) ? deltas[h * NSEL + j0 / P] : ((seg == 1) ? SDELTA : 0);
        if (dl != 0) {
            for (int g = 0; g < G; g++) {
                for (int i = 0; i < 8; i++) {
                    float x = qr[g][i];
                    float other = simd_shuffle_xor(x, 4);
                    if (lane < 8) {
                        float ang = -(float)dl * inv_freq[(lane & 3) * 8 + i];
                        float cs = metal::precise::cos(ang), sn = metal::precise::sin(ang);
                        qr[g][i] = (lane < 4) ? (x * cs - other * sn) : (x * cs + other * sn);
                    }
                }
            }
        }
    }
    auto row_of = [&](int j) -> size_t {
        if (seg == 0) { uint page = pages[h * NSEL + j / P]; return (size_t)h * CAP + (size_t)page * P + (j % P); }
        if (seg == 1) return (size_t)h * SROWS + j;
        return (size_t)h * XC + XW0 + j;
    };
    float sc[G];
    for (int g = 0; g < G; g++) sc[g] = -1e30f;
    for (int t = 0; t < j1 - j0; t++) {
        size_t row = row_of(j0 + t);
        float k[8];
        if (seg == 0) {
            float sk = (float)ks[row * NG + lane / 8], bk = (float)kb[row * NG + lane / 8];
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
        } else {
            for (int i = 0; i < 8; i++) k[i] = (seg == 1) ? (float)xsk[row * D + lane * 8 + i] : (float)xwk[row * D + lane * 8 + i];
        }
        for (int g = 0; g < G; g++) {
            float s = 0.0f;
            for (int i = 0; i < 8; i++) s += qr[g][i] * k[i];
            s = simd_sum(s);
            if ((int)lane == t) sc[g] = s;
        }
    }
    float m[G], l[G], p[G];
    for (int g = 0; g < G; g++) {
        m[g] = simd_max(sc[g]);
        p[g] = ((int)lane < j1 - j0) ? metal::exp(sc[g] - m[g]) : 0.0f;
        l[g] = simd_sum(p[g]);
    }
    float acc[G][8];
    for (int g = 0; g < G; g++) for (int i = 0; i < 8; i++) acc[g][i] = 0.0f;
    for (int t = 0; t < j1 - j0; t++) {
        size_t row = row_of(j0 + t);
        float v[8];
        if (seg == 0) {
            float sv = (float)vs[row * NG + lane / 8], bv = (float)vb[row * NG + lane / 8];
            if (BITS_V == 8) {
                uint c0 = vq[row * WV + lane * 2], c1 = vq[row * WV + lane * 2 + 1];
                for (int i = 0; i < 4; i++) { v[i] = sv * (float)((c0 >> (8 * i)) & 0xffu) + bv;
                                              v[i + 4] = sv * (float)((c1 >> (8 * i)) & 0xffu) + bv; }
            } else if (BITS_V == 3) {
                uint bit0 = lane * 24, w0 = bit0 >> 5, sh = bit0 & 31;
                ulong v64 = (ulong)vq[row * WV + w0];
                if (sh + 24 > 32) v64 |= ((ulong)vq[row * WV + w0 + 1]) << 32;
                for (int i = 0; i < 8; i++) v[i] = sv * (float)((v64 >> (sh + 3 * i)) & 0x7ul) + bv;
            } else {
                uint c0 = vq[row * WV + lane];
                for (int i = 0; i < 8; i++) v[i] = sv * (float)((c0 >> (4 * i)) & 0xfu) + bv;
            }
        } else {
            for (int i = 0; i < 8; i++) v[i] = (seg == 1) ? (float)xsv[row * D + lane * 8 + i] : (float)xwv[row * D + lane * 8 + i];
        }
        for (int g = 0; g < G; g++) {
            float pg = simd_broadcast(p[g], (ushort)t);
            for (int i = 0; i < 8; i++) acc[g][i] += pg * v[i];
        }
    }
    for (int g = 0; g < G; g++) {
        size_t base = (((size_t)(h * NC + c)) * R + r) * G + g;
        for (int i = 0; i < 8; i++) o_part[base * D + lane * 8 + i] = acc[g][i];
        if (lane == 0) { ml_part[base * 2] = (j1 > j0) ? m[g] : -1e30f; ml_part[base * 2 + 1] = (j1 > j0) ? l[g] : 0.0f; }
    }
"""

_COMBINE_ROWS = r"""
    uint d = thread_position_in_grid.x, gr = thread_position_in_grid.y, h = thread_position_in_grid.z;
    const int NC = meta[9], R = meta[12];
    constexpr int D = 256, G = 8;
    uint g = gr / R, r = gr % R;
    float M = -INFINITY;
    for (int c = 0; c < NC; c++) M = max(M, ml_part[((((size_t)(h * NC + c)) * R + r) * G + g) * 2]);
    float L = 0.0f, O = 0.0f;
    for (int c = 0; c < NC; c++) {
        size_t base = (((size_t)(h * NC + c)) * R + r) * G + g;
        float w = metal::exp(ml_part[base * 2] - M);
        L += w * ml_part[base * 2 + 1];
        O += w * o_part[base * D + d];
    }
    out[(((size_t)(h * G + g)) * R + r) * D + d] = (bfloat16_t)(O / L);
"""

_PARTIAL_ROWSC = r"""
    // _PARTIAL_ROWS with CPT 32-token sub-chunks per threadgroup (one simdgroup per row walks them in order, online
    // softmax across them): CPT x fewer partials for the combine. R = 1 is the 1-row decode (same code, same order).
    uint lane = thread_position_in_threadgroup.x;
    uint r = thread_position_in_threadgroup.y;
    uint c = threadgroup_position_in_grid.x;
    uint h = threadgroup_position_in_grid.z;
    const int NSEL = meta[0], NA = meta[1], CAP = meta[2], NS = meta[3], XC = meta[4], XW0 = meta[5], NW = meta[6];
    const int NCA = meta[7], NCS = meta[8], NC = meta[9], SROWS = meta[10], SDELTA = meta[11];
    const int R = meta[12], CSEG = meta[13];
    constexpr int D = 256, G = 8, P = 64, GS = 64, SPAN = 32 * CPT;
    constexpr int WK = D * BITS_K / 32, WV = D * BITS_V / 32;
    constexpr int NG = D / GS;
    const int back = R - 1 - (int)r;
    int seg, j0, jend;
    if ((int)c < NCA) { seg = 0; j0 = c * SPAN; jend = min(NA - (CSEG == 0 ? back : 0), j0 + SPAN); }
    else if ((int)c < NCA + NCS) { seg = 1; j0 = (c - NCA) * SPAN; jend = min(NS, j0 + SPAN); }
    else { seg = 2; j0 = (c - NCA - NCS) * SPAN; jend = min(NW - (CSEG == 2 ? back : 0), j0 + SPAN); }
    float qr[G][8];
    for (int g = 0; g < G; g++)
        for (int i = 0; i < 8; i++) qr[g][i] = (float)q[(((size_t)(h * G + g)) * R + r) * D + lane * 8 + i] * fmeta[0];
    if (REMAP) {     // CPT <= 2: a threadgroup's tokens lie in one page
        int dl = (seg == 0) ? deltas[h * NSEL + j0 / P] : ((seg == 1) ? SDELTA : 0);
        if (dl != 0) {
            for (int g = 0; g < G; g++) {
                for (int i = 0; i < 8; i++) {
                    float x = qr[g][i];
                    float other = simd_shuffle_xor(x, 4);
                    if (lane < 8) {
                        float ang = -(float)dl * inv_freq[(lane & 3) * 8 + i];
                        float cs = metal::precise::cos(ang), sn = metal::precise::sin(ang);
                        qr[g][i] = (lane < 4) ? (x * cs - other * sn) : (x * cs + other * sn);
                    }
                }
            }
        }
    }
    auto row_of = [&](int j) -> size_t {
        if (seg == 0) { uint page = pages[h * NSEL + j / P]; return (size_t)h * CAP + (size_t)page * P + (j % P); }
        if (seg == 1) return (size_t)h * SROWS + j;
        return (size_t)h * XC + XW0 + j;
    };
    float M[G], L[G], acc[G][8];
    for (int g = 0; g < G; g++) { M[g] = -1e30f; L[g] = 0.0f; for (int i = 0; i < 8; i++) acc[g][i] = 0.0f; }
    for (int u = 0; u < CPT; u++) {
        const int a0 = j0 + 32 * u, a1 = min(jend, a0 + 32);
        if (a1 <= a0) break;
        float sc[G];
        for (int g = 0; g < G; g++) sc[g] = -1e30f;
        for (int t = 0; t < a1 - a0; t++) {
            size_t row = row_of(a0 + t);
            float k[8];
            if (seg == 0) {
                float sk = (float)ks[row * NG + lane / 8], bk = (float)kb[row * NG + lane / 8];
                if (BITS_K == 8) {
                    uint w0_ = kq[row * WK + lane * 2], w1_ = kq[row * WK + lane * 2 + 1];
                    for (int i = 0; i < 4; i++) { k[i] = sk * (float)((w0_ >> (8 * i)) & 0xffu) + bk;
                                                  k[i + 4] = sk * (float)((w1_ >> (8 * i)) & 0xffu) + bk; }
                } else if (BITS_K == 3) {
                    uint bit0 = lane * 24, w0 = bit0 >> 5, sh = bit0 & 31;
                    ulong v64 = (ulong)kq[row * WK + w0];
                    if (sh + 24 > 32) v64 |= ((ulong)kq[row * WK + w0 + 1]) << 32;
                    for (int i = 0; i < 8; i++) k[i] = sk * (float)((v64 >> (sh + 3 * i)) & 0x7ul) + bk;
                } else {
                    uint w0_ = kq[row * WK + lane];
                    for (int i = 0; i < 8; i++) k[i] = sk * (float)((w0_ >> (4 * i)) & 0xfu) + bk;
                }
            } else {
                for (int i = 0; i < 8; i++) k[i] = (seg == 1) ? (float)xsk[row * D + lane * 8 + i] : (float)xwk[row * D + lane * 8 + i];
            }
            for (int g = 0; g < G; g++) {
                float s_ = 0.0f;
                for (int i = 0; i < 8; i++) s_ += qr[g][i] * k[i];
                s_ = simd_sum(s_);
                if ((int)lane == t) sc[g] = s_;
            }
        }
        float p[G];
        for (int g = 0; g < G; g++) {
            float mn = max(M[g], simd_max(sc[g]));
            float al = metal::exp(M[g] - mn);
            p[g] = ((int)lane < a1 - a0) ? metal::exp(sc[g] - mn) : 0.0f;
            L[g] = L[g] * al + simd_sum(p[g]);
            for (int i = 0; i < 8; i++) acc[g][i] *= al;
            M[g] = mn;
        }
        for (int t = 0; t < a1 - a0; t++) {
            size_t row = row_of(a0 + t);
            float v[8];
            if (seg == 0) {
                float sv = (float)vs[row * NG + lane / 8], bv = (float)vb[row * NG + lane / 8];
                if (BITS_V == 8) {
                    uint w0_ = vq[row * WV + lane * 2], w1_ = vq[row * WV + lane * 2 + 1];
                    for (int i = 0; i < 4; i++) { v[i] = sv * (float)((w0_ >> (8 * i)) & 0xffu) + bv;
                                                  v[i + 4] = sv * (float)((w1_ >> (8 * i)) & 0xffu) + bv; }
                } else if (BITS_V == 3) {
                    uint bit0 = lane * 24, w0 = bit0 >> 5, sh = bit0 & 31;
                    ulong v64 = (ulong)vq[row * WV + w0];
                    if (sh + 24 > 32) v64 |= ((ulong)vq[row * WV + w0 + 1]) << 32;
                    for (int i = 0; i < 8; i++) v[i] = sv * (float)((v64 >> (sh + 3 * i)) & 0x7ul) + bv;
                } else {
                    uint w0_ = vq[row * WV + lane];
                    for (int i = 0; i < 8; i++) v[i] = sv * (float)((w0_ >> (4 * i)) & 0xfu) + bv;
                }
            } else {
                for (int i = 0; i < 8; i++) v[i] = (seg == 1) ? (float)xsv[row * D + lane * 8 + i] : (float)xwv[row * D + lane * 8 + i];
            }
            for (int g = 0; g < G; g++) {
                float pg = simd_broadcast(p[g], (ushort)t);
                for (int i = 0; i < 8; i++) acc[g][i] += pg * v[i];
            }
        }
    }
    for (int g = 0; g < G; g++) {
        size_t base = (((size_t)(h * NC + c)) * R + r) * G + g;
        for (int i = 0; i < 8; i++) o_part[base * D + lane * 8 + i] = acc[g][i];
        if (lane == 0) { ml_part[base * 2] = M[g]; ml_part[base * 2 + 1] = L[g]; }
    }
"""

_K = {}
_DUMMY = {}


def _dummy(H):
    """placeholder inputs for absent segments / no remap (allocated once)"""
    if H not in _DUMMY:
        z = mx.zeros((1, H, 1, D), mx.bfloat16)
        _DUMMY[H] = (z, mx.zeros((1,), mx.int32), mx.zeros((32,), mx.float32))
        mx.eval(*_DUMMY[H])
    return _DUMMY[H]


def _kernels():
    if not _K:
        _K["partial"] = mx.fast.metal_kernel(
            name="longctx_paged_partial",
            input_names=["q", "kq", "ks", "kb", "vq", "vs", "vb", "pages", "xsk", "xsv", "xwk", "xwv", "meta", "deltas",
                         "inv_freq", "fmeta"],
            output_names=["o_part", "ml_part"], source=_PARTIAL)
        _K["partial2"] = mx.fast.metal_kernel(
            name="longctx_paged_partial2",
            input_names=["q", "kq", "ks", "kb", "vq", "vs", "vb", "pages", "xsk", "xsv", "xwk", "xwv", "meta", "deltas",
                         "inv_freq", "fmeta"],
            output_names=["o_part", "ml_part"], source=_PARTIAL2)
        _K["combine"] = mx.fast.metal_kernel(
            name="longctx_paged_combine", input_names=["o_part", "ml_part", "meta"], output_names=["out"],
            source=_COMBINE)
        _K["rows"] = mx.fast.metal_kernel(
            name="longctx_paged_rows",
            input_names=["q", "kq", "ks", "kb", "vq", "vs", "vb", "pages", "xsk", "xsv", "xwk", "xwv", "meta", "deltas",
                         "inv_freq", "fmeta"],
            output_names=["o_part", "ml_part"], source=_PARTIAL_ROWS)
        _K["rowsc"] = mx.fast.metal_kernel(
            name="longctx_paged_rowsc",
            input_names=["q", "kq", "ks", "kb", "vq", "vs", "vb", "pages", "xsk", "xsv", "xwk", "xwv", "meta", "deltas",
                         "inv_freq", "fmeta"],
            output_names=["o_part", "ml_part"], source=_PARTIAL_ROWSC)
        _K["combine_rows"] = mx.fast.metal_kernel(
            name="longctx_paged_combine_rows", input_names=["o_part", "ml_part", "meta"], output_names=["out"],
            source=_COMBINE_ROWS)
    return _K


def paged_decode(q, scale, store_k, store_v, pages, n_a, bits, sinks=None, ns=0, window=None, chunk=128,
                 deltas=None, sink_delta=0, inv_freq=None, version=1, cpt=1):
    """softmax attention of q over [segment A pages | sink rows | window rows]; returns (1, H*G, 1, D) in q's dtype.
    deltas (1, H, n_sel) int32 + sink_delta + inv_freq (32,): remapped positions (see the kernel comment).
    cpt > 1: CPT 32-token sub-chunks per threadgroup (the verify-rows kernel with R = 1: the same code and order as a
    verify block's row 0)."""
    if cpt > 1:
        return paged_decode_rows(q, scale, store_k, store_v, pages, n_a, bits, sinks=sinks, ns=ns, window=window,
                                 deltas=deltas, sink_delta=sink_delta, inv_freq=inv_freq, causal_seg=2, cpt=cpt)
    kern = _kernels()
    kbits, vbits = tuple(bits) if isinstance(bits, (tuple, list)) else (bits, bits)
    if version != 2 and (kbits != vbits or kbits not in (4, 8)):
        raise ValueError(f"kernel v1 reads one width of 8 or 4 bits (got {bits}); use version=2")
    if version == 2:
        chunk = 32
    H = pages.shape[1]
    zb, zi, zf = _dummy(H)
    nsel = pages.shape[-1]
    cap = store_k[0].shape[2]
    ncA = -(-n_a // chunk)
    xsk, xsv = sinks if sinks is not None else (zb, zb)
    srows = xsk.shape[2]
    ncS = -(-ns // chunk) if sinks is not None else 0
    if window is not None:
        xwk, xwv, x0, nw = window
        XC = xwk.shape[2]
    else:
        xwk = xwv = zb; x0 = nw = 0; XC = 1
    ncW = -(-nw // chunk)
    NC = max(1, ncA + ncS + ncW)
    meta = mx.array([nsel, n_a, cap, ns, XC, x0, nw, ncA, ncS, NC, srows, int(sink_delta)], dtype=mx.int32)
    remap = deltas is not None
    dl = deltas.astype(mx.int32) if remap else zi
    fq = inv_freq.astype(mx.float32) if remap else zf
    fmeta = mx.array([scale], dtype=mx.float32)
    o_part, ml_part = kern["partial2" if version == 2 else "partial"](
        inputs=[q.reshape(-1), store_k[0], store_k[1], store_k[2], store_v[0], store_v[1], store_v[2],
                pages.astype(mx.uint32), xsk, xsv, xwk, xwv, meta, dl, fq, fmeta],
        template=([("BITS_K", kbits), ("BITS_V", vbits)] if version == 2 else [("BITS", kbits)])
        + [("CHUNK", chunk), ("REMAP", int(remap))],
        grid=(32 * NC, H, 1), threadgroup=(32, 1, 1),
        output_shapes=[(H * NC * G * D,), (H * NC * G * 2,)], output_dtypes=[mx.float32, mx.float32])
    out = kern["combine"](inputs=[o_part, ml_part, meta], template=[], grid=(D, G, H), threadgroup=(256, 1, 1),
                          output_shapes=[(H * G * D,)], output_dtypes=[mx.bfloat16])[0]
    return out.reshape(1, H * G, 1, D)


def paged_decode_rows(q, scale, store_k, store_v, pages, n_a, bits, sinks=None, ns=0, window=None, deltas=None,
                      sink_delta=0, inv_freq=None, causal_seg=2, cpt=1):
    """R = q.shape[2] verify rows (q (1, H*G, R, D)) over ONE page set [segment A pages | sink rows | window rows]:
    row r attends to everything except the R - 1 - r last tokens of segment `causal_seg` (2: the window rows, when
    the store keeps exact copies; 0: segment A, without them), i.e. causal inside the verify block. One threadgroup
    of R simdgroups per (32-token chunk, KV head): the rows read the same pages together. Returns (1, H*G, R, D)."""
    kern = _kernels()
    kbits, vbits = tuple(bits) if isinstance(bits, (tuple, list)) else (bits, bits)
    H, R = pages.shape[1], q.shape[2]
    zb, zi, zf = _dummy(H)
    nsel = pages.shape[-1]
    cap = store_k[0].shape[2]
    if deltas is not None and cpt > 2:
        raise ValueError("remap needs cpt <= 2 (a threadgroup's tokens in one page)")
    chunk = 32 * cpt
    ncA = -(-n_a // chunk)
    xsk, xsv = sinks if sinks is not None else (zb, zb)
    srows = xsk.shape[2]
    ncS = -(-ns // chunk) if sinks is not None else 0
    if window is not None:
        xwk, xwv, x0, nw = window
        XC = xwk.shape[2]
    else:
        xwk = xwv = zb; x0 = nw = 0; XC = 1
    ncW = -(-nw // chunk)
    NC = max(1, ncA + ncS + ncW)
    meta = mx.array([nsel, n_a, cap, ns, XC, x0, nw, ncA, ncS, NC, srows, int(sink_delta), R, int(causal_seg)],
                    dtype=mx.int32)
    remap = deltas is not None
    dl = deltas.astype(mx.int32) if remap else zi
    fq = inv_freq.astype(mx.float32) if remap else zf
    fmeta = mx.array([scale], dtype=mx.float32)
    o_part, ml_part = kern["rows" if cpt == 1 else "rowsc"](
        inputs=[q.reshape(-1), store_k[0], store_k[1], store_k[2], store_v[0], store_v[1], store_v[2],
                pages.astype(mx.uint32), xsk, xsv, xwk, xwv, meta, dl, fq, fmeta],
        template=[("BITS_K", kbits), ("BITS_V", vbits), ("REMAP", int(remap))] + ([("CPT", cpt)] if cpt > 1 else []),
        grid=(32 * NC, R, H), threadgroup=(32, R, 1),
        output_shapes=[(H * NC * R * G * D,), (H * NC * R * G * 2,)], output_dtypes=[mx.float32, mx.float32])
    out = kern["combine_rows"](inputs=[o_part, ml_part, meta], template=[], grid=(D, G * R, H), threadgroup=(256, 1, 1),
                               output_shapes=[(H * G * R * D,)], output_dtypes=[mx.bfloat16])[0]
    return out.reshape(1, H * G, R, D)

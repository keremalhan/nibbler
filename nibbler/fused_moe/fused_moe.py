"""Fused feed-forward half of a Qwen3.6-35B-A3B block as three Metal kernels.

Computed function, for each row h (bf16, 2048 values) of the residual stream after the block's mixer:

    out = h + SparseMoE(rms_norm(h, post_attention_layernorm.weight, 1e-6))

with SparseMoE as in nibbler/model.py: an 8-bit softmax router over 256 experts, top-8 by argpartition, scores
renormalised, the 8 routed SwiGLU experts (4-bit) weighted and summed, plus one shared SwiGLU expert (4-bit) times
the sigmoid of an 8-bit shared-expert gate. In MLX the reference is a graph of 40 nodes at T = 1 (15 of them shape
or view operations); here it is three kernels:

  K1  norm_router   RMSNorm + router logits (256 rows) + shared-expert gate logit           33 threadgroups x 64
  K2  gate_up       softmax, top-8 and normalised scores (recomputed by every threadgroup from the logits), then
                    gate/up projections + SwiGLU for the 8 routed experts and the shared expert -> act[9, 512]
                                                                                            576 threadgroups x 64
  K3  down          down projections of the 9 slots, score products, sum of the 8 routed products, shared-expert
                    gate product, residual add                                             256 threadgroups x 64

Rows are independent: the grid's y dimension is the row index, and every row runs the same instructions as a
single-token (T = 1) decode of that row, so each output row is bit-identical to the T = 1 reference of that row.

Every rounding point follows MLX 0.32.4 so that the result is bit-identical to the reference:
  * quantized mat-vec rows: the arithmetic of MLX's qmv_fast kernel (lane split, pre-scaled x, per-block
    accumulation, simd_sum, one bf16 rounding); the 1-row shared-expert gate uses the same split (8 values per lane);
  * RMSNorm: rms_single_row (sum of squares in float, rsqrt, bf16 rounding of x * inv, then times the weight in bf16);
  * softmax: softmax_single_row<bf16, float> with precise=True, rounded to bf16;
  * top-8: MLX's argpartition result for 256 values, i.e. a stable ascending sort: among equal gates the higher
    expert index ranks higher; slot k holds the k-th entry of argpartition's last 8 (ascending gate order);
  * scores: sequential bf16 sum s0 + s1 + ... + s7, then bf16 division;
  * SwiGLU: sigmoid, gate * sigmoid and the product with up, each rounded to bf16 (mlx-lm's compiled swiglu);
  * weighted sum: each product bf16(down) * score is rounded to bf16, then the 8 products are added in bf16 as
    0 + p0 + p1 + ... + p7 (measured: MLX's sum over the expert axis of a (.., 8, 2048) bf16 array uses this order,
    one column-reduce thread per expert row, for 1 row and for 2..8 rows);
  * shared expert: sigmoid(gate logit) * bf16(down), then y + that product, then h + y, each in bf16.

Supported layers (MoEWeights raises ValueError otherwise): hidden size 2048, 256 experts, top-8 with renormalised
scores, expert and shared-expert intermediate size 512, MLX affine quantization with group size 64 (router and
shared-expert gate 8-bit; routed and shared expert projections 4-bit), bf16 scales and biases, no linear biases,
SwiGLU experts, RMSNorm weight bf16 with eps 1e-6, bf16 activations. Weights are read in place (no copies).

Public API:
  MoEWeights(moe)                       kernel inputs of one SparseMoE (references, validated)
  check_norm(norm)                      validate a post-attention RMSNorm
  fused_block(w, h, norm_weight)        the computed function above for h of shape (..., 2048), any number of rows
  RowsBlock(layer)                      callable h -> fused_block(MoEWeights(layer.mlp), h, norm weight)
"""
from __future__ import annotations

import mlx.core as mx
import mlx.nn as nn

__all__ = ["MoEWeights", "RowsBlock", "check_norm", "fused_block"]

N_EXP = 256          # routed experts
TOPK = 8             # experts per token
HID = 2048           # hidden size
INTER = 512          # routed and shared expert intermediate size
GROUP = 64           # quantization group size
NSLOT = TOPK + 1     # K2/K3 slots: 0..7 routed experts (rank order), 8 shared expert
EPS = 1e-6

HEADER = r"""
// x[0..VPT) for a 4-bit dot product, pre-scaled as in MLX's qmv (load_vector); returns the sum of x
template <int VPT>
inline float fm_load_x4(const device bfloat16_t* x, thread float* xt) {
  float sum = 0;
  for (int i = 0; i < VPT; i += 4) {
    sum += float(x[i]) + float(x[i + 1]) + float(x[i + 2]) + float(x[i + 3]);
    xt[i] = x[i];
    xt[i + 1] = x[i + 1] / 16.0f;
    xt[i + 2] = x[i + 2] / 256.0f;
    xt[i + 3] = x[i + 3] / 4096.0f;
  }
  return sum;
}

// 4-bit affine dot product of VPT packed weights with pre-scaled x (MLX's qdot)
template <int VPT>
inline float fm_qdot4(const device uint8_t* w, const thread float* xt, float scale, float bias, float sum) {
  float accum = 0;
  const device uint16_t* ws = (const device uint16_t*)w;
  for (int i = 0; i < (VPT / 4); i++) {
    accum += (xt[4 * i] * (ws[i] & 0x000f) + xt[4 * i + 1] * (ws[i] & 0x00f0) +
              xt[4 * i + 2] * (ws[i] & 0x0f00) + xt[4 * i + 3] * (ws[i] & 0xf000));
  }
  return scale * accum + sum * bias;
}

// 8-bit affine dot product (MLX's qdot for 8 bits)
template <int VPT>
inline float fm_qdot8(const device uint8_t* w, const thread float* xt, float scale, float bias, float sum) {
  float accum = 0;
  for (int i = 0; i < VPT; i++) {
    accum += xt[i] * w[i];
  }
  return scale * accum + sum * bias;
}

// MLX's sigmoid for bf16
inline bfloat16_t fm_sigmoid(bfloat16_t x) {
  auto y = 1 / (1 + metal::precise::exp(metal::abs(x)));
  return (x < 0) ? y : 1 - y;
}

// mlx-lm's swiglu(gate, up) = silu(gate) * up with bf16 rounding after every op
inline bfloat16_t fm_swiglu(bfloat16_t g, bfloat16_t u) {
  bfloat16_t s = fm_sigmoid(g);
  bfloat16_t a = g * s;
  return a * u;
}

// softmax (MLX's softmax_single_row, precise, 64 threads x 4 values) over the 256 router logits, rounded to bf16,
// then the top-8 in MLX's argpartition order. All 64 threads of the threadgroup call it (3 barriers).
// sel_key[k], k = 0..7 ascending: (bf16 bits of the gate << 8) | expert index. The cross-simdgroup max and sum use
// simd_max / simd_sum over {partial 0, partial 1, identity...} as MLX's softmax does; the top-8 is found per
// simdgroup with simd_max, then the two sorted lists are merged.
inline void fm_select(const device bfloat16_t* logits, uint lid, threadgroup float* tg_f, threadgroup uint* tg_k,
                      thread uint* sel_key) {
  uint lane = lid % 32, sg = lid / 32;
  float ld[4];
  for (int i = 0; i < 4; i++) ld[i] = float(logits[lid * 4 + i]);
  float maxval = Limits<float>::finite_min;
  for (int i = 0; i < 4; i++) maxval = (maxval < ld[i]) ? ld[i] : maxval;
  maxval = simd_max(maxval);
  if (lane == 0) tg_f[sg] = maxval;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  maxval = simd_max(lane < 2 ? tg_f[lane] : Limits<float>::min);
  float normalizer = 0;
  for (int i = 0; i < 4; i++) { float e = metal::fast::exp(ld[i] - maxval); ld[i] = e; normalizer += e; }
  normalizer = simd_sum(normalizer);
  if (lane == 0) tg_f[2 + sg] = normalizer;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  normalizer = simd_sum(lane < 2 ? tg_f[2 + lane] : 0.0f);
  normalizer = 1 / normalizer;
  // key + 1, so that 0 marks a taken entry; gates are >= +0, so their bf16 bits order like the values
  uint key[4];
  for (int i = 0; i < 4; i++) {
    bfloat16_t g = static_cast<bfloat16_t>(ld[i] * normalizer);
    key[i] = ((uint(as_type<ushort>(g)) << 8) | (lid * 4 + i)) + 1u;
  }
  for (int r = 0; r < 8; r++) {
    uint m = simd_max(max(max(key[0], key[1]), max(key[2], key[3])));
    for (int i = 0; i < 4; i++) key[i] = (key[i] == m) ? 0u : key[i];
    if (lane == 0) tg_k[sg * 8 + r] = m;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  uint a = 0, b = 0;
  for (int r = 0; r < 8; r++) {
    uint ka = tg_k[a], kb = tg_k[8 + b];
    bool take_a = ka > kb;
    sel_key[7 - r] = (take_a ? ka : kb) - 1u;
    a += take_a ? 1u : 0u;
    b += take_a ? 0u : 1u;
  }
}

// MLX's rms_norm (rms_single_row: 4 values x 512 threads for 2048) reproduced by a 64-thread threadgroup: lane l of
// simdgroup s plays the virtual simdgroups 8 s .. 8 s + 7. Returns 1 / rms.
inline float fm_rms_inv(const device bfloat16_t* h, uint lid, threadgroup float* part) {
  uint lane = lid % 32, sg = lid / 32;
  for (int j = 0; j < 8; j++) {
    uint vt = (sg * 8 + j) * 32 + lane;
    float acc = 0;
    for (int i = 0; i < 4; i++) { float xi = h[vt * 4 + i]; acc += xi * xi; }
    acc = simd_sum(acc);
    if (lane == 0) part[sg * 8 + j] = acc;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  float tot = simd_sum(lane < 16 ? part[lane] : 0.0f);
  return metal::precise::rsqrt(tot / uint(2048) + 1e-06f);
}

// renormalised top-8 scores in slot order: t = s0 + s1 + ... + s7 (bf16, left to right), score_k = s_k / t
inline void fm_scores(const thread uint* sel_key, thread bfloat16_t* score) {
  bfloat16_t s[8];
  for (int k = 0; k < 8; k++) s[k] = as_type<bfloat16_t>(ushort(sel_key[k] >> 8));
  bfloat16_t t = s[0];
  for (int k = 1; k < 8; k++) t = s[k] + t;
  for (int k = 0; k < 8; k++) score[k] = s[k] / t;
}
"""

# K1: RMSNorm + 8-bit router (256 rows) + 8-bit shared-expert gate (1 row). Every threadgroup recomputes 1/rms of its
# row; threadgroups 0..31 also write their 64-value slice of xn = rms_norm(h) for K2. Logits: 257 per row (256 router
# logits, then the shared-expert gate logit).
K1_SRC = r"""
  uint row = threadgroup_position_in_grid.y;
  uint tg = threadgroup_position_in_grid.x;
  uint lid = thread_position_in_threadgroup.x;
  uint sg = simdgroup_index_in_threadgroup;
  uint lane = thread_index_in_simdgroup;
  const device bfloat16_t* h = h_all + row * 2048;
  device bfloat16_t* logits = logits_all + row * 257;
  device bfloat16_t* xn = xn_all + row * 2048;
  threadgroup float part[16];
  float inv = fm_rms_inv(h, lid, part);
  if (tg < 32) {
    uint i = tg * 64 + lid;
    xn[i] = nw[i] * static_cast<bfloat16_t>(h[i] * inv);
    uint row0 = tg * 8 + sg * 4;
    const device uint8_t* wb = (const device uint8_t*)rw + row0 * 2048 + lane * 8;
    const device bfloat16_t* sp = rs + row0 * 32 + lane / 8;
    const device bfloat16_t* bp = rb + row0 * 32 + lane / 8;
    uint xo = lane * 8;
    float res[4] = {0, 0, 0, 0};
    float xt[8];
    for (int k = 0; k < 2048; k += 256) {
      float sum = 0;
      for (int j = 0; j < 8; j++) {
        bfloat16_t v = nw[xo + j] * static_cast<bfloat16_t>(h[xo + j] * inv);
        sum += v;
        xt[j] = v;
      }
      for (int r = 0; r < 4; r++) {
        res[r] += fm_qdot8<8>(wb + r * 2048, xt, float(sp[r * 32]), float(bp[r * 32]), sum);
      }
      wb += 256; sp += 4; bp += 4; xo += 256;
    }
    for (int r = 0; r < 4; r++) {
      res[r] = simd_sum(res[r]);
    }
    if (lane == 0) {
      for (int r = 0; r < 4; r++) logits[row0 + r] = static_cast<bfloat16_t>(res[r]);
    }
  } else if (sg == 0) {
    const device uint8_t* wb = (const device uint8_t*)gw + lane * 8;
    const device bfloat16_t* sp = gs + lane / 8;
    const device bfloat16_t* bp = gb + lane / 8;
    uint xo = lane * 8;
    float res = 0;
    float xt[8];
    for (int k = 0; k < 2048; k += 256) {
      float sum = 0;
      for (int j = 0; j < 8; j++) {
        bfloat16_t v = nw[xo + j] * static_cast<bfloat16_t>(h[xo + j] * inv);
        sum += v;
        xt[j] = v;
      }
      res += fm_qdot8<8>(wb, xt, float(sp[0]), float(bp[0]), sum);
      wb += 256; sp += 4; bp += 4; xo += 256;
    }
    res = simd_sum(res);
    if (lane == 0) logits[256] = static_cast<bfloat16_t>(res);
  }
"""

# K2: 64 threadgroups per slot, 8 output rows each (2 simdgroups x 4). Threadgroups of the routed slots first run the
# selection from the row's logits (so no separate selection dispatch is needed); threadgroup 0 of each row also
# writes the row's expert indices, its 8 scores and sigmoid(shared-expert gate) for K3.
K2_SRC = r"""
  uint row = threadgroup_position_in_grid.y;
  uint tg = threadgroup_position_in_grid.x;
  uint lid = thread_position_in_threadgroup.x;
  uint sg = simdgroup_index_in_threadgroup;
  uint lane = thread_index_in_simdgroup;
  const device bfloat16_t* x = xn_all + row * 2048;
  const device bfloat16_t* logits = logits_all + row * 257;
  device bfloat16_t* act = act_all + row * (9 * 512);
  threadgroup float tg_f[4];
  threadgroup uint tg_k[16];
  uint slot = tg / 64;
  uint row0 = (tg % 64) * 8 + sg * 4;
  // slot 8: the shared expert
  const device uint32_t* wg = sgw;
  const device uint32_t* wu = suw;
  const device bfloat16_t* sgp = sgs;
  const device bfloat16_t* bgp = sgb;
  const device bfloat16_t* sup = sus;
  const device bfloat16_t* bup = sub;
  if (slot < 8) {
    uint sel_key[8];
    fm_select(logits, lid, tg_f, tg_k, sel_key);
    uint e = sel_key[slot] & 0xffu;
    if (tg == 0 && lid == 0) {
      bfloat16_t score[8];
      fm_scores(sel_key, score);
      for (int k = 0; k < 8; k++) {
        sel_idx_all[row * 8 + k] = sel_key[k] & 0xffu;
        sel_score_all[row * 9 + k] = score[k];
      }
      sel_score_all[row * 9 + 8] = fm_sigmoid(logits[256]);
    }
    wg = gw + e * (512 * 256); sgp = gs + e * (512 * 32); bgp = gb + e * (512 * 32);
    wu = uw + e * (512 * 256); sup = us + e * (512 * 32); bup = ub + e * (512 * 32);
  }
  const device uint8_t* wgb = (const device uint8_t*)wg + row0 * 1024 + lane * 8;
  const device uint8_t* wub = (const device uint8_t*)wu + row0 * 1024 + lane * 8;
  sgp += row0 * 32 + lane / 4; bgp += row0 * 32 + lane / 4;
  sup += row0 * 32 + lane / 4; bup += row0 * 32 + lane / 4;
  const device bfloat16_t* xp = x + lane * 16;
  float rg[4] = {0, 0, 0, 0};
  float ru[4] = {0, 0, 0, 0};
  float xt[16];
  for (int k = 0; k < 2048; k += 512) {
    float sum = fm_load_x4<16>(xp, xt);
    for (int r = 0; r < 4; r++) {
      rg[r] += fm_qdot4<16>(wgb + r * 1024, xt, float(sgp[r * 32]), float(bgp[r * 32]), sum);
      ru[r] += fm_qdot4<16>(wub + r * 1024, xt, float(sup[r * 32]), float(bup[r * 32]), sum);
    }
    wgb += 256; wub += 256;
    sgp += 8; bgp += 8; sup += 8; bup += 8;
    xp += 512;
  }
  for (int r = 0; r < 4; r++) {
    rg[r] = simd_sum(rg[r]);
    ru[r] = simd_sum(ru[r]);
  }
  if (lane == 0) {
    for (int r = 0; r < 4; r++) {
      act[slot * 512 + row0 + r] = fm_swiglu(static_cast<bfloat16_t>(rg[r]), static_cast<bfloat16_t>(ru[r]));
    }
  }
"""

# K3: 8 output rows per threadgroup (2 simdgroups x 4); for each output row the 8 routed products are added in slot
# order starting from +0 (MLX's column sum), then the shared-expert term and the residual.
K3_SRC = r"""
  uint row = threadgroup_position_in_grid.y;
  uint tg = threadgroup_position_in_grid.x;
  uint sg = simdgroup_index_in_threadgroup;
  uint lane = thread_index_in_simdgroup;
  const device bfloat16_t* act = act_all + row * (9 * 512);
  const device uint32_t* sel_idx = sel_idx_all + row * 8;
  const device bfloat16_t* sel_score = sel_score_all + row * 9;
  const device bfloat16_t* res = h_all + row * 2048;
  device bfloat16_t* out = out_all + row * 2048;
  uint row0 = tg * 8 + sg * 4;
  float xt[16];
  bfloat16_t acc[4];
  for (int r = 0; r < 4; r++) acc[r] = static_cast<bfloat16_t>(0.0f);
  for (int s = 0; s < 8; s++) {
    uint e = sel_idx[s];
    bfloat16_t score = sel_score[s];
    const device uint8_t* wb = (const device uint8_t*)(dw + e * (2048 * 64)) + row0 * 256 + lane * 8;
    const device bfloat16_t* sp = ds + e * (2048 * 8) + row0 * 8 + lane / 4;
    const device bfloat16_t* bp = db + e * (2048 * 8) + row0 * 8 + lane / 4;
    float sum = fm_load_x4<16>(act + s * 512 + lane * 16, xt);
    for (int r = 0; r < 4; r++) {
      float d = fm_qdot4<16>(wb + r * 256, xt, float(sp[r * 8]), float(bp[r * 8]), sum);
      d = simd_sum(d);
      bfloat16_t p = static_cast<bfloat16_t>(d) * score;
      acc[r] = p + acc[r];
    }
  }
  {
    const device uint8_t* wb = (const device uint8_t*)sdw + row0 * 256 + lane * 8;
    const device bfloat16_t* sp = sds + row0 * 8 + lane / 4;
    const device bfloat16_t* bp = sdb + row0 * 8 + lane / 4;
    float sum = fm_load_x4<16>(act + 8 * 512 + lane * 16, xt);
    bfloat16_t sgate = sel_score[8];
    for (int r = 0; r < 4; r++) {
      float d = fm_qdot4<16>(wb + r * 256, xt, float(sp[r * 8]), float(bp[r * 8]), sum);
      d = simd_sum(d);
      bfloat16_t t = sgate * static_cast<bfloat16_t>(d);
      bfloat16_t y = acc[r] + t;
      acc[r] = res[row0 + r] + y;
    }
  }
  if (lane == 0) {
    for (int r = 0; r < 4; r++) out[row0 + r] = acc[r];
  }
"""

_K = {}


def _kernels():
    if not _K:
        _K["norm_router"] = mx.fast.metal_kernel(
            name="qwen_moe_norm_router", input_names=["h_all", "nw", "rw", "rs", "rb", "gw", "gs", "gb"],
            output_names=["logits_all", "xn_all"], source=K1_SRC, header=HEADER)
        _K["gate_up"] = mx.fast.metal_kernel(
            name="qwen_moe_gate_up", input_names=["xn_all", "logits_all", "gw", "gs", "gb", "uw", "us", "ub",
                                                  "sgw", "sgs", "sgb", "suw", "sus", "sub"],
            output_names=["act_all", "sel_idx_all", "sel_score_all"], source=K2_SRC, header=HEADER)
        _K["down"] = mx.fast.metal_kernel(
            name="qwen_moe_down", input_names=["act_all", "sel_idx_all", "sel_score_all", "dw", "ds", "db",
                                               "sdw", "sds", "sdb", "h_all"],
            output_names=["out_all"], source=K3_SRC, header=HEADER)
    return _K


def _check(cond, msg):
    if not cond:
        raise ValueError(msg)


def _quantized(lin, name, bits, out_dims, in_dims, experts=None):
    """(weight, scales, biases) of an MLX affine-quantized linear layer after checking it matches the kernels"""
    lead = () if experts is None else (experts,)
    w_shape = lead + (out_dims, in_dims * bits // 32)
    g_shape = lead + (out_dims, in_dims // GROUP)
    for a in ("weight", "scales", "biases", "bits", "group_size"):
        _check(hasattr(lin, a) and getattr(lin, a) is not None,
               f"{name}: not an affine-quantized layer (no {a!r}); the fused kernels need MLX affine quantization")
    mode = getattr(lin, "mode", "affine")
    w, s, b = lin.weight, lin.scales, lin.biases
    _check(lin.bits == bits and lin.group_size == GROUP and mode == "affine",
           f"{name}: {lin.bits}-bit, group size {lin.group_size}, mode {mode!r}; the fused kernels need {bits}-bit "
           f"affine quantization with group size {GROUP}")
    _check("bias" not in lin and getattr(lin, "global_scale", None) is None,
           f"{name}: has a bias or a global scale; the fused kernels support neither")
    _check(w.dtype == mx.uint32 and tuple(w.shape) == w_shape,
           f"{name}: weight {tuple(w.shape)} {w.dtype}, expected {w_shape} uint32")
    _check(s.dtype == mx.bfloat16 and b.dtype == mx.bfloat16 and tuple(s.shape) == g_shape
           and tuple(b.shape) == g_shape,
           f"{name}: scales {tuple(s.shape)} {s.dtype} / biases {tuple(b.shape)} {b.dtype}, expected {g_shape} bf16")
    return (w, s, b)


def check_norm(norm):
    """raise ValueError unless `norm` is an RMSNorm over 2048 values with a bf16 weight and eps 1e-6"""
    _check(isinstance(norm, nn.RMSNorm), f"post-attention norm is {type(norm).__name__}, expected RMSNorm")
    _check(norm.weight.dtype == mx.bfloat16 and tuple(norm.weight.shape) == (HID,),
           f"post-attention norm weight {tuple(norm.weight.shape)} {norm.weight.dtype}, expected ({HID},) bf16")
    _check(abs(norm.eps - EPS) < 1e-12, f"post-attention norm eps {norm.eps}, expected {EPS}")


class MoEWeights:
    """References (no copies) to one SparseMoE's quantized tensors, in the order the kernels take them.
    Raises ValueError, naming the first difference, if the layer does not match the shapes and quantization the
    kernels are written for. Build it again after replacing any of the layer's weight arrays."""

    def __init__(self, moe):
        for a in ("gate", "switch_mlp", "shared_expert", "shared_expert_gate", "top_k"):
            _check(hasattr(moe, a), f"MoE layer {type(moe).__name__} has no {a!r}; expected a Qwen3.6 SparseMoE")
        _check(moe.top_k == TOPK, f"top_k {moe.top_k}, the fused kernels need {TOPK}")
        _check(getattr(moe, "norm_topk_prob", False) is True,
               "norm_topk_prob is not True; the fused kernels always renormalise the top-8 scores")
        _check(getattr(moe, "num_experts", N_EXP) == N_EXP, f"{moe.num_experts} experts, expected {N_EXP}")
        sm, se = moe.switch_mlp, moe.shared_expert
        _check(type(getattr(sm, "activation", None)).__name__ == "SwiGLU",
               "routed experts do not use SwiGLU; the fused kernels compute silu(gate) * up")
        self.router = _quantized(moe.gate, "mlp.gate", 8, N_EXP, HID)
        self.sgate = _quantized(moe.shared_expert_gate, "mlp.shared_expert_gate", 8, 1, HID)
        self.gate = _quantized(sm.gate_proj, "mlp.switch_mlp.gate_proj", 4, INTER, HID, N_EXP)
        self.up = _quantized(sm.up_proj, "mlp.switch_mlp.up_proj", 4, INTER, HID, N_EXP)
        self.down = _quantized(sm.down_proj, "mlp.switch_mlp.down_proj", 4, HID, INTER, N_EXP)
        self.sh_gate = _quantized(se.gate_proj, "mlp.shared_expert.gate_proj", 4, INTER, HID)
        self.sh_up = _quantized(se.up_proj, "mlp.shared_expert.up_proj", 4, INTER, HID)
        self.sh_down = _quantized(se.down_proj, "mlp.shared_expert.down_proj", 4, HID, INTER)


def fused_block(w: MoEWeights, h: mx.array, norm_weight: mx.array) -> mx.array:
    """h + SparseMoE(rms_norm(h, norm_weight, 1e-6)) for every row of h, in 3 dispatches.

    h            bf16, shape (..., 2048); R = h.size // 2048 independent rows (the residual stream after the mixer).
    w            MoEWeights(layer.mlp) of the block.
    norm_weight  the block's post_attention_layernorm.weight (bf16, 2048; see check_norm).
    returns      bf16 array of h's shape; row r is bit-identical to the reference applied to row r alone (T = 1)."""
    if h.dtype != mx.bfloat16 or h.ndim == 0 or h.shape[-1] != HID:
        raise ValueError(f"fused_block needs bf16 input of shape (..., {HID}), got {h.shape} {h.dtype}")
    if norm_weight.dtype != mx.bfloat16 or norm_weight.shape != (HID,):
        raise ValueError(f"fused_block needs a bf16 norm weight of shape ({HID},), got {norm_weight.shape} "
                         f"{norm_weight.dtype}")
    R = h.size // HID
    if R == 0:
        return h
    K = _kernels()
    logits, xn = K["norm_router"](
        inputs=[h, norm_weight, *w.router, *w.sgate], grid=(33 * 64, R, 1), threadgroup=(64, 1, 1),
        output_shapes=[(R, N_EXP + 1), (R, HID)], output_dtypes=[mx.bfloat16, mx.bfloat16])
    act, sel_idx, sel_score = K["gate_up"](
        inputs=[xn, logits, *w.gate, *w.up, *w.sh_gate, *w.sh_up], grid=(NSLOT * 64 * 64, R, 1),
        threadgroup=(64, 1, 1), output_shapes=[(R, NSLOT, INTER), (R, TOPK), (R, NSLOT)],
        output_dtypes=[mx.bfloat16, mx.uint32, mx.bfloat16])
    return K["down"](
        inputs=[act, sel_idx, sel_score, *w.down, *w.sh_down, h], grid=((HID // 8) * 64, R, 1),
        threadgroup=(64, 1, 1), output_shapes=[h.shape], output_dtypes=[mx.bfloat16])[0]


class RowsBlock:
    """Feed-forward half of one block for any number of rows: RowsBlock(layer)(h) == fused_block(MoEWeights(
    layer.mlp), h, layer.post_attention_layernorm.weight). Raises ValueError for an unsupported layer. Build it after
    any re-pointing of the block's weight arrays, so that the kernel inputs reference the arrays the model uses."""

    def __init__(self, layer):
        check_norm(layer.post_attention_layernorm)
        self.w = MoEWeights(layer.mlp)
        self.nw = layer.post_attention_layernorm.weight

    def __call__(self, h):
        return fused_block(self.w, h, self.nw)

"""Row-invariant quantized matrix-vector product for 2-8 rows (Metal).

Why: MLX computes a quantized Linear with ONE input row through `qmv_fast`, but with 2+ rows through `qmv_wide`
(or a tiled matmul), which sums in a different order. A verify pass over [token, draft] then gives logits that differ
from plain decoding by ~1 bf16 ulp in some entries, enough to flip a near-tied greedy argmax. This kernel is MLX's
`qmv_fast` body (load_vector / qdot copied verbatim from the installed MLX headers) with an inner loop over the rows:
every row is computed with exactly the single-row arithmetic, while each weight block is read once for all rows.

  y = qmv_rows(x, w, scales, biases, group_size, bits)     x [..., L, K] with L <= 8, K % 512 == 0, N % 8 == 0
  linear_rows(layer, x)        any QuantizedLinear on 2+ rows (groups of 8; odd shapes: one MLX call per row)
  FusedRows([l1, l2, ...])     projections that share an input as ONE call (weights stacked, layers re-pointed at views)
Checked bit-for-bit against MLX 0.32.4's 1-row kernel in test_kernels.py; re-run it after any MLX upgrade.
"""
import os, re
import mlx.core as mx
import mlx.nn as nn

_HDR_PATH = os.path.join(os.path.dirname(mx.__file__), "include", "mlx", "backend", "metal", "kernels",
                         "quantized.h")


def _extract(src: str, name: str) -> str:
    """the template block that defines `name` (from its `template <` line to the matching closing brace)"""
    m = re.search(r"template <[^\n]*>\s*\n(inline [^\n]*\n)?(inline )?[^\n]*\b" + name + r"\(", src)
    if m is None:
        raise RuntimeError(f"{name} not found in {_HDR_PATH}")
    i = src.index("{", m.end())
    depth = 0
    for j in range(i, len(src)):
        depth += src[j] == "{"
        depth -= src[j] == "}"
        if depth == 0:
            return src[m.start(): j + 1] + "\n"
    raise RuntimeError("unbalanced braces")


def _header() -> str:
    src = open(os.path.normpath(_HDR_PATH)).read()
    parts = ["#define MLX_MTL_CONST static constant constexpr const\n", "MLX_MTL_CONST int SIMD_SIZE = 32;\n"]
    for name in ("get_pack_factor", "get_bytes_per_pack", "load_vector", "qdot"):
        parts.append(_extract(src, name))
    parts.append(QDOT_MULTI)
    return "".join(parts)


QDOT_MULTI = r"""
// qdot for NV vectors: the weight bits are masked and converted once, the per-vector arithmetic is qdot's
template <typename U, int values_per_thread, int bits, int NV>
inline void qdot_multi(const device uint8_t* w, thread U (*x_thread)[values_per_thread], U scale, U bias,
                       thread U* sum, thread U* result) {
  U accum[NV];
  for (int v = 0; v < NV; v++) accum[v] = 0;
  if (bits == 4) {
    const device uint16_t* ws = (const device uint16_t*)w;
    for (int i = 0; i < (values_per_thread / 4); i++) {
      U w0 = (ws[i] & 0x000f), w1 = (ws[i] & 0x00f0), w2 = (ws[i] & 0x0f00), w3 = (ws[i] & 0xf000);
      for (int v = 0; v < NV; v++) {
        accum[v] += (x_thread[v][4 * i] * w0 + x_thread[v][4 * i + 1] * w1 + x_thread[v][4 * i + 2] * w2 +
                     x_thread[v][4 * i + 3] * w3);
      }
    }
  } else if (bits == 5) {
    for (int i = 0; i < (values_per_thread / 8); i++) {
      const device uint8_t* ww = w + 5 * i * (i + 1) / 2;       // qdot advances w by 5*i at step i (cumulative)
      const int xo = 8 * i * (i + 1) / 2;                        // and x by 8*i
      U a0 = (ww[0] & 0x1f), a1 = (ww[0] & 0xe0), a2 = (ww[1] & 0x3), a3 = (ww[1] & 0x7c), a4 = (ww[1] & 0x80),
        a5 = (ww[2] & 0xf), a6 = (ww[2] & 0xf0), a7 = (ww[3] & 0x1), a8 = (ww[3] & 0x3e), a9 = (ww[3] & 0xc0),
        a10 = (ww[4] & 0x7), a11 = (ww[4] & 0xf8);
      for (int v = 0; v < NV; v++) {
        thread U* xt = x_thread[v] + xo;
        accum[v] += a0 * xt[0];
        accum[v] += a1 * xt[1];
        accum[v] += a2 * (xt[1] * 256.0f);
        accum[v] += a3 * xt[2];
        accum[v] += a4 * xt[3];
        accum[v] += a5 * (xt[3] * 256.0f);
        accum[v] += a6 * xt[4];
        accum[v] += a7 * (xt[4] * 256.0f);
        accum[v] += a8 * xt[5];
        accum[v] += a9 * xt[6];
        accum[v] += a10 * (xt[6] * 256.0f);
        accum[v] += a11 * xt[7];
      }
    }
  } else if (bits == 8) {
    for (int i = 0; i < values_per_thread; i++) {
      U wi = w[i];
      for (int v = 0; v < NV; v++) {
        accum[v] += x_thread[v][i] * wi;
      }
    }
  }
  for (int v = 0; v < NV; v++) {
    result[v] += scale * accum[v] + sum[v] * bias;
  }
}
"""

_SOURCE = r"""
  constexpr int packs_per_thread = bits <= 2 ? 1 : 2;
  constexpr int num_simdgroups = 2;
  constexpr int results_per_simdgroup = 4;
  constexpr int pack_factor = get_pack_factor<bits, 32>();
  constexpr int bytes_per_pack = get_bytes_per_pack<bits, 32>();
  constexpr int values_per_thread = pack_factor * packs_per_thread;
  constexpr int block_size = values_per_thread * SIMD_SIZE;
  constexpr int scale_step_per_thread = group_size / values_per_thread;
  typedef float U;

  const uint simd_gid = simdgroup_index_in_threadgroup;
  const uint simd_lid = thread_index_in_simdgroup;
  const uint tgx = threadgroup_position_in_grid.x;             // which group of NV rows (LT = all rows)
  const uint tgy = threadgroup_position_in_grid.y;
  const uint bz = threadgroup_position_in_grid.z;              // batch index (leading dims of x)

  const int in_vec_size = K;
  const int out_vec_size = N;
  const int in_vec_size_w = in_vec_size * bytes_per_pack / pack_factor;
  const int in_vec_size_g = in_vec_size / group_size;
  const int out_row = tgy * (num_simdgroups * results_per_simdgroup) + simd_gid * results_per_simdgroup;

  const device uint8_t* ws = (const device uint8_t*)w;
  ws += out_row * in_vec_size_w + simd_lid * packs_per_thread * bytes_per_pack;
  const device T* sc = scales + out_row * in_vec_size_g + simd_lid / scale_step_per_thread;
  const device T* bi = biases + out_row * in_vec_size_g + simd_lid / scale_step_per_thread;
  const device T* xp = x + bz * (LT * in_vec_size) + tgx * (NV * in_vec_size) + simd_lid * values_per_thread;
  device T* yp = y + bz * (LT * out_vec_size) + tgx * (NV * out_vec_size) + out_row;

  thread U x_thread[NV][values_per_thread];
  thread U result[results_per_simdgroup][NV];
  for (int v = 0; v < NV; v++) {
    for (int r = 0; r < results_per_simdgroup; r++) {
      result[r][v] = 0;
    }
  }

  for (int k = 0; k < in_vec_size; k += block_size) {
    U sum[NV];
    for (int v = 0; v < NV; v++) {
      sum[v] = load_vector<T, U, values_per_thread, bits>(xp + v * in_vec_size, x_thread[v]);
    }
    for (int row = 0; row < results_per_simdgroup; row++) {
      auto wl = (const device uint8_t*)(ws + row * in_vec_size_w);
      const device T* sl = sc + row * in_vec_size_g;
      const device T* bl = bi + row * in_vec_size_g;
      U s = sl[0];
      U b = bl[0];
      if (SHARED) {
        qdot_multi<U, values_per_thread, bits, NV>(wl, x_thread, s, b, sum, result[row]);
      } else {
        for (int v = 0; v < NV; v++) {
          result[row][v] += qdot<U, values_per_thread, bits>(wl, x_thread[v], s, b, sum[v]);
        }
      }
    }
    ws += block_size * bytes_per_pack / pack_factor;
    sc += block_size / group_size;
    bi += block_size / group_size;
    xp += block_size;
  }

  for (int v = 0; v < NV; v++) {
    for (int row = 0; row < results_per_simdgroup; row++) {
      U r = simd_sum(result[row][v]);
      if (simd_lid == 0) {
        yp[v * out_vec_size + row] = static_cast<T>(r);
      }
    }
  }
"""

_kernel = None


def _get_kernel():
    global _kernel
    if _kernel is None:
        _kernel = mx.fast.metal_kernel(name="nibbler_qmv_rows", input_names=["x", "w", "scales", "biases"],
                                       output_names=["y"], source=_SOURCE, header=_header(),
                                       ensure_row_contiguous=True)
    return _kernel


# rows handled by one threadgroup (the rest of the rows go to neighbouring threadgroups, which read the same weight
# tile right after, mostly from cache). 0 = all rows in one threadgroup. Set from measurements (micro.py kernels).
ROWS_PER_TG = 0
# decode each weight once for all rows of the threadgroup (qdot_multi) instead of once per row (qdot); bit-identical
SHARED_DECODE = False


def qmv_rows(x: mx.array, w: mx.array, scales: mx.array, biases: mx.array, group_size: int, bits: int,
             rows_per_tg: int = None, shared: bool = None) -> mx.array:
    """x [..., L, K] (L = rows per batch entry, 1 <= L <= 8) @ dequant(w).T -> [..., L, N], row-for-row equal to
    mx.quantized_matmul on a single row (qmv_fast)."""
    *lead, L, K = x.shape
    N = w.shape[0]
    assert scales.dtype == x.dtype, "the kernel reads scales/biases in the input dtype"
    nb = 1
    for d in lead:
        nb *= d
    nv = rows_per_tg if rows_per_tg is not None else ROWS_PER_TG
    nv = L if (not nv or L % nv) else nv
    out = _get_kernel()(inputs=[x, w, scales, biases],
                        template=[("T", x.dtype), ("group_size", group_size), ("bits", bits), ("NV", nv), ("LT", L),
                                  ("K", K), ("N", N),
                                  ("SHARED", bool(SHARED_DECODE if shared is None else shared) and bits in (4, 5, 8))],
                        grid=(64 * (L // nv), N // 8, nb), threadgroup=(64, 1, 1),
                        output_shapes=[(*lead, L, N)], output_dtypes=[x.dtype])
    return out[0]


def eligible(layer, L: int) -> bool:
    return (isinstance(layer, nn.QuantizedLinear) and getattr(layer, "mode", "affine") == "affine"
            and 2 <= L and layer.weight.shape[0] % 8 == 0 and (layer.weight.shape[1] * 32 // layer.bits) % 512 == 0
            and "bias" not in layer)


def qmv_rows_any(x, w, scales, biases, group_size, bits):
    """qmv_rows for any row count: groups of at most 8 rows (each row's arithmetic is the 1-row kernel's anyway)"""
    L = x.shape[-2]
    if L <= 8:
        return qmv_rows(x, w, scales, biases, group_size, bits)
    return mx.concatenate([qmv_rows(x[..., i:i + 8, :], w, scales, biases, group_size, bits) for i in range(0, L, 8)],
                          axis=-2)


def linear_rows(layer, x: mx.array) -> mx.array:
    """apply a Linear / QuantizedLinear so that each row of x gets the same bits as a 1-row call"""
    L = x.shape[-2] if x.ndim >= 2 else 1
    if L == 1 or not isinstance(layer, nn.QuantizedLinear):
        return layer(x)
    if eligible(layer, L):
        return qmv_rows_any(x, layer.weight, layer.scales, layer.biases, layer.group_size, layer.bits)
    # tiny or odd shapes (e.g. a 1-output gate): one stock call per row (costs only extra launches)
    return mx.concatenate([layer(x[..., i:i + 1, :]) for i in range(L)], axis=-2)


class FusedRows:
    """Several QuantizedLinear layers that read the same input (same bits / group size) as ONE row-invariant matmul.
    Output rows are independent in qmv_fast, so stacking weights changes no bits (a 1-output gate, which MLX also
    computes with qmv_fast arithmetic, is padded to 8 rows; checked bitwise). Memory-neutral: the original layers
    are re-pointed at row views of the stacked arrays, so plain decoding reads the very same bytes."""

    def __init__(self, layers):
        bits, gs = layers[0].bits, layers[0].group_size
        assert all(isinstance(l, nn.QuantizedLinear) and l.bits == bits and l.group_size == gs and "bias" not in l
                   for l in layers)
        self.sizes = [l.weight.shape[0] for l in layers]
        pad = (-sum(self.sizes)) % 8
        parts = {n: [getattr(l, n) for l in layers] for n in ("weight", "scales", "biases")}
        if pad:
            for n in parts:
                parts[n].append(mx.zeros((pad,) + parts[n][0].shape[1:], parts[n][0].dtype))
        self.W, self.S, self.B = (mx.concatenate(parts[n], axis=0) for n in ("weight", "scales", "biases"))
        mx.eval(self.W, self.S, self.B)
        off = 0
        for l, n in zip(layers, self.sizes):
            l.weight, l.scales, l.biases = self.W[off:off + n], self.S[off:off + n], self.B[off:off + n]
            mx.eval(l.weight, l.scales, l.biases)
            off += n
        self.bits, self.gs = bits, gs
        self.K = self.W.shape[1] * 32 // bits
        self.split_at = []
        acc = 0
        for n in self.sizes[:-1]:
            acc += n
            self.split_at.append(acc)

    def __call__(self, x):
        y = qmv_rows_any(x, self.W, self.S, self.B, self.gs, self.bits)
        outs = mx.split(y, self.split_at, axis=-1) if self.split_at else [y]
        outs[-1] = outs[-1][..., : self.sizes[-1]]
        return outs

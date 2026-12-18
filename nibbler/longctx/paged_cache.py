"""Paged KV cache with training-free page-sparse attention for the 10 full-attention layers of
Qwen3.6-35B-A3B.

Nothing is ever evicted: every token's K and V stay stored (bf16, or quantized with mx.quantize, group 64, 8 / 4 / 3 / 2
bits, the packing of mlx-lm's QuantizedKVCache; keys and values may have different widths, e.g. bits=(8, 4)), in one
pre-allocated buffer per layer viewed as pages of `page` tokens. For every completed page a key summary is kept: per KV head and channel the max and the min over the page's
stored keys, laid out as [max | min] (2*D).

Decode (L == 1), policy.mode == "sparse":
  pages: [sink pages | candidates | window pages (the last one partial)]
  upper bound of q.k over a page (Quest): sum_d max(q_d*max_d, q_d*min_d) = [max | min] . [relu(q) | min(q, 0)]
    -> one matmul over the candidates' summaries per KV head; the 8 query heads of a KV head are combined (agg)
  budget: top_k pages, or ceil(budget_c * sqrt(n) / page) if larger (06a: iso-error budgets grow ~ sqrt(n))
  share: one selection per decode step, made by the first sparse layer and reused by the other layers
  selection paths (agg lse + rerank, the long path's): compile_select (default): the MLX ops as one mx.compile'd
         graph (bit-identical pages to the plain ops); fused_select (opt-in): paged_select.py's 4 Metal kernels
         (scores rounded to bf16 where the ops round them, ties to the lower page), the last of which also writes the
         attention kernel's page list
  attention: small window -> one gather of [sinks + selected + window] (bit-identical to dense when every page is
             selected); large window (> policy.big_window tokens) -> two parts in one softmax: the gathered pages and
             the window read in place (no copy)
  remap: the gathered sink + selected pages are re-rotated (RoPE is a rotation, so exactly) to the positions right
         before the window, so no query-key distance exceeds window + budget (for contexts past the trained 262,144)

Prefill (a chunk of L > 1 queries): exact causal attention over all stored tokens (dense), or, when
policy.prefill_window > 0 and the history is longer, windowed sparse prefill: the chunk attends to the last
prefill_window tokens (true positions) + sink pages + top-k pages chosen by a subsample of the chunk's queries,
re-rotated before the window when remap is on (InfLLM-style; every distance stays inside the trained range).
policy.short_rows > 1: a chunk of 2..short_rows rows instead attends like that many decode steps (row i = the 1-row
decode at its own length), without the prefill pass padded to FUSED_MIN_ROWS rows.

Batch size 1 only (one chat)."""
import functools
import math
from typing import List, Optional

import mlx.core as mx

# mx.fast.scaled_dot_product_attention runs a fused kernel for head_dim 256 only with >= 1024 query rows (measured on
# MLX 0.32.4, ); shorter prefill chunks over a long history would materialise L x kL x 16 scores.
FUSED_MIN_ROWS = 1024
PAD_ABOVE_KEYS = 8192


def qbits(t, group_size=64):
    """bit width of a quantized tuple (packed uint32, scales, biases): packed words per row * 32 / row length"""
    return t[0].shape[-1] * 32 // (t[1].shape[-1] * group_size)


def quantized_sdpa(queries, q_keys, q_values, scale, group_size=64, bits=None):
    """mlx-lm's quantized_scaled_dot_product_attention (models/base.py) without its in-place `queries *= scale`
    (which rescales the caller's array) and without masks (decode only). Same ops, same numerics. Key and value widths
    are read from the tuples (they may differ); `bits` is ignored."""
    kb, vb = qbits(q_keys, group_size), qbits(q_values, group_size)
    B, n_q_heads, L, D = queries.shape
    n_kv_heads = q_keys[0].shape[-3]
    n_repeats = n_q_heads // n_kv_heads
    queries = queries * scale
    if n_repeats > 1:
        queries = mx.reshape(queries, (B, n_kv_heads, n_repeats, L, D))
        q_keys = tuple(mx.expand_dims(x, axis=-3) for x in q_keys)
        q_values = tuple(mx.expand_dims(x, axis=-3) for x in q_values)
    scores = mx.quantized_matmul(queries, *q_keys, transpose=True, group_size=group_size, bits=kb)
    scores = mx.softmax(scores, axis=-1, precise=True)
    out = mx.quantized_matmul(scores, *q_values, transpose=False, group_size=group_size, bits=vb)
    if n_repeats > 1:
        out = mx.reshape(out, (B, n_q_heads, L, D))
    return out


def _scores(qs, qs32, K, gs, bits=None):
    """scores of the query rows against one part, float32. bf16 parts: float32 matmul; quantized parts:
    quantized_matmul (bf16 output, as in mlx-lm's quantized attention), then float32. The width is the tuple's."""
    if isinstance(K, tuple):
        return mx.quantized_matmul(qs, *(mx.expand_dims(x, -3) for x in K), transpose=True, group_size=gs,
                                   bits=qbits(K, gs)).astype(mx.float32)
    return qs32 @ mx.expand_dims(K, -3).astype(mx.float32).swapaxes(-1, -2)


def _pv(p32, V, gs, bits=None):
    if isinstance(V, tuple):
        return mx.quantized_matmul(p32.astype(V[1].dtype), *(mx.expand_dims(x, -3) for x in V), transpose=False,
                                   group_size=gs, bits=qbits(V, gs)).astype(mx.float32)
    return p32 @ mx.expand_dims(V, -3).astype(mx.float32)


def attention_parts(q, parts, scale, gs=64, bits=None):
    """Softmax attention of q (1, Hq, L, D) over the union of key/value parts [(K, V), ...]; K, V are bf16
    (1, H, n, D) or quantized tuples (each at its own width; `bits` is ignored). One float32 softmax over all parts
    (scores concatenated); keys are not copied except the float32 view of bf16 parts."""
    B, Hq, L, D = q.shape
    K0 = parts[0][0]
    H = (K0[0] if isinstance(K0, tuple) else K0).shape[1]
    G = Hq // H
    qs = (q * scale).reshape(B, H, G, L, D)
    qs32 = (q.astype(mx.float32) * scale).reshape(B, H, G, L, D)
    s = [_scores(qs, qs32, K, gs, bits) for K, _ in parts]
    sizes = [x.shape[-1] for x in s]
    p = mx.softmax(mx.concatenate(s, axis=-1) if len(s) > 1 else s[0], axis=-1, precise=True)
    out, a = None, 0
    for (K, V), m in zip(parts, sizes):
        o = _pv(p[..., a:a + m], V, gs, bits)
        a += m
        out = o if out is None else out + o
    return out.reshape(B, Hq, L, D).astype(q.dtype)


def _own(x: mx.array) -> mx.array:
    """x with a buffer of its own. A slice of a larger array written over a whole buffer (zeros + full slice update)
    stays a view of that array and keeps all of it alive (measured: a 64-row slice held an 84 MB dense K); a
    multiplication always produces a new buffer for a view (views are never donated)."""
    return x * 1


def rope_rotate(x: mx.array, rope, offset) -> mx.array:
    """Rotate x's rotary dims by `offset` positions with `rope`'s frequencies only (no YaRN temperature): moves stored
    keys, which already carry it, to other positions. rope: nn.RoPE, mlx-lm's YarnRoPE, or a wrapper with .yarn."""
    r = getattr(rope, "yarn", rope)
    freqs = getattr(r, "_freqs", None)
    if freqs is not None:
        return mx.fast.rope(x, r.dims, traditional=r.traditional, base=None, scale=1.0, offset=offset, freqs=freqs)
    return mx.fast.rope(x, r.dims, traditional=r.traditional, base=r.base, scale=r.scale, offset=offset)


def rope_inv_freq(rope) -> mx.array:
    """the rotary inverse frequencies (32,) float32 of `rope` (YaRN: the scaled ones)"""
    r = getattr(rope, "yarn", rope)
    freqs = getattr(r, "_freqs", None)
    if freqs is not None:
        return 1.0 / freqs.astype(mx.float32)
    return mx.power(float(r.base), -mx.arange(0, r.dims, 2, dtype=mx.float32) / r.dims)


_YARN = {}


def yarn_rope(spec: dict):
    """mlx-lm's YarnRoPE for a session spec {"factor", "original_max", "dims", "base", "traditional"} (one object per
    spec): Qwen's recipe, rope_type yarn on the rotary dims, beta_fast 32, beta_slow 1, temperature
    0.1 * ln(factor) + 1 on the rotary dims of queries and keys."""
    key = tuple(sorted(spec.items()))
    if key not in _YARN:
        from mlx_lm.models.rope_utils import YarnRoPE
        f, om = float(spec["factor"]), int(spec["original_max"])
        _YARN[key] = YarnRoPE(int(spec["dims"]), traditional=bool(spec["traditional"]), max_position_embeddings=int(om * f),
                              base=float(spec["base"]), scaling_factor=f, original_max_position_embeddings=om)
    return _YARN[key]


class SparsePolicy:
    """Attention policy shared by all PagedKVCache layers of one model (switchable at run time)."""

    def __init__(self, mode: str = "sparse", top_k: int = 32, sink_pages: int = 1, window_pages: int = 8,
                 agg: str = "max", dense_layers=(), qattn: str = "qmm", gather: str = "take",
                 budget_c: float = 0.0, share: bool = False, remap: bool = False, big_window: int = 4096,
                 prefill_window: int = 0, prefill_top_k: int = 0, prefill_rep: int = 64, prefill_remap: bool = True,
                 dense_below: int = 0, kernel: bool = False, kernel_chunk: int = 128, kernel_version: int = 2,
                 rerank: int = 0, score: str = "quest", qtop: int = 0, exact_dense: bool = True,
                 share_from: int = -1, prefill_rerank: int = 0, verify_rows: int = 0, verify_select: str = "first",
                 short_rows: int = 0, fused_select: bool = False, compile_select: bool = True,
                 kernel_cpt: int = 1, select_f32: bool = False):
        self.mode = mode                  # "sparse" | "dense"
        self.top_k = top_k                # selected candidate pages per KV head (minimum when budget_c > 0)
        self.sink_pages = sink_pages      # first pages, always attended
        self.window_pages = max(1, window_pages)  # last pages (incl. the partial one), always attended
        self.agg = agg                    # how the 8 query heads of a KV head rank pages: "max" | "lse" | "sum"
        self.dense_layers = set(dense_layers)  # model layer indices that always decode densely
        self.qattn = qattn                # quantized storage: "qmm" (mlx-lm's quantized SDPA) | "dequant" (+ fused SDPA)
        self.gather = gather              # "take" (flat rows) | "along" (take_along_axis)
        self.budget_c = budget_c          # > 0: top_k = max(top_k, ceil(budget_c * sqrt(n) / page))
        self.share = share                # one page selection per decode step for all sparse layers
        self.remap = remap                # re-rotate gathered far pages to just before the window
        self.big_window = big_window      # window tokens above which the window is read in place (two-part softmax)
        self.prefill_window = prefill_window  # > 0: windowed sparse prefill once the history exceeds it
        self.prefill_top_k = prefill_top_k    # pages per KV head in windowed prefill (0: the decode budget)
        self.prefill_rep = prefill_rep        # every prefill_rep-th query row (+ the last) ranks pages in prefill
        self.prefill_remap = prefill_remap    # windowed prefill: re-rotate the far pages to just before the window
        self.dense_below = dense_below    # contexts up to this many tokens decode densely (cheap there)
        self.kernel = kernel              # quantized store: fused Metal decode kernel (paged_kernel.py)
        self.kernel_chunk = kernel_chunk  # tokens per simdgroup in kernel v1 (v2 always uses 32)
        self.kernel_version = kernel_version  # 1: per-token online softmax; 2: chunk softmax, lanes in parallel
        self.rerank = rerank              # > 0: Quest picks rerank * k candidates, exact scores pick the k
        self.score = score                # page score from the summaries: "quest" (upper bound) | "mid" (q . (max+min)/2)
        self.qtop = qtop                  # > 0: only each query row's qtop largest-|q| dims enter the page score
        self.exact_dense = exact_dense    # dense decode uses the exact copies (False: mlx-lm's quantized SDPA on the store)
        self.share_from = share_from      # >= 0: this model layer selects pages and publishes them; the other layers reuse
        #                                   the latest published selection while the candidate range is unchanged
        self.prefill_rerank = prefill_rerank  # windowed prefill's rerank factor (0: rerank, as decode)
        self.verify_rows = verify_rows    # > 1: a forward of 2..verify_rows tokens is a speculative verify (attend_rows)
        # attend_rows' shared pages: "first" = row 0's selection at row 0's length (= plain decode at that position;
        # depends only on the committed prefix, so speculative sampling stays exact); "all" = ranked with every row
        self.verify_select = verify_select
        self.short_rows = short_rows      # > 1: a chunk of 2..short_rows rows (L <= 8 advised) attends like that many
        #                                   1-row decode steps (each row its own selection at its own length), not
        #                                   a prefill pass padded to FUSED_MIN_ROWS rows
        self.fused_select = fused_select  # decode page selection (agg lse, Quest, rerank) by the fused Metal kernels of
        #                                   paged_select.py: float32 scores, ties to the lower page, 3 dispatches
        self.compile_select = compile_select  # the MLX-op selection as one mx.compile'd graph (bit-identical to the ops)
        self.select_f32 = select_f32      # fused_select: float32 page scores (default: bf16-rounded where the ops round)
        self.kernel_cpt = kernel_cpt      # > 1: the fused attention kernels walk kernel_cpt 32-token sub-chunks per
        #                                   threadgroup (online softmax), kernel_cpt x fewer partials to combine
        self._pub = None                  # ((s, c1), page indices) published by layer share_from
        self._shared = None               # (offset, page indices) of the current decode step when share is on

    def k_pages(self, n: int, page: int) -> int:
        if self.budget_c > 0:
            return max(self.top_k, math.ceil(self.budget_c * math.sqrt(n) / page))
        return self.top_k

    def describe(self) -> str:
        if self.mode == "dense":
            s = "dense"
        else:
            d = f",dense_layers={sorted(self.dense_layers)}" if self.dense_layers else ""
            d += f",dense_below={self.dense_below}" if self.dense_below else ""
            d += ",kernel" if self.kernel else ""
            d += f",rerank={self.rerank}" if self.rerank else ""
            d += f",score={self.score}" if self.score != "quest" else ""
            d += f",qtop={self.qtop}" if self.qtop else ""
            d += f",share_from={self.share_from}" if self.share_from >= 0 else ""
            d += f",short_rows={self.short_rows}" if self.short_rows > 1 else ""
            d += (",fused_select" + (":f32" if self.select_f32 else "")) if self.fused_select else ""
            d += ",compile_select" if self.compile_select else ""
            d += f",kernel_cpt={self.kernel_cpt}" if self.kernel_cpt > 1 else ""
            b = f",budget_c={self.budget_c}" if self.budget_c else ""
            s = (f"sparse(top_k={self.top_k}{b},sink={self.sink_pages},window={self.window_pages},agg={self.agg},"
                 f"qattn={self.qattn},share={self.share},remap={self.remap}{d})")
        if self.prefill_window:
            s += f"+prefill(window={self.prefill_window},top_k={self.prefill_top_k or 'decode'},remap={self.prefill_remap})"
        return s


class PagedKVCache:
    step_tokens = 16384                   # growth step when no capacity was given

    def __init__(self, policy: Optional[SparsePolicy] = None, layer_idx: int = -1, page: int = 64,
                 bits=None, group_size: int = 64, capacity: int = 0, exact: int = 0,
                 exact_slack: int = 2048, yarn: Optional[dict] = None):
        """bits: None / 16 (bf16), one width for keys and values (8, 4, 3, 2), or a (key, value) pair such as (8, 4).
        yarn: None (the model's own RoPE), or a per-session YaRN spec {"factor", "original_max", "dims", "base",
        "traditional"}: the patched attention then rotates this session's queries and keys with it (patch.py)."""
        self.policy = policy or SparsePolicy()
        self.layer_idx = layer_idx
        self.page = page
        kb, vb = tuple(bits) if isinstance(bits, (tuple, list)) else (bits, bits)
        kb, vb = (None if b in (None, 16) else int(b) for b in (kb, vb))
        if (kb is None) != (vb is None):
            raise ValueError(f"bits={bits}: keys and values are both quantized or both bf16")
        self.k_bits, self.v_bits = kb, vb
        self.bits = None if kb is None else (kb if kb == vb else (kb, vb))      # int when both widths are equal
        self.group_size = group_size
        self.capacity_hint = capacity
        self.offset = 0
        self.cap = 0                      # allocated tokens (multiple of page)
        self.H = self.D = None
        self.dtype = None
        self.k = self.v = None            # bf16 (1, H, cap, D)   or   tuple (packed, scales, biases)
        self.summ = None                  # (1, H, cap // page, 2 * D) [max | min] of each completed page
        self.last_selected = None         # (1, H, n_sel) page indices attended in the last sparse step (debug)
        # exact (bf16) copies next to a quantized store (06b): the first page (sinks) and the last >= `exact` tokens.
        # Every token stays in the quantized store too; the exact copies are only a better-precision view.
        self.exact = int(exact) if self.bits is not None else 0
        self.exact_slack = exact_slack    # extra slots: the window buffer shifts once per ~slack appended tokens
        self.sk = self.sv = None          # bf16 (1, H, page, D)
        self.xk = self.xv = None          # bf16 (1, H, exact + slack, D) holding tokens [xbase, offset)
        self.xbase = 0
        self.yarn = dict(yarn) if yarn else None
        self._plist = None                # (c1, sp0, nw, page list) the fused selection wrote for this step's kernel

    @property
    def rope_override(self):
        """this session's YaRN rotary embedding, or None (the model's RoPE)"""
        y = getattr(self, "yarn", None)
        return yarn_rope(y) if y else None

    # ------------------------------------------------------------------ storage
    def _alloc(self, H, cap, D, dtype, bits):
        if bits is None:
            return mx.zeros((1, H, cap, D), dtype)
        return (mx.zeros((1, H, cap, D * bits // 32), mx.uint32), mx.zeros((1, H, cap, D // self.group_size), dtype),
                mx.zeros((1, H, cap, D // self.group_size), dtype))

    def _ensure(self, need: int):
        if need <= self.cap:
            return
        P = self.page
        want = max(need, self.capacity_hint)
        if self.cap:                      # growing: at least +25% or one step, so prefill does not copy O(n^2)
            want = max(want, self.cap + max(self.step_tokens, self.cap // 4))
        new_cap = -(-want // P) * P
        grow = new_cap - self.cap
        ka = self._alloc(self.H, grow, self.D, self.dtype, self.k_bits)
        va = self._alloc(self.H, grow, self.D, self.dtype, self.v_bits)
        sa = mx.zeros((1, self.H, grow // P, 2 * self.D), self.dtype)
        if self.k is None:
            self.k, self.v, self.summ = ka, va, sa
        elif self.bits is None:
            self.k = mx.concatenate([self.k, ka], axis=2)
            self.v = mx.concatenate([self.v, va], axis=2)
            self.summ = mx.concatenate([self.summ, sa], axis=2)
        else:
            self.k = tuple(mx.concatenate([a, b], axis=2) for a, b in zip(self.k, ka))
            self.v = tuple(mx.concatenate([a, b], axis=2) for a, b in zip(self.v, va))
            self.summ = mx.concatenate([self.summ, sa], axis=2)
        self.cap = new_cap

    def _write(self, s0: int, s1: int, k: mx.array, v: mx.array):
        if self.bits is None:
            self.k[..., s0:s1, :] = k
            self.v[..., s0:s1, :] = v
        else:
            for dst, src, b in ((self.k, k, self.k_bits), (self.v, v, self.v_bits)):
                qd = mx.quantize(src, group_size=self.group_size, bits=b)
                for i in range(3):
                    dst[i][..., s0:s1, :] = qd[i]

    def _deq(self, t):
        """bf16 view of a stored part (a quantized tuple carries its own width)"""
        return mx.dequantize(*t, group_size=self.group_size, bits=qbits(t, self.group_size)) if isinstance(t, tuple) else t

    def kernel_ok(self) -> bool:
        """the fused kernels read 8 / 4 / 3-bit pages (keys and values may differ) of 256-dim heads; anything else
        (e.g. toy models with 128-dim heads) takes the MLX-op path"""
        return self.k_bits in (3, 4, 8) and self.v_bits in (3, 4, 8) and self.D == 256

    def stored(self, a: int, b: int, heads=None):
        """K, V of tokens [a, b) as stored (bf16 views or quantized tuples of views)."""
        hs = slice(None) if heads is None else heads
        if self.bits is None:
            return self.k[:, hs, a:b, :], self.v[:, hs, a:b, :]
        return tuple(t[:, hs, a:b, :] for t in self.k), tuple(t[:, hs, a:b, :] for t in self.v)

    def parts(self, a: int, b: int, heads=None):
        """[(K, V), ...] covering tokens [a, b) in order, each bf16 (exact copies) or quantized (the store); the exact
        sinks and the exact window are used where they cover the range."""
        if not self.exact:
            return [self.stored(a, b, heads)]
        hs = slice(None) if heads is None else heads
        out, t = [], a
        S = self.page if self.sk is not None else 0
        if t < min(b, S):
            e = min(b, S)
            out.append((self.sk[:, hs, t:e, :], self.sv[:, hs, t:e, :])); t = e
        if t < b and t < self.xbase:
            e = min(b, self.xbase)
            out.append(self.stored(t, e, heads)); t = e
        if t < b:
            x0 = self.xbase
            out.append((self.xk[:, hs, t - x0:b - x0, :], self.xv[:, hs, t - x0:b - x0, :]))
        return out

    def dense_kv(self, a: int, b: int, heads=None):
        """bf16 keys and values of tokens [a, b) (exact copies where kept, else dequantized), optionally of a head slice."""
        ps = self.parts(a, b, heads)
        if len(ps) == 1:
            return self._deq(ps[0][0]), self._deq(ps[0][1])
        return (mx.concatenate([self._deq(K) for K, _ in ps], axis=2),
                mx.concatenate([self._deq(V) for _, V in ps], axis=2))

    def _exact_append(self, s0: int, s1: int, k: mx.array, v: mx.array, keep_extra: int = 0):
        P = self.page
        if s0 < P:                        # the first page, exact, kept for good
            if self.sk is None:
                self.sk = mx.zeros((1, self.H, P, self.D), self.dtype)
                self.sv = mx.zeros((1, self.H, P, self.D), self.dtype)
            m = min(s1, P) - s0
            if s0 == 0 and m == P:        # the whole page from one chunk: an own copy, not a view of the chunk's k / v
                self.sk, self.sv = _own(k[..., :P, :]), _own(v[..., :P, :])
            else:
                self.sk[..., s0:s0 + m, :] = k[..., :m, :]
                self.sv[..., s0:s0 + m, :] = v[..., :m, :]
        XC = self.exact + self.exact_slack
        if self.xk is None:
            self.xk = mx.zeros((1, self.H, XC, self.D), self.dtype)
            self.xv = mx.zeros((1, self.H, XC, self.D), self.dtype)
            self.xbase = (s0 // P) * P if s0 else 0
            if s0 > self.xbase:           # created mid-page (resume / conversion): fill the page head from the store
                K, V = self._deq(self.stored(self.xbase, s0)[0]), self._deq(self.stored(self.xbase, s0)[1])
                self.xk[..., :s0 - self.xbase, :] = K
                self.xv[..., :s0 - self.xbase, :] = V
        if s1 - self.xbase > XC:          # shift: keep the last >= exact tokens (page aligned)
            nb = max(self.xbase, ((s1 - self.exact - keep_extra) // P) * P)   # keep_extra: rows a trim may drop
            keep = max(0, s0 - nb)
            pad = mx.zeros((1, self.H, XC - keep, self.D), self.dtype)
            if keep:
                a = nb - self.xbase
                self.xk = mx.concatenate([self.xk[..., a:a + keep, :], pad], axis=2)
                self.xv = mx.concatenate([self.xv[..., a:a + keep, :], pad], axis=2)
            else:
                self.xk, self.xv = mx.zeros_like(self.xk), mx.zeros_like(self.xv)
            self.xbase = nb
        w = max(s0, self.xbase)
        self.xk[..., w - self.xbase:s1 - self.xbase, :] = k[..., w - s0:, :]
        self.xv[..., w - self.xbase:s1 - self.xbase, :] = v[..., w - s0:, :]

    def _exact_refill(self):
        """after a trim below the window buffer: rebuild it from the store (dequantized: exactness of these tokens is
        lost, their values are the store's)"""
        P, n = self.page, self.offset
        nb = (max(0, n - self.exact) // P) * P
        self.xk = mx.zeros_like(self.xk); self.xv = mx.zeros_like(self.xv)
        self.xbase = nb
        if n > nb:
            K, V = self.stored(nb, n)
            self.xk[..., :n - nb, :] = self._deq(K)
            self.xv[..., :n - nb, :] = self._deq(V)

    def _summarise(self, p0: int, p1: int):
        """[max | min] over the stored keys of pages [p0, p1)."""
        if p1 <= p0:
            return
        P = self.page
        K = self._deq(self.stored(p0 * P, p1 * P)[0])
        Kp = K.reshape(1, self.H, p1 - p0, P, self.D)
        self.summ[:, :, p0:p1, :] = mx.concatenate([Kp.max(axis=3), Kp.min(axis=3)], axis=-1)

    def append(self, k: mx.array, v: mx.array, keep_extra: int = 0):
        B, H, L, D = k.shape
        if B != 1:
            raise ValueError("PagedKVCache supports batch size 1")
        if self.H is None:
            self.H, self.D, self.dtype = H, D, k.dtype
        s0, s1 = self.offset, self.offset + L
        self._ensure(s1)
        self._write(s0, s1, k, v)
        self.offset = s1
        # summaries only for pages completed by this append: the partial page always sits in the window
        self._summarise(s0 // self.page, s1 // self.page)
        if self.exact:
            self._exact_append(s0, s1, k, v, keep_extra)

    # ------------------------------------------------------------------ page selection
    def _rank(self, qrows: mx.array, p0: int, p1: int, scale: float) -> mx.array:
        """Score candidate pages [p0, p1) for query rows qrows (1, H, R, D) (R = query heads x rows of one KV head):
        Quest upper bound per row, combined over rows by policy.agg. -> (1, H, p1 - p0)."""
        pol = self.policy
        if pol.qtop and pol.qtop < qrows.shape[-1]:      # keep each row's qtop largest-|q| dims
            a = mx.abs(qrows)
            thr = mx.sort(a, axis=-1)[..., -pol.qtop:-pol.qtop + 1]
            qrows = mx.where(a >= thr, qrows, 0)
        if pol.score == "mid":
            qq = mx.concatenate([qrows * 0.5, qrows * 0.5], axis=-1)                     # [max|min] . = q . mid
        else:
            qq = mx.concatenate([mx.maximum(qrows, 0), mx.minimum(qrows, 0)], axis=-1)   # (1, H, R, 2D)
        sc = self.summ[:, :, p0:p1, :] @ qq.swapaxes(-1, -2)                             # (1, H, n_cand, R)
        agg = self.policy.agg
        if agg == "max":
            return sc.max(axis=-1)
        if agg == "sum":
            return sc.astype(mx.float32).sum(axis=-1)
        if agg == "lse":       # per row: log of the page's softmax share of the upper bounds; best row
            z = sc.astype(mx.float32) * scale
            return (z - mx.logsumexp(z, axis=2, keepdims=True)).max(axis=-1)
        raise ValueError(agg)

    def _rerank(self, qg: mx.array, cand: mx.array, kk: int, scale: float) -> mx.array:
        """exact second stage: logits of the G query heads against every key of the candidate pages; each head's
        logits are normalised by their log-sum-exp over all candidate tokens (a sharp peak in one head counts as much
        as in any other), page score = max over heads and tokens; -> the kk best pages, sorted (1, H, kk)"""
        P, G, C = self.page, qg.shape[2], cand.shape[-1]
        Kc = self._gather(self.k, cand) if self.bits is None else tuple(self._gather(t, cand) for t in self.k)
        if isinstance(Kc, tuple):
            sc = mx.quantized_matmul(qg, *Kc, transpose=True, group_size=self.group_size, bits=self.k_bits)
        else:
            sc = qg @ Kc.swapaxes(-1, -2)
        z = sc.astype(mx.float32) * scale                                                   # (1, H, G, C*P)
        z = z - mx.logsumexp(z, axis=-1, keepdims=True)
        a = z.reshape(1, self.H, G, C, P).max(axis=(2, 4))                                  # (1, H, C)
        top = mx.argpartition(-a, kth=kk - 1, axis=-1)[..., :kk]
        return mx.sort(mx.take_along_axis(cand, top, axis=-1), axis=-1)

    def _select_compiled(self, qg: mx.array, s: int, c1: int, kk: int, rerank: bool, scale: float) -> mx.array:
        pol = self.policy
        n_cand = c1 - s
        kc = min(n_cand, pol.rerank * kk) if rerank else kk
        f = _compiled_selection(self.H, self.page, self.cap // self.page, kk, kc, s, pol.agg, pol.score, float(scale),
                                rerank, self.k_bits, self.group_size, pol.gather)
        summ_c = self.summ[:, :, s:c1, :]
        if not rerank:
            return f(summ_c, qg)
        return f(summ_c, qg, *(self.k if self.bits is not None else (self.k,)))

    def _topk(self, a: mx.array, kk: int, base: int) -> mx.array:
        n_cand = a.shape[-1]
        if kk < n_cand:
            top = mx.argpartition(-a, kth=kk - 1, axis=-1)[..., :kk]
        else:                  # the budget covers every candidate: same path, all of them
            top = mx.argpartition(-a, kth=n_cand - 1, axis=-1)
        return mx.sort(top.astype(mx.uint32), axis=-1) + base

    def _arange(self, a, b):
        return mx.broadcast_to(mx.arange(a, b, dtype=mx.uint32)[None, None], (1, self.H, b - a))

    def _fused_sel_ok(self, q: mx.array, rerank: bool) -> bool:
        pol = self.policy
        return (pol.fused_select and pol.agg == "lse" and pol.score == "quest" and not pol.qtop and self.D == 256
                and q.shape[1] == 8 * self.H and (not rerank or self.k_bits in (3, 4, 8)))

    def _kernel_layout(self, rows: bool, n_end: int):
        """the page list the fused attention kernel of this step reads, as select_pages(layout=...) takes it:
        "exact" (sink pages after the first + selected + window pages below the exact buffer), ("all", n_end) (sinks +
        selected + every window page), or None (MLX-op attention, or remap, whose deltas follow the far list)"""
        pol = self.policy
        if not pol.fused_select or pol.remap or not pol.kernel or not self.kernel_ok():
            return None
        if self.exact:
            return "exact" if (rows or self.sk is not None) else None
        return ("all", n_end)

    def _cpt(self, remap: bool) -> int:
        """sub-chunks per threadgroup of the fused attention kernels (remap: at most 2, one page per threadgroup)"""
        c = max(1, int(getattr(self.policy, "kernel_cpt", 1)))
        return min(c, 2) if remap else c

    def _take_plist(self, c1: int, sp0: int, nw: int):
        """the fused kernels' page list for this step if it has this layout (consumed), else None"""
        pl = getattr(self, "_plist", None)
        self._plist = None
        if pl is not None and pl[:3] == (c1, sp0, nw):
            return pl[3]
        return None

    def select_pages(self, q: mx.array, scale: float, n: Optional[int] = None, first: bool = False, layout=None):
        """-> (far page indices (1, H, nA) = sinks + selected candidates, sorted; first window page c1), for a query at
        length n (default: the cache's offset). first: rank with row 0 of q only (a verify block's committed row).
        layout (see _kernel_layout): when the fused kernels select, they also write that page list (kept for the
        attention call of this step, _take_plist)."""
        pol, P = self.policy, self.page
        self._plist = None
        n = self.offset if n is None else n
        n_pages = -(-n // P)
        s = min(pol.sink_pages, n_pages)
        c1 = max(s, n_pages - pol.window_pages)          # candidates: pages [s, c1); window: pages [c1, n_pages)
        n_cand = c1 - s
        parts = [self._arange(0, s)] if s else []
        if n_cand > 0:
            if pol.share and pol._shared is not None and pol._shared[0] == (n, s, c1):
                sel = pol._shared[1]
            elif (pol.share_from >= 0 and self.layer_idx != pol.share_from and pol._pub is not None
                  and pol._pub[0] == (s, c1)):
                sel = pol._pub[1]                # the late layer's latest pages (this step or the previous one)
            else:
                kk = min(pol.k_pages(n, P), n_cand)
                rr = bool(pol.rerank and kk < n_cand)
                if (q.shape[2] == 1 or first) and self._fused_sel_ok(q, rr):
                    from paged_select import fused_select      # reads row 0 of q in place
                    pl_spec = None
                    if layout == "exact":
                        pl_spec = (1 if s >= 1 else 0, max(c1 * P, self.xbase) // P - c1)
                    elif isinstance(layout, tuple) and layout[0] == "all":
                        pl_spec = (0, -(-layout[1] // P) - c1)
                    sel = fused_select(q, self.summ, self.k, self.k_bits, s, c1, kk, pol.rerank * kk if rr else kk,
                                       scale, rerank=rr, plist=pl_spec, bf16=not getattr(pol, "select_f32", False))
                    if pl_spec is not None:
                        sel, plist = sel
                        self._plist = (c1, pl_spec[0], pl_spec[1], plist)
                else:
                    qg = (q[:, :, :1, :] if first else q).reshape(1, self.H, -1, self.D)  # G heads (x R rows) per KV head
                    if pol.compile_select and pol.agg in ("lse", "max", "sum") and not pol.qtop:
                        sel = self._select_compiled(qg, s, c1, kk, rr, scale)
                    elif rr:
                        cand = self._topk(self._rank(qg, s, c1, scale), min(n_cand, pol.rerank * kk), s)
                        sel = self._rerank(qg, cand, kk, scale)
                    else:
                        sel = self._topk(self._rank(qg, s, c1, scale), kk, s)
                # a selection that other layers reuse is evaluated here: left lazy, it made MLX copy every layer's KV
                # store on each append (measured: +1x all stores of peak memory; +3.8 GB at 256K)
                if pol.share:
                    mx.eval(sel)
                    pol._shared = ((n, s, c1), sel)
                if pol.share_from >= 0 and self.layer_idx == pol.share_from:
                    mx.eval(sel)
                    pol._pub = ((s, c1), sel)
            parts.append(sel)
        far = mx.concatenate(parts, axis=-1) if len(parts) > 1 else (parts[0] if parts else None)
        return far, c1

    def _gather(self, arr: mx.array, idx: mx.array, n_valid: int = None) -> mx.array:
        """arr (1, H, cap, W) -> pages idx (1, H, n_sel) -> (1, H, n_valid, W)."""
        P, H, W = self.page, self.H, arr.shape[-1]
        n_sel = idx.shape[-1]
        cp = self.cap // P
        if self.policy.gather == "along":
            g = mx.take_along_axis(arr.reshape(H, cp, P * W), idx[0][..., None], axis=1)
        else:
            flat = (idx[0] + (mx.arange(H, dtype=mx.uint32) * cp)[:, None]).reshape(-1)
            g = mx.take(arr.reshape(H * cp, P * W), flat, axis=0)
        g = g.reshape(1, H, n_sel * P, W)
        return g[:, :, :n_valid, :] if (n_valid is not None and n_valid < n_sel * P) else g

    def _gather_kv(self, idx, n_valid=None):
        if self.bits is None:
            return self._gather(self.k, idx, n_valid), self._gather(self.v, idx, n_valid)
        return (tuple(self._gather(t, idx, n_valid) for t in self.k),
                tuple(self._gather(t, idx, n_valid) for t in self.v))

    def _remap_keys(self, K: mx.array, idx: mx.array, end: int, rope) -> mx.array:
        """K (1, H, nA, D) bf16 = the full pages idx, stored rotated at their true positions; re-rotate them to the
        contiguous positions [end - nA, end) (RoPE composes: R(d) R(p) = R(p + d))."""
        P = self.page
        nA = K.shape[2]
        new_start = (end - nA + mx.arange(idx.shape[-1], dtype=mx.int32) * P)          # per page, (nA/P,)
        delta = new_start[None, None, :] - idx.astype(mx.int32) * P                     # (1, H, nA/P) >= 0
        delta = mx.repeat(delta, P, axis=-1).reshape(-1)                                  # (H * nA,)
        x = K.reshape(self.H * nA, 1, 1, self.D)
        x = rope_rotate(x, rope, delta)
        return x.reshape(1, self.H, nA, self.D)

    def _far_deltas(self, far, end):
        """remap offsets (1, H, n_far) int32: far page j (in list order) is attended at [end - nA + j*P, ...)"""
        P = self.page
        nA = far.shape[-1] * P
        new_start = end - nA + mx.arange(far.shape[-1], dtype=mx.int32) * P
        return new_start[None, None, :] - far.astype(mx.int32) * P

    @staticmethod
    def _inv_freq(rope):
        return rope_inv_freq(rope)

    # ------------------------------------------------------------------ attention
    def attend(self, q: mx.array, k: mx.array, v: mx.array, scale: float, rope=None) -> mx.array:
        """Append k, v (already rotated) and return attention of q over the whole cache (q: (1, Hq, L, D))."""
        pol = self.policy
        L = q.shape[2]
        if 1 < L <= pol.short_rows:
            return self._short_rows(q, k, v, scale, rope)
        self.append(k, v)
        if L > 1:
            if pol.prefill_window and self.offset - L > pol.prefill_window + pol.sink_pages * self.page:
                return self._prefill_windowed(q, scale, rope)
            return self._prefill_attention(q, scale)
        return self._decode_one(q, scale, rope)

    def _decode_one(self, q: mx.array, scale: float, rope=None) -> mx.array:
        """one query row at the cache's current length (its last stored token): the decode step's attention"""
        pol = self.policy
        if pol.mode == "dense" or self.layer_idx in pol.dense_layers or self.offset <= pol.dense_below:
            return self._attend_tokens(q, scale, None)
        return self._sparse_decode(q, scale, rope)

    def _short_rows(self, q: mx.array, k: mx.array, v: mx.array, scale: float, rope=None) -> mx.array:
        """a short chunk (2..policy.short_rows rows) as that many decode steps: the rows are appended once, then row i
        attends exactly as a 1-row decode at its own length n - (L - 1 - i) would (its own page selection, the decode
        kernels), so no FUSED_MIN_ROWS-row padded prefill pass runs. The store is not written between the rows (no
        copy of it is forced)."""
        L = q.shape[2]
        self.append(k, v)
        n, outs = self.offset, []
        try:
            for i in range(L):
                self.offset = n - (L - 1 - i)
                outs.append(self._decode_one(q[:, :, i:i + 1, :], scale, rope))
        finally:
            self.offset = n
        return mx.concatenate(outs, axis=2)

    def attend_rows(self, q: mx.array, k: mx.array, v: mx.array, scale: float, rope=None) -> mx.array:
        """Speculative verify: append the R = q.shape[2] rows (k, v (1, H, R, D), already rotated) and return the
        attention of q (1, Hq, R, D) with row i over keys [0, offset_before + i] (causal inside the block). Decode
        policy, with ONE page selection shared by the R rows (Quest candidates and exact rerank over all rows' queries),
        so every page is read once per step. trim(R - kept) afterwards drops the rejected rows. R = 1 is exactly
        attend()'s decode step."""
        R = q.shape[2]
        if R == 1:
            return self.attend(q, k, v, scale, rope=rope)
        self.append(k, v, keep_extra=R - 1)   # a window shift keeps R - 1 more rows: >= exact tokens after any trim
        pol = self.policy
        if pol.mode == "dense" or self.layer_idx in pol.dense_layers or self.offset <= pol.dense_below:
            return self._prefill_attention(q, scale)          # exact causal attention over every stored token
        return self._sparse_rows(q, scale, rope)

    def _sparse_rows(self, q: mx.array, scale: float, rope=None) -> mx.array:
        pol, P, n = self.policy, self.page, self.offset
        R = q.shape[2]
        if pol.window_pages < 2:          # the window must hold the whole block (every row sees the rows before it)
            raise ValueError("attend_rows needs window_pages >= 2")
        if pol.verify_select == "all":
            far, c1 = self.select_pages(q, scale)
        else:                             # row 0 at its own length; the window then runs to the block's end
            G = q.shape[1] // self.H
            kern = pol.kernel and self.kernel_ok() and self.D == 256 and G == 8 and R <= 8
            far, c1 = self.select_pages(q, scale, n - R + 1, first=True,
                                        layout=self._kernel_layout(True, n) if kern else None)
        n_pages = -(-n // P)
        w0 = c1 * P
        self.last_selected = far
        G = q.shape[1] // self.H
        if pol.kernel and self.kernel_ok() and self.D == 256 and G == 8 and R <= 8:
            return self._rows_kernel(q, scale, rope, far, w0, n_pages)
        return self._rows_ops(q, scale, rope, far, w0)

    def _rows_ops(self, q, scale, rope, far, w0):
        """MLX-op path (any head shape; the reference of the fused kernel): far part shared by the rows, window part cut
        at each row's own position"""
        pol, P, n = self.policy, self.page, self.offset
        R = q.shape[2]
        s = min(pol.sink_pages, -(-n // P))
        far_parts = []
        if far is not None:
            sel = far[..., s:]
            far_parts = self.parts(0, s * P) if s else []
            if sel.shape[-1]:
                far_parts.append(self._gather_kv(sel))
            if pol.remap:                 # one bf16 block, re-rotated before the window
                KA = mx.concatenate([self._deq(K) for K, _ in far_parts], axis=2)
                VA = mx.concatenate([self._deq(V) for _, V in far_parts], axis=2)
                far_parts = [(self._remap_keys(KA, far, w0, rope), VA)]
        outs = [attention_parts(q[:, :, r:r + 1, :], far_parts + self.parts(w0, n - (R - 1 - r)), scale, self.group_size)
                for r in range(R)]
        return mx.concatenate(outs, axis=2)

    def _rows_kernel(self, q, scale, rope, far, w0, n_pages):
        from paged_kernel import paged_decode_rows
        pol, P, n = self.policy, self.page, self.offset
        bits = (self.k_bits, self.v_bits)
        remap = pol.remap and far is not None
        if not self.exact:                # one page list: far pages then the window pages (the block at its end)
            c1 = w0 // P
            idx = None if remap else self._take_plist(c1, 0, n_pages - c1)
            if idx is None:
                win = self._arange(c1, n_pages)
                idx = mx.concatenate([far, win], axis=-1) if far is not None else win
            kw = {}
            if remap:
                kw = dict(deltas=mx.concatenate([self._far_deltas(far, w0), mx.zeros(win.shape, mx.int32)], axis=-1),
                          inv_freq=self._inv_freq(rope))
            return paged_decode_rows(q, scale, self.k, self.v, idx, idx.shape[-1] * P - (n_pages * P - n), bits,
                                     causal_seg=0, cpt=self._cpt(remap), **kw)
        s = min(pol.sink_pages, -(-n // P))
        x0 = max(w0, self.xbase)
        pl = None if (remap or far is None) else self._take_plist(w0 // P, 1 if s >= 1 else 0, x0 // P - w0 // P)
        if pl is not None and pl.shape[-1]:                     # the fused selection wrote the page list
            pages, n_a, da = pl, pl.shape[-1] * P, []
        else:
            pa, da = [], []
            fd = self._far_deltas(far, w0) if remap else None
            if far is not None:
                pa.append(far[..., 1:] if s >= 1 else far)      # page 0 comes from the exact sinks
                if remap:
                    da.append(fd[..., 1:] if s >= 1 else fd)
            if x0 > w0:                                         # window pages older than the exact buffer
                pa.append(self._arange(w0 // P, x0 // P))
                da.append(mx.zeros(pa[-1].shape, mx.int32))
            keep = [i for i, p_ in enumerate(pa) if p_.shape[-1]]
            pa = [pa[i] for i in keep]
            da = [da[i] for i in keep] if remap else []
            pages = mx.concatenate(pa, axis=-1) if len(pa) > 1 else (pa[0] if pa else mx.zeros((1, self.H, 1), mx.uint32))
            n_a = sum(p_.shape[-1] for p_ in pa) * P
        ns = min(P, n) if (s >= 1 and far is not None) else 0
        kw = {}
        if remap:
            deltas = (mx.concatenate(da, axis=-1) if len(da) > 1 else da[0]) if da else mx.zeros((1, self.H, 1), mx.int32)
            kw = dict(deltas=deltas, sink_delta=w0 - far.shape[-1] * P, inv_freq=self._inv_freq(rope))
        return paged_decode_rows(q, scale, self.k, self.v, pages, n_a, bits, sinks=(self.sk, self.sv) if ns else None,
                                 ns=ns, window=(self.xk, self.xv, x0 - self.xbase, n - x0), causal_seg=2,
                                 cpt=self._cpt(remap), **kw)

    def _prefill_attention(self, q: mx.array, scale: float) -> mx.array:
        L, n = q.shape[2], self.offset
        pad = FUSED_MIN_ROWS - L if (L < FUSED_MIN_ROWS and n > PAD_ABOVE_KEYS) else 0
        if pad:      # extra query rows in front so the fused kernel runs; bottom-right causal alignment is unchanged
            q = mx.concatenate([mx.zeros((1, q.shape[1], pad, q.shape[3]), q.dtype), q], axis=2)
        if self.bits is None or n <= 262144:
            K, V = self.dense_kv(0, n)
            o = mx.fast.scaled_dot_product_attention(q, K, V, scale=scale, mask="causal")
        else:        # one KV head at a time: half the dequantized transient at very long context
            G = q.shape[1] // self.H
            outs = []
            for h in range(self.H):
                K, V = self.dense_kv(0, n, heads=slice(h, h + 1))
                outs.append(mx.fast.scaled_dot_product_attention(q[:, h * G:(h + 1) * G], K, V, scale=scale,
                                                                 mask="causal"))
                mx.eval(outs[-1])
            o = mx.concatenate(outs, axis=1)
        return o[:, :, pad:, :] if pad else o

    def _prefill_windowed(self, q: mx.array, scale: float, rope) -> mx.array:
        """Chunk [a, n) attends to: sinks + top-k far pages (ranked by a subsample of the chunk's queries; re-rotated
        to just before the window when remap is on) + every token from the window start w0 (true positions)."""
        pol, P = self.policy, self.page
        L, n = q.shape[2], self.offset
        a = n - L
        s = pol.sink_pages
        c1 = max(s, (a - pol.prefill_window) // P)       # window starts at page c1 (>= prefill_window before a)
        if c1 <= s:                                       # no far page yet: the window covers the history
            return self._prefill_attention(q, scale)
        w0 = c1 * P
        G = q.shape[1] // self.H
        rows = mx.concatenate([q[:, :, : L - 1: pol.prefill_rep, :], q[:, :, L - 1:, :]], axis=2)   # (1, Hq, R, D)
        R = rows.shape[2]
        qrows = rows.reshape(1, self.H, G * R, self.D)
        kk = min(pol.prefill_top_k or pol.k_pages(n, P), c1 - s)
        rr = pol.prefill_rerank or pol.rerank
        if rr and kk < c1 - s:                            # two stages, rows = the sampled chunk queries
            cand = self._topk(self._rank(qrows, s, c1, scale), min(c1 - s, rr * kk), s)
            sel = self._rerank(qrows, cand, kk, scale)
        else:
            sel = self._topk(self._rank(qrows, s, c1, scale), kk, s)
        far = mx.concatenate([self._arange(0, s), sel], axis=-1) if s else sel
        self.last_selected = far
        KA, VA = self._gather_kv(far)
        KA, VA = self._deq(KA), self._deq(VA)
        if self.exact and s and self.sk is not None:      # exact first page (far starts with the sink pages)
            KA = mx.concatenate([self.sk, KA[:, :, P:, :]], axis=2)
            VA = mx.concatenate([self.sv, VA[:, :, P:, :]], axis=2)
        if pol.prefill_remap:
            KA = self._remap_keys(KA, far, w0, rope)
        KB, VB = self.dense_kv(w0, n)
        pad = FUSED_MIN_ROWS - L if L < FUSED_MIN_ROWS else 0
        if pad:
            q = mx.concatenate([mx.zeros((1, q.shape[1], pad, q.shape[3]), q.dtype), q], axis=2)
        o = mx.fast.scaled_dot_product_attention(q, mx.concatenate([KA, KB], axis=2), mx.concatenate([VA, VB], axis=2),
                                                 scale=scale, mask="causal")
        return o[:, :, pad:, :] if pad else o

    def _attend_tokens(self, q, scale, sel):
        """Decode attention over all tokens (sel None) or over gathered (K, V) given as sel."""
        if sel is None and self.exact and self.policy.exact_dense:
            ps = self.parts(0, self.offset)
            if len(ps) > 1 or not isinstance(ps[0][0], tuple):
                return attention_parts(q, ps, scale, self.group_size, self.bits)
        if sel is None:
            K, V = self.stored(0, self.offset)
        else:
            K, V = sel
        if self.bits is None:
            return mx.fast.scaled_dot_product_attention(q, K, V, scale=scale, mask=None)
        if self.policy.qattn == "dequant":
            return mx.fast.scaled_dot_product_attention(q, self._deq(K), self._deq(V), scale=scale, mask=None)
        return quantized_sdpa(q, K, V, scale, group_size=self.group_size)

    def _sparse_decode(self, q: mx.array, scale: float, rope=None) -> mx.array:
        pol, P, n = self.policy, self.page, self.offset
        far, c1 = self.select_pages(q, scale, layout=self._kernel_layout(False, n))
        n_pages = -(-n // P)
        w0 = c1 * P
        if self.exact:
            return self._sparse_exact(q, scale, rope, far, w0)
        if pol.kernel and self.kernel_ok():               # fused kernel reads the pages in place
            from paged_kernel import paged_decode
            idx = None if (pol.remap and far is not None) else self._take_plist(c1, 0, n_pages - c1)
            if idx is None:
                win = self._arange(c1, n_pages)
                idx = mx.concatenate([far, win], axis=-1) if far is not None else win
            self.last_selected = idx
            kw = {}
            if pol.remap and far is not None:
                kw = dict(deltas=mx.concatenate([self._far_deltas(far, w0), mx.zeros(win.shape, mx.int32)], axis=-1),
                          inv_freq=self._inv_freq(rope))
            return paged_decode(q, scale, self.k, self.v, idx, idx.shape[-1] * P - (n_pages * P - n),
                                (self.k_bits, self.v_bits), chunk=pol.kernel_chunk, version=pol.kernel_version,
                                cpt=self._cpt(bool(kw)), **kw)
        if not pol.remap and (n - w0) <= pol.big_window:      # one gather of every attended page
            win = self._arange(c1, n_pages)
            idx = mx.concatenate([far, win], axis=-1) if far is not None else win
            self.last_selected = idx
            n_valid = idx.shape[-1] * P - (n_pages * P - n)     # the last page is the partial current page
            return self._attend_tokens(q, scale, self._gather_kv(idx, n_valid))
        # two parts in one softmax: gathered far pages + the window in place
        self.last_selected = far
        KB, VB = self.stored(w0, n)
        if far is None:
            return self._attend_tokens(q, scale, (KB, VB))
        KA, VA = self._gather_kv(far)
        if pol.remap:
            KA = self._remap_keys(self._deq(KA), far, w0, rope)
        return attention_parts(q, [(KA, VA), (KB, VB)], scale, self.group_size, self.bits)

    def _sparse_exact(self, q, scale, rope, far, w0):
        """sparse decode over a quantized store with exact sinks / window: [exact first page, quantized other sink
        pages, quantized selected pages] + window parts, one softmax (attention_parts)."""
        pol, P, n = self.policy, self.page, self.offset
        self.last_selected = far
        if pol.kernel and self.sk is not None and self.kernel_ok():
            return self._kernel_exact(q, scale, far, w0, rope)
        win = self.parts(w0, n)
        if far is None:
            return attention_parts(q, win, scale, self.group_size, self.bits)
        s = min(pol.sink_pages, -(-n // P))
        sel = far[..., s:]
        far_parts = self.parts(0, s * P) if s else []
        if sel.shape[-1]:
            far_parts.append(self._gather_kv(sel))
        if pol.remap:                     # one bf16 block, re-rotated before the window
            KA = mx.concatenate([self._deq(K) for K, _ in far_parts], axis=2)
            VA = mx.concatenate([self._deq(V) for _, V in far_parts], axis=2)
            far_parts = [(self._remap_keys(KA, far, w0, rope), VA)]
        return attention_parts(q, far_parts + win, scale, self.group_size, self.bits)

    def _kernel_exact(self, q, scale, far, w0, rope=None):
        """fused kernel over: quantized pages (sink pages after the first, selected pages, window pages below the
        exact buffer) + the exact first page + the exact window rows"""
        from paged_kernel import paged_decode
        pol, P, n = self.policy, self.page, self.offset
        s = min(pol.sink_pages, -(-n // P))
        remap = pol.remap and far is not None
        x0 = max(w0, self.xbase)
        pl = None if (remap or far is None) else self._take_plist(w0 // P, 1 if s >= 1 else 0, x0 // P - w0 // P)
        if pl is not None and pl.shape[-1]:                     # the fused selection wrote the page list
            pages, n_a, da = pl, pl.shape[-1] * P, []
        else:
            pa, da = [], []
            fd = self._far_deltas(far, w0) if remap else None
            if far is not None:
                pa.append(far[..., 1:] if s >= 1 else far)      # page 0 comes from the exact sinks
                if remap:
                    da.append(fd[..., 1:] if s >= 1 else fd)
            if x0 > w0:                                         # window pages older than the exact buffer
                pa.append(self._arange(w0 // P, x0 // P))
                da.append(mx.zeros(pa[-1].shape, mx.int32))
            keep = [i for i, p in enumerate(pa) if p.shape[-1]]
            pa = [pa[i] for i in keep]
            da = [da[i] for i in keep] if remap else []
            pages = mx.concatenate(pa, axis=-1) if len(pa) > 1 else (pa[0] if pa else mx.zeros((1, self.H, 1), mx.uint32))
            n_a = sum(p.shape[-1] for p in pa) * P
        ns = min(P, n) if (s >= 1 and far is not None) else 0
        kw = {}
        if remap:
            deltas = (mx.concatenate(da, axis=-1) if len(da) > 1 else da[0]) if da else mx.zeros((1, self.H, 1), mx.int32)
            kw = dict(deltas=deltas, sink_delta=w0 - far.shape[-1] * P, inv_freq=self._inv_freq(rope))
        return paged_decode(q, scale, self.k, self.v, pages, n_a, (self.k_bits, self.v_bits),
                            sinks=(self.sk, self.sv) if ns else None, ns=ns,
                            window=(self.xk, self.xv, x0 - self.xbase, n - x0), chunk=pol.kernel_chunk,
                            version=pol.kernel_version, cpt=self._cpt(remap), **kw)

    # ------------------------------------------------------------------ mlx-lm cache protocol
    def __deepcopy__(self, memo):
        """mlx-lm's server deep-copies cached prompts: arrays are copied (new array objects), the policy is shared
        (configuration of the model), dtype is immutable"""
        import copy
        c = PagedKVCache.__new__(PagedKVCache)
        memo[id(self)] = c
        for key, val in self.__dict__.items():
            if key in ("policy", "dtype"):
                setattr(c, key, val)
            elif isinstance(val, mx.array):
                setattr(c, key, mx.array(val))
            elif isinstance(val, tuple) and val and isinstance(val[0], mx.array):
                setattr(c, key, tuple(mx.array(x) for x in val))
            else:
                setattr(c, key, copy.deepcopy(val, memo))
        return c

    def make_mask(self, N: int, return_array: bool = False, window_size=None):
        return None                     # attend() applies causal masking itself

    def update_and_fetch(self, keys, values):
        """Dense fallback for code paths that do not know this cache (returns bf16 K, V of the whole sequence)."""
        self.append(keys, values)
        return self.dense_kv(0, self.offset)

    @property
    def state(self):
        if self.k is None:
            return []
        arrs = [self.k, self.v] if self.bits is None else [*self.k, *self.v]
        extra = [a for a in (self.sk, self.sv, self.xk, self.xv) if a is not None]
        return arrs + [self.summ] + extra

    def is_trimmable(self):
        return True

    def trim(self, n: int) -> int:
        """Drop the last n tokens. Stored data below the new offset is untouched; completed-page summaries stay valid."""
        n = min(self.offset, n)
        self.offset -= n
        self.policy._shared = None        # a shared selection belongs to one decode step
        self.policy._pub = None
        self._plist = None
        if self.exact and self.xk is not None and self.offset < self.xbase:
            self._exact_refill()
        return n

    def size(self):
        return self.offset

    def empty(self):
        return self.k is None

    @property
    def nbytes(self):
        """bytes holding the current tokens (not the reserved capacity)"""
        if self.k is None:
            return 0
        per_tok = sum(a.nbytes // a.shape[2] for a in ([self.k, self.v] if self.bits is None else [*self.k, *self.v]))
        n_pages = self.offset // self.page
        extra = sum(a.nbytes for a in (self.sk, self.sv, self.xk, self.xv) if a is not None)
        return per_tok * self.offset + n_pages * self.summ.nbytes // self.summ.shape[2] + extra

    @property
    def reserved_nbytes(self):
        return sum(a.nbytes for a in self.state) if self.k is not None else 0

    # ------------------------------------------------------------------ growth and conversion
    def grow(self, new_capacity: int, block: int = 0) -> int:
        """Reserve room for >= new_capacity tokens without re-prefill: new K, V and summary buffers, the stored tokens
        [0, offset) and their summaries copied over (block > 0: block tokens per evaluated copy), the exact copies kept.
        Stored data and every later output are unchanged. Transient: the old and the new buffers of this layer.
        Returns the capacity."""
        P = self.page
        new_cap = -(-int(new_capacity) // P) * P
        self.capacity_hint = max(self.capacity_hint, new_cap)
        if self.k is None or new_cap <= self.cap:
            return max(self.cap, new_cap) if self.k is None else self.cap
        n = self.offset
        ka = self._alloc(self.H, new_cap, self.D, self.dtype, self.k_bits)
        va = self._alloc(self.H, new_cap, self.D, self.dtype, self.v_bits)
        sa = mx.zeros((1, self.H, new_cap // P, 2 * self.D), self.dtype)
        step = block if block > 0 else max(n, 1)
        for a in range(0, n, step):
            b = min(n, a + step)
            if self.bits is None:
                ka[..., a:b, :] = self.k[..., a:b, :]
                va[..., a:b, :] = self.v[..., a:b, :]
            else:
                for dst, src in ((ka, self.k), (va, self.v)):
                    for i in range(3):
                        dst[i][..., a:b, :] = src[i][..., a:b, :]
            mx.eval(ka, va)
        np_ = n // P
        if np_:
            sa[:, :, :np_, :] = self.summ[:, :, :np_, :]
        self.k, self.v, self.summ, self.cap = ka, va, sa, new_cap
        mx.eval(self.state)
        return new_cap

    def _fill(self, src, n: int, block: int):
        """this (empty) store <- tokens [0, n) of src(a, b) -> bf16 (K, V), block tokens at a time; summaries from the
        stored keys; the exact copies (first page, last >= exact tokens, page aligned) from src as well"""
        P = self.page
        self._ensure(max(n, 1))
        for a in range(0, n, block):
            b = min(n, a + block)
            K, V = src(a, b)
            if self.bits is None:         # bf16 pages: a full-buffer write would alias the source (quantize copies)
                K, V = _own(K), _own(V)
            self._write(a, b, K, V)
            mx.eval(self.state)
        self.offset = n
        for p in range(0, n // P, 1024):
            self._summarise(p, min(n // P, p + 1024))
            mx.eval(self.summ)
        if self.exact and n:
            K, V = src(0, min(n, P))
            self.sk = mx.zeros((1, self.H, P, self.D), self.dtype); self.sv = mx.zeros((1, self.H, P, self.D), self.dtype)
            self.sk[..., :K.shape[2], :] = _own(K); self.sv[..., :V.shape[2], :] = _own(V)   # own buffers (see _own)
            XC = self.exact + self.exact_slack
            self.xbase = (max(0, n - self.exact) // P) * P
            self.xk = mx.zeros((1, self.H, XC, self.D), self.dtype); self.xv = mx.zeros((1, self.H, XC, self.D), self.dtype)
            K, V = src(self.xbase, n)
            self.xk[..., :n - self.xbase, :] = _own(K); self.xv[..., :n - self.xbase, :] = _own(V)
            mx.eval(self.state)
        return self

    @classmethod
    def from_dense(cls, keys: mx.array, values: mx.array, offset: Optional[int] = None,
                   policy: Optional[SparsePolicy] = None, layer_idx: int = -1, bits=8, exact: int = 4096,
                   capacity: int = 0, page: int = 64, group_size: int = 64, exact_slack: int = 2048, block: int = 65536,
                   yarn: Optional[dict] = None) -> "PagedKVCache":
        """A paged store of the tokens [0, offset) of dense keys / values (1, H, >= offset, D) as mlx-lm's KVCache keeps
        them (keys already rotated; bf16): pages quantized at `bits` block by block, page summaries from the stored
        keys, bf16 exact copies of the first page and of the last >= exact tokens taken from the dense arrays. No model
        call. A paged prefill of the same prompt differs only where its later tokens were computed against quantized
        past keys and values."""
        n = keys.shape[2] if offset is None else int(offset)
        c = cls(policy, layer_idx, page, bits, group_size, capacity=max(capacity, n), exact=exact,
                exact_slack=exact_slack, yarn=yarn)
        c.H, c.D, c.dtype = keys.shape[1], keys.shape[3], keys.dtype
        return c._fill(lambda a, b: (keys[..., a:b, :], values[..., a:b, :]), n, block)

    def to_bits(self, bits, capacity: int = 0, exact: int = 0, block: int = 65536) -> "PagedKVCache":
        """A copy of this cache with K, V re-stored at `bits` (None = bf16; an int, or a (key, value) pair) and
        summaries recomputed from the stored keys (+ exact copies of the first page and the last `exact` tokens taken
        from this cache: its exact copies where it keeps them, else its dequantized store)."""
        c = PagedKVCache(self.policy, self.layer_idx, self.page, bits, self.group_size, capacity or self.cap,
                         exact=exact, exact_slack=self.exact_slack, yarn=self.yarn)
        c.H, c.D, c.dtype = self.H, self.D, self.dtype
        return c._fill(self.dense_kv, self.offset, block)

    def convert(self, bits, exact: Optional[int] = None, capacity: int = 0, block: int = 65536) -> "PagedKVCache":
        """The same tokens at other key / value widths (e.g. 8 -> (8, 4) or 3) without re-prefill: a new store filled
        block by block from this one (dequantized pages; bf16 exact copies carried over), same exact window size unless
        given. The caller drops this cache afterwards (transient: both stores of one layer)."""
        return self.to_bits(bits, capacity=capacity or self.cap, exact=self.exact if exact is None else exact,
                            block=block)


@functools.lru_cache(maxsize=256)
def _compiled_selection(H: int, P: int, cp: int, kk: int, kc: int, base: int, agg: str, score: str, scale: float,
                        rerank: bool, k_bits, group_size: int, gather: str):
    """the MLX-op page selection (PagedKVCache._rank / _topk / _rerank, the same ops in the same order) as one
    mx.compile'd function of (candidate summaries, query rows[, key store]); one per budget (kk, kc), retraced by MLX
    when the candidate count changes"""
    def rank(summ_c, qg):
        if score == "mid":
            qq = mx.concatenate([qg * 0.5, qg * 0.5], axis=-1)
        else:
            qq = mx.concatenate([mx.maximum(qg, 0), mx.minimum(qg, 0)], axis=-1)
        sc = summ_c @ qq.swapaxes(-1, -2)
        if agg == "max":
            return sc.max(axis=-1)
        if agg == "sum":
            return sc.astype(mx.float32).sum(axis=-1)
        z = sc.astype(mx.float32) * scale
        return (z - mx.logsumexp(z, axis=2, keepdims=True)).max(axis=-1)

    def topk(a, k):
        n_cand = a.shape[-1]
        top = (mx.argpartition(-a, kth=k - 1, axis=-1)[..., :k] if k < n_cand
               else mx.argpartition(-a, kth=n_cand - 1, axis=-1))
        return mx.sort(top.astype(mx.uint32), axis=-1) + base

    def take_pages(arr, idx):
        W = arr.shape[-1]
        n_sel = idx.shape[-1]
        if gather == "along":
            g = mx.take_along_axis(arr.reshape(H, cp, P * W), idx[0][..., None], axis=1)
        else:
            flat = (idx[0] + (mx.arange(H, dtype=mx.uint32) * cp)[:, None]).reshape(-1)
            g = mx.take(arr.reshape(H * cp, P * W), flat, axis=0)
        return g.reshape(1, H, n_sel * P, W)

    if not rerank:
        return mx.compile(lambda summ_c, qg: topk(rank(summ_c, qg), kk))

    def select(summ_c, qg, *store):
        cand = topk(rank(summ_c, qg), kc)
        G, C = qg.shape[2], cand.shape[-1]
        if len(store) == 3:
            Kc = tuple(take_pages(t, cand) for t in store)
            sc = mx.quantized_matmul(qg, *Kc, transpose=True, group_size=group_size, bits=k_bits)
        else:
            sc = qg @ take_pages(store[0], cand).swapaxes(-1, -2)
        z = sc.astype(mx.float32) * scale
        z = z - mx.logsumexp(z, axis=-1, keepdims=True)
        a = z.reshape(1, H, G, C, P).max(axis=(2, 4))
        top = mx.argpartition(-a, kth=kk - 1, axis=-1)[..., :kk]
        return mx.sort(mx.take_along_axis(cand, top, axis=-1), axis=-1)
    return mx.compile(select)


def kv_layers(model) -> List[int]:
    return [i for i, l in enumerate(model.layers) if not l.is_linear]

"""Run-time patch of a loaded Qwen3.6-35B-A3B model (no package file is edited):

  enable(model)                   the 10 gated full-attention layers route attention through PagedKVCache.attend
                                  when their cache is a PagedKVCache (any other cache: the original code runs)
  make_cache(model, policy, ...)  [ArraysCache for the 30 Gated DeltaNet layers, PagedKVCache for the 10 global layers]
  set_yarn(model, factor)         static YaRN on the global layers' rotary embedding (for > 262,144 tokens)
  snapshot / restore              cheap rewind of a cache list to an earlier point (experiments: one prefill, many decodes)
"""
import mlx.core as mx
import mlx.nn as nn
from mlx_lm.models.cache import ArraysCache
from mlx_lm.models.rope_utils import YarnRoPE

from paged_cache import PagedKVCache, SparsePolicy

_PATCHED = {}


def _make_class(base):
    if base in _PATCHED:
        return _PATCHED[base]

    def __call__(self, x, mask=None, cache=None):
        if not isinstance(cache, PagedKVCache):
            return base.__call__(self, x, mask, cache)
        B, L, _ = x.shape            # identical to GatedAttention.__call__ up to the attention call
        q, gate = mx.split(self.q_proj(x).reshape(B, L, self.n_heads, -1), 2, axis=-1)
        gate = gate.reshape(B, L, -1)
        k, v = self.k_proj(x), self.v_proj(x)
        q = self.q_norm(q).transpose(0, 2, 1, 3)
        k = self.k_norm(k.reshape(B, L, self.n_kv, -1)).transpose(0, 2, 1, 3)
        v = v.reshape(B, L, self.n_kv, -1).transpose(0, 2, 1, 3)
        yr = cache.rope_override          # per-session YaRN (long sessions only); None: the model's RoPE, as before
        rope = self.rope if yr is None else yr
        q = rope(q, offset=cache.offset)
        k = rope(k, offset=cache.offset)
        if 1 < L <= cache.policy.verify_rows:   # speculative verify rows: one shared page selection (attend_rows)
            o = cache.attend_rows(q, k, v, self.scale, rope=rope)
        else:
            o = cache.attend(q, k, v, self.scale, rope=rope)
        return self.o_proj(o.transpose(0, 2, 1, 3).reshape(B, L, -1) * mx.sigmoid(gate))

    cls = type(base.__name__ + "Paged", (base,), {"__call__": __call__})
    _PATCHED[base] = cls
    return cls


def global_layers(model):
    return [i for i, l in enumerate(model.layers) if not l.is_linear]


def enable(model):
    for i in global_layers(model):
        attn = model.layers[i].self_attn
        if type(attn) not in _PATCHED.values():
            attn.__class__ = _make_class(type(attn))
    return model


def yarn_spec(model, factor, original_max: int = 262144):
    """per-session YaRN spec from the model's rotary embedding (None when factor <= 1)"""
    if not factor or factor <= 1:
        return None
    r = model.layers[global_layers(model)[0]].self_attn
    r = getattr(r, "_rope_orig", r.rope)
    return {"factor": float(factor), "original_max": int(original_max), "dims": int(r.dims), "base": float(r.base),
            "traditional": bool(r.traditional)}


def make_cache(model, policy: SparsePolicy = None, bits=None, page: int = 64, capacity: int = 0, group_size: int = 64,
               exact: int = 0, yarn_factor=None, original_max: int = 262144):
    """bits: None (bf16), one width (8, 4, 3, 2) or a (key, value) pair such as (8, 4).
    exact > 0 (quantized bits only): bf16 copies of the first page and of the last >= exact tokens (06b).
    yarn_factor > 1: this session's queries and keys use YaRN x factor (original_max positions) instead of the model's
    RoPE; None or <= 1: the model's RoPE (unchanged path)."""
    policy = policy or SparsePolicy()
    kw = {"exact": exact} if exact else {}
    y = yarn_spec(model, yarn_factor, original_max)
    if y:
        kw["yarn"] = y
    return [ArraysCache(size=2) if l.is_linear else
            PagedKVCache(policy, i, page=page, bits=bits, group_size=group_size, capacity=capacity, **kw)
            for i, l in enumerate(model.layers)]


def paged_from_dense(model, cache, policy: SparsePolicy = None, bits=8, exact: int = 4096, capacity: int = 0,
                     block: int = 65536, consume: bool = True):
    """A long-path cache list from a dense one (mlx-lm KVCache for the 10 attention layers, ArraysCache for the 30
    delta-rule layers; e.g. the speculative session at the 94,208-token crossing) without re-prefill: each KVCache
    becomes PagedKVCache.from_dense at `bits` (an int or a (key, value) pair), one layer at a time; the delta-rule
    states are kept as they are. consume: the dense layer's arrays are dropped right after its conversion (transient:
    one layer). Positions past 262,144 need a YaRN re-prefill instead (needs_reprefill)."""
    policy = policy or SparsePolicy()
    out = []
    for i, c in enumerate(cache):
        if isinstance(c, PagedKVCache) or c is None or isinstance(c, ArraysCache):
            out.append(c)
            continue
        n = c.offset
        if n > NATIVE:
            raise ValueError(f"layer {i}: {n} positions: past {NATIVE} the session needs a YaRN re-prefill")
        pc_ = PagedKVCache.from_dense(c.keys, c.values, n, policy, i, bits=bits, exact=exact,
                                      capacity=max(capacity, n), block=block)
        if consume:
            c.keys = c.values = None
        out.append(pc_)
    return out


def convert_widths(cache, bits, exact: int = None, capacity: int = 0, block: int = 65536):
    """In place: every PagedKVCache of the list re-stored at other widths (8/8 -> 8/4, 3/3, ...), one layer at a time
    (the old layer is dropped before the next is converted). Returns the list."""
    for i, c in enumerate(cache):
        if isinstance(c, PagedKVCache):
            cache[i] = c.convert(bits, exact=exact, capacity=capacity, block=block)
            del c
    return cache


def grow_cache(cache, new_capacity: int, block: int = 0):
    """Every PagedKVCache of the list grown to >= new_capacity tokens (one layer at a time); returns the capacity"""
    caps = [c.grow(new_capacity, block) for c in cache if isinstance(c, PagedKVCache)]
    return min(caps) if caps else 0


class _AllDimsTemp(nn.Module):
    """YaRN rotation + its temperature on all head dims (mlx-lm's YarnRoPE scales only the 64 rotary dims, so the
    192 position-free dims get no length correction; 06a ablation)."""

    def __init__(self, yarn):
        super().__init__()
        self.yarn, self.dims, self.traditional = yarn, yarn.dims, yarn.traditional

    def __call__(self, x, offset=0):
        m = self.yarn.mscale
        return mx.fast.rope(x * m, self.dims, traditional=self.traditional, base=None, scale=1.0, offset=offset,
                            freqs=self.yarn._freqs)


def set_yarn(model, factor: float = 4.0, original_max: int = 262144, all_dims: bool = False):
    """Static YaRN x factor on the rotary part of the global layers (Qwen3.6's card recipe; 06a: factor = needed
    length / 262,144). all_dims: apply YaRN's temperature to every head dim. factor <= 1 restores plain RoPE."""
    for i in global_layers(model):
        attn = model.layers[i].self_attn
        if not hasattr(attn, "_rope_orig"):
            attn._rope_orig = attn.rope
        if factor <= 1:
            attn.rope = attn._rope_orig
            continue
        orig = attn._rope_orig
        y = YarnRoPE(orig.dims, traditional=False, max_position_embeddings=int(original_max * factor), base=orig.base,
                     scaling_factor=factor, original_max_position_embeddings=original_max)
        attn.rope = _AllDimsTemp(y) if all_dims else y


def snapshot(cache):
    """References to the delta-rule states and the KV offsets (arrays are immutable; KV data below an offset is never
    overwritten by later appends)."""
    return [(list(c.cache) if isinstance(c, ArraysCache) else c.offset) for c in cache]


def restore(cache, snap):
    for c, s in zip(cache, snap):
        if isinstance(c, ArraysCache):
            c.cache = list(s)
        else:
            c.trim(c.offset - s)


def kv_nbytes(cache):
    return sum(c.nbytes for c in cache if isinstance(c, PagedKVCache))


def state_nbytes(cache):
    return sum(sum(a.nbytes for a in c.cache if a is not None) for c in cache if isinstance(c, ArraysCache))


# measured on an M5 Max (36 GB) with the fused MoE kernel active: prefill peak minus (paged
# KV + prefill transient as plan_kv_gb counts it) = 22.45-22.73 GB in seven runs at 128K-262K with 2,048-token prefill
# chunks; 21.88 (128K), 22.17 (262K) and 22.02 GB (512K, windowed) with 1,024-token chunks. The largest of each is used.
# Planner model (checked against every prefill chunk of 120K 8/8, 200K 8/8 -> 8/4
# carried, 300K 3/3 YaRN windowed): peak = weights + delta-rule states + the paged stores at their capacity + the
# largest chunk's transient (prefill_transient_gb). NONKV_GB[step] + plan_kv_gb(...) is that whole sum.
W_GB = 20.73              # weights in GB as measured; set_weights_gb(model) replaces it with the loaded model's size
GDN_GB = 0.0644           # the 30 delta-rule layers' conv + recurrent states (batch 1)
PLAN_MARGIN_GB = 0.03     # chunk-to-chunk noise of the measured peaks (std 0.01-0.03 GB)
NONKV_GB = {2048: W_GB + GDN_GB + PLAN_MARGIN_GB, 1024: W_GB + GDN_GB + PLAN_MARGIN_GB}


def set_weights_gb(model, gb: float = None) -> float:
    """the planner's weight term: gb when given (tests: the real checkpoint's size on a toy model), else the loaded
    model's parameter bytes; returns it"""
    from mlx.utils import tree_flatten
    global W_GB
    W_GB = float(gb) if gb else sum(v.nbytes for _, v in tree_flatten(model.parameters())) / 1e9
    for step in NONKV_GB:
        NONKV_GB[step] = W_GB + GDN_GB + PLAN_MARGIN_GB
    return W_GB
WINDOW = dict(prefill_window=65536, prefill_top_k=200, prefill_rerank=4, prefill_remap=True)
# (key bits, value bits), prefill chunk: best recall first. Keys feed page selection and the attention scores, so they
# keep 8 bits as long as anything with 8-bit keys fits; within one width the larger prefill chunk is faster.
LADDER = [((8, 8), 2048), ((8, 8), 1024), ((8, 4), 2048), ((8, 4), 1024), ((8, 3), 2048), ((8, 3), 1024),
          ((4, 4), 2048), ((4, 4), 1024), ((3, 3), 2048), ((3, 3), 1024)]


def kv_widths(bits):
    """8 -> (8, 8); (8, 4) / [8, 4] -> (8, 4)"""
    return tuple(int(b) for b in bits) if isinstance(bits, (tuple, list)) else (int(bits), int(bits))


def prefill_transient_gb(n_tokens: int, step: int = None, windowed: bool = False) -> float:
    """the most a prefill chunk adds above the model and the caches, at n_tokens of history (an upper envelope of every
    chunk measured; the activations of the chunk's MoE layers and the attention's dequantized keys and
    values): dense 2,048-row chunks max(1.79 GB + 2.2 KB/token, 1.444 GB + 4.93 KB/token); dense 1,024-row chunks
    max(1.12 GB + 3.2 KB/token, min(0.807 GB + 4.93 KB/token, 1.46 GB + 1.75 KB/token)) (measured 1.39 GB at 118K,
    1.80 at 200K, 1.88-1.90 at 262K); windowed (1,024 rows: the window + far pages, a fixed size) 1.37 GB.
    step None: the larger of the two chunk sizes."""
    if windowed:
        return 1.37
    t2048 = max(1.79 + 2.2e-6 * n_tokens, 1.444 + 4.93e-6 * n_tokens)
    t1024 = max(1.12 + 3.2e-6 * n_tokens, min(0.807 + 4.93e-6 * n_tokens, 1.46 + 1.75e-6 * n_tokens))
    if step is None:
        return max(t2048, t1024)
    return t2048 if step >= 2048 else t1024


def plan_kv_gb(n_tokens: int, bits, page: int = 64, exact: int = 4096, exact_slack: int = 2048, layers: int = 10,
               windowed: bool = False, step: int = None, prefill_tokens: int = None) -> float:
    """GB above NONKV_GB[step] for a store of n_tokens (its capacity): the 10 paged layers' stores (packed + scales /
    biases, page summaries, exact bf16 copies) plus the prefill transient at prefill_tokens of history (default
    n_tokens; prefill_transient_gb; pass the plan's prefill_step as step). bits: one width, or a (key, value) pair."""
    kb, vb = kv_widths(bits)
    per_tok = 2 * (256 * kb // 8 + 16) + 2 * (256 * vb // 8 + 16)   # K and V, 2 KV heads each, packed + scales/biases
    store = layers * (per_tok * n_tokens + (n_tokens // page) * 2 * 512 * 2 + (exact + exact_slack + page) * 2048)
    return store / 1e9 + prefill_transient_gb(n_tokens if prefill_tokens is None else prefill_tokens, step, windowed)


NATIVE = 262144


def yarn_factor_for(n_planned: int, original_max: int = NATIVE):
    """per-session YaRN factor for a session planned to hold n_planned positions (prompt + replies): None up to the
    native positions, else ceil(n_planned / original_max) (Qwen: set the factor to the needed length / 262,144)"""
    return None if n_planned <= original_max else int(-(-n_planned // original_max))


def needs_reprefill(cache, n_planned: int, original_max: int = NATIVE) -> bool:
    """a chat that grows past what its session's rotary embedding was prefilled for (plain RoPE past 262,144, or a
    YaRN factor too small for n_planned) must be re-prefilled once with the new factor: the stored keys and every later
    layer's states were computed with the old positions"""
    want = yarn_factor_for(n_planned, original_max)
    kv = [c for c in cache if isinstance(c, PagedKVCache)]
    have = (kv[0].yarn or {}).get("factor") if (kv and getattr(kv[0], "yarn", None)) else None
    return (want or 1) > (have or 1)


def plan_for_length(n_tokens: int, base_policy: dict = None, budget_gb: float = 24.92, max_new: int = 4096,
                    nonkv_gb: dict = None, beyond_native: bool = False, ladder=None, extra_gb: float = 0.0,
                    yarn_factor: int = None):
    """Key / value widths, prefill chunk and policy for an n-token prompt: the first LADDER entry (best recall first:
    8/8, then 8-bit keys with 4- and 3-bit values, then 4/4 and 3/3; never 2-bit, whose 128K recall was 7/20) whose
    planned prefill peak fits budget_gb. Up to the native 262,144 positions: dense prefill; past them only with
    beyond_native=True (on a fine-tuned build of the same architecture, at 512K distinct facts are found at every
    position, look-alike facts past ~235K mostly not):
    per-session YaRN, windowed sparse prefill (WINDOW) in 1,024-token chunks.
    budget_gb defaults to the largest prefill peak that completed next to other apps on a 36 GB Mac (24.92 GB); the
    server passes its own budget (NX2_LONG_BUDGET_GB). What the caller
    holds besides the model and this cache during the prefill (an MTP head, snapshots, sessions) goes into extra_gb
    (then counted in planned_peak_gb), or is taken off budget_gb. The planned peak is weights + delta-rule states +
    the stores at capacity + the largest prefill chunk's transient (planned - measured: +0.03..+0.07 GB).
    yarn_factor: an explicit positional horizon chosen for the chat, independent of this reply's cap;
    when given, use windowed prefill even before the actual reply reaches the native limit.
    Returns {"bits" (an int when keys and values share a width, else a (key, value) pair; make_cache and PagedKVCache
    take either), "k_bits", "v_bits", "exact", "capacity", "prefill_step", "policy" (SparsePolicy kwargs),
    "planned_peak_gb", "yarn_factor" (None up to 262,144 positions; past them ceil(planned / 262,144), to pass to
    make_cache(yarn_factor=...))} or None. Pass capacity to make_cache: a store that grows copies itself (old and new
    buffers held at once)."""
    nonkv = nonkv_gb or NONKV_GB
    pol = dict(base_policy or dict(mode="sparse", top_k=32, budget_c=12.7, sink_pages=1, window_pages=64, agg="lse",
                                   rerank=8, kernel=True, share=False, remap=False, dense_below=16384))
    windowed = bool(yarn_factor) or n_tokens + max_new > NATIVE
    if windowed and not beyond_native:
        return None
    for (kb, vb), step in (ladder or LADDER):
        if windowed and step != 1024:
            continue
        need = nonkv[step] + plan_kv_gb(n_tokens + max_new, (kb, vb), windowed=windowed, step=step,
                                        prefill_tokens=n_tokens) + extra_gb
        if need <= budget_gb:
            if windowed:                  # YaRN covers the positions; decode remap measured no better (10 vs 9/20)
                pol.update(WINDOW, remap=False)
            return {"bits": kb if kb == vb else (kb, vb), "k_bits": kb, "v_bits": vb, "exact": 4096,
                    "capacity": n_tokens + max_new + 512, "prefill_step": step, "policy": pol,
                    "planned_peak_gb": round(need, 2), "yarn_factor": yarn_factor or yarn_factor_for(n_tokens + max_new)}
    return None

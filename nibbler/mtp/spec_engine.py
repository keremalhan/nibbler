"""Lossless speculative decoding for Qwen3.6-35B-A3B with the model's own MTP layer as the draft head.

One step = ONE main-model forward over [pending token, d_1..d_k] + one MTP forward over the k+1 (hidden, token) pairs
that the verify produced (+ k-1 chained 1-token MTP passes for k > 1). Acceptance, cache commits and the next drafts
are computed on the GPU as lazy arrays, so the CPU never waits for a step before building the next one (the same
async pipelining that plain decoding gets from mlx-lm); tokens are read back one step late.

Exactness (tokens identical to mlx-lm's plain greedy decoding, generate_step):
  * prefill: mlx-lm's own forward with its chunking (2048) over prompt[:-1]; the last prompt token is the first
    verify row;
  * every quantized Linear with 2-8 rows runs MLX's 1-row kernel arithmetic (qmv_rows.py); experts (gather kernels),
    norms, RoPE, conv1d and attention are row-invariant already (test_kernels.py); fused_moe=True runs each
    main-model block's RMSNorm + MoE + residual add as multi-row Metal kernels (nibbler/fused_moe, each row
    bit-identical to 1-token decoding);
  * Gated DeltaNet: deferred commit (gdn_replay.py), same instructions as 1-token decoding, fp32 state;
  * attention: K/V written at a lazy position into a preallocated buffer, keys past the committed length masked
    (rejected drafts leave garbage there that the next step overwrites); steps whose key counts could straddle a
    fast-SDPA plan switch (SDPA_SWITCH) sync once and run row-exact attention;
  * greedy choice = argmax(logits - logsumexp(logits)), as mlx-lm's sampler sees it.

Sampling (generate(..., sampling=Sampling(temp, top_p, min_p, top_k), seed)): lossless speculative sampling. Row j's
target p_j is exactly mlx-lm's sampler distribution (make_sampler: top-p, min-p, top-k on the logprobs, then
categorical over logprobs / temp, i.e. softmax of those bf16 values). The draft d_{j+1} (the MTP head's greedy token)
is kept with probability p_j(d_{j+1}); at the first rejection the token is drawn from p_j without d_{j+1}
(renormalised); after k acceptances the bonus token is drawn from p_k. The output distribution equals plain sampling's
(the random stream differs, so tokens are not bitwise equal to mlx-lm's for the same seed).
With sampled_drafts=True the drafts are sampled from the head's own distribution q (the same sampler applied to the
head's logprobs over the draft vocabulary) and the standard rule applies: keep d with probability min(1, p(d)/q(d)), at
the first rejection draw from max(0, p - q) (renormalised), the bonus token from p.

Use:
    model, tok = nibbler.load.load("mlx-community/Qwen3.6-35B-A3B-4bit-DWQ")
    head = mtp_head.load_mtp(model, bits=4)
    dec = SpecDecoder(model, head, k=2, draft_ids=np.load("draft_vocab_32768.npy"), compile=True, fused_moe=True)
    tokens, accepted_per_step = dec.generate(prompt_ids, max_new, on_token=print, stop_ids=tok.eos_token_ids)
"""
import logging
import math
import os
import sys
import time
from collections import deque
from typing import List, Optional

import mlx.core as mx
import mlx.nn as nn
from mlx_lm.models.activations import swiglu
from mlx_lm.models.base import create_attention_mask, create_ssm_mask
from mlx_lm.models.gated_delta import compute_g, normalize_qk
from mlx_lm.sample_utils import apply_min_p, apply_top_k, apply_top_p

from gdn_replay import gdn_step
from qmv_rows import FusedRows, linear_rows


def fuse_projections(model):
    """per layer: GDN [qkv, z] + [b, a]; attention [q, k, v]; MoE [router, shared gate] + [shared gate, up].
    Cached on the model (the layers are re-pointed at views, so this runs once)."""
    if getattr(model, "_mtp_fused", None) is not None:
        return model._mtp_fused
    F = []
    for layer in model.language_model.model.layers:
        f = {}
        if layer.is_linear:
            m = layer.linear_attn
            f["qkvz"] = FusedRows([m.in_proj_qkv, m.in_proj_z])
            f["ba"] = FusedRows([m.in_proj_b, m.in_proj_a])
        else:
            m = layer.self_attn
            f["qkv"] = FusedRows([m.q_proj, m.k_proj, m.v_proj])
        mlp = layer.mlp
        f["gate"] = FusedRows([mlp.gate, mlp.shared_expert_gate])
        f["shared"] = FusedRows([mlp.shared_expert.gate_proj, mlp.shared_expert.up_proj])
        F.append(f)
    mx.clear_cache()
    model._mtp_fused = F
    return F


def rows_blocks(model):
    """The multi-row fused block per main-model block (nibbler/fused_moe/fused_moe.py RowsBlock: post-attention RMSNorm
    + MoE + residual add in 3 dispatches, every row bit-identical to 1-token decoding). Built after
    fuse_projections, so its kernel inputs reference the re-pointed views; cached on the model."""
    if getattr(model, "_mtp_rows", None) is not None:
        return model._mtp_rows
    fuse_projections(model)
    d = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "fused_moe")
    if d not in sys.path:
        sys.path.append(d)
    from fused_moe import RowsBlock
    try:
        model._mtp_rows = [RowsBlock(layer) for layer in model.language_model.model.layers]
    except ValueError as e:                # shapes or quantization the kernels do not cover: the reference path
        logging.warning(f"multi-row fused MoE not used: {e}")
        return None
    return model._mtp_rows


# MLX 0.32.4 fast SDPA changes its reduction plan (1-pass -> 2-pass, then the 2-pass block count) when the key count
# crosses these values; a verify row whose true key count and the padded buffer length S fall on different sides
# would not be bit-identical to plain decoding (measured: test_kernels.py). Steps whose rows could straddle one of
# them sync once and run the attention row by row with the exact key count, exactly like a 1-token decode.
SDPA_SWITCH = (1024, 8192, 32768, 65536)


def straddles(lo: int, hi: int) -> bool:
    return any(lo <= t <= hi for t in SDPA_SWITCH)


def retained_snapshots(snaps, step, keep_grid=2, keep_early=2, keep_exact=3):
    """Bound recurrent state independently of how many short turns fit between grid points.
    Keep the latest prompt/generation/reply positions, recent grid points for greedy reuse, and early shared prefix.
    Older off-grid snapshots cost ~64 MB each on the real model and are not needed for the next tool step.
    """
    unique = {sp["pos"]: sp for sp in snaps}  # newest state wins if a position was recorded twice
    ordered = [unique[p] for p in sorted(unique)]
    grid = [sp for sp in ordered if sp["pos"] % step == 0]
    last_grid = grid[-1]["pos"] if grid else -1
    exact = [sp for sp in ordered if sp["pos"] % step and sp["pos"] > last_grid]
    chosen = grid[-max(keep_grid, 1):] + (exact[-keep_exact:] if keep_exact else []) + ordered[:keep_early]
    return [unique[p] for p in sorted({sp["pos"] for sp in chosen})]


def session_nbytes(sess) -> int:
    """bytes held by a session (KV buffers, MTP cache, snapshots)"""
    if sess is None:
        return 0
    n = sum(a.nbytes for kv in sess["kv"] for a in kv) + sum(a.nbytes for a in sess["mkv"])
    for sp in sess["snaps"]:
        n += sum(a.nbytes for a in sp["conv"]) + sum(a.nbytes for a in sp["S"]) + (sp["h"].nbytes if sp.get("h")
                                                                                     is not None else 0)
    return n


def compact_session(sess):
    """the part of a session that can ever be reused: tokens, attention KV and MTP cache up to its last snapshot
    (contiguous copies, so the generation-sized buffers are released), and its snapshots"""
    if sess is None or not sess["snaps"]:
        return None
    s = max(sp["pos"] for sp in sess["snaps"])
    kv = []
    for j, (K, V) in enumerate(sess["kv"]):     # one layer at a time, its generation-sized buffer dropped at once:
        kv.append((mx.contiguous(K[:, :, :s]), mx.contiguous(V[:, :, :s])))    # the copy's transient is one
        mx.eval(kv[-1])                                                         # layer, not the whole K/V
        sess["kv"][j] = None
        del K, V
    mkv = (mx.contiguous(sess["mkv"][0][:, :, :s]), mx.contiguous(sess["mkv"][1][:, :, :s]))
    snaps = [dict(sp, h=mx.contiguous(sp["h"]) if sp.get("h") is not None else None)     # h: own buffer
             for sp in sess["snaps"]]
    out = {"tokens": list(sess["tokens"][:s]), "snaps": snaps, "cap": s, "step": sess["step"], "kv": kv, "mkv": mkv,
           "taint": sess.get("taint")}
    # everything evaluated here, so any thread can save it (MLX streams are per thread)
    mx.eval(out["kv"], out["mkv"], [[a for a in (sp["h"],) if a is not None] + [sp["conv"], sp["S"]] for sp in snaps])
    return out


class Sampling:
    """mlx-lm's sampler (sample_utils.make_sampler, temp > 0, no XTC) as a distribution over the vocabulary.
    presence: a presence penalty with vLLM's semantics (every token generated so far in this reply, the prompt not
    counted), subtracted from the logits before the filters, as a logits processor would (see presence_rows)."""

    def __init__(self, temp: float, top_p: float = 0.0, min_p: float = 0.0, top_k: int = 0, presence: float = 0.0):
        assert temp > 0
        self.temp, self.top_p, self.min_p, self.top_k = float(temp), float(top_p), float(min_p), int(top_k)
        self.presence = float(presence or 0.0)

    def scaled(self, lp):
        """logprobs rows (bf16, as generate_step computes them) -> the logits mlx-lm's categorical sampling draws
        from: the same filters in the same order, then * (1 / temp)"""
        if 0 < self.top_p < 1.0:
            lp = apply_top_p(lp, self.top_p)
        if self.min_p != 0.0:
            lp = apply_min_p(lp, self.min_p, 1)
        if self.top_k > 0:
            lp = apply_top_k(lp, self.top_k)
        return lp * (1.0 / self.temp)

    def __repr__(self):
        return (f"Sampling(temp={self.temp}, top_p={self.top_p}, min_p={self.min_p}, top_k={self.top_k}"
                + (f", presence={self.presence}" if self.presence else "") + ")")


def presence_rows(p, inp, seen, penalty):
    """logprobs rows p [L, V] of one verify step -> the rows with the presence penalty applied, renormalised (as
    generate_step: processor on the logits, then logits - logsumexp). inp [L] = [pending, d_1..d_{L-1}]; seen [V]
    fp32 = 1 for every token emitted so far in this reply (pending included). Row j predicts the token after inp[j],
    so its reply so far is seen + d_1..d_j."""
    L, V = p.shape
    if L > 1:
        oh = mx.put_along_axis(mx.zeros((L - 1, V), mx.float32), inp[1:, None], mx.array(1.0), axis=-1)
        m = mx.maximum(mx.concatenate([mx.zeros((1, V), mx.float32), mx.cummax(oh, axis=0)], axis=0), seen[None])
    else:
        m = seen[None]
    q = p - (penalty * m).astype(p.dtype)
    return q - mx.logsumexp(q, axis=-1, keepdims=True)


def presence_seen(seen, out, n):
    """seen [V] after a step that emitted out[:n] (n an MLX scalar or int)"""
    valid = (mx.arange(out.shape[0]) < n).astype(mx.float32)
    return seen.at[out].maximum(valid)


def step_dist(s, drafts):
    """the deterministic part of one speculative-sampling step. s [L, V]: scaled target logits of the verify rows
    (L = k+1), drafts [k]. Returns (pd [k] fp32: p_j(d_{j+1}), r [L, V]: rows 0..k-1 = s_j with d_{j+1} removed (the
    residual distributions), row k = s_k (the bonus distribution))"""
    k = drafts.shape[0]
    sf = s[:k].astype(mx.float32)
    pd = mx.exp(mx.take_along_axis(sf, drafts[:, None], axis=-1)[:, 0] - mx.logsumexp(sf, axis=-1))
    res = mx.put_along_axis(s[:k], drafts[:, None], mx.array(-float("inf"), s.dtype), axis=-1)
    return pd, mx.concatenate([res, s[k:]], axis=0)


def step_dist_q(s, drafts, q, qi, ids=None):
    """the deterministic part of one step with sampled drafts. s [L, V] scaled target logits, drafts [k] (vocabulary
    ids), q [k, Vd] the proposal distributions they were drawn from (fp32, over the draft vocabulary `ids`, or over the
    vocabulary if ids is None), qi [k] their indices in q. Returns (acceptance probabilities min(1, p/q) [k] as (pd, qd),
    r [L, V] fp32 log-weights: rows 0..k-1 = log max(0, p_j - q_j) (residuals), row k = s_k (bonus))"""
    k = drafts.shape[0]
    P = mx.softmax(s[:k].astype(mx.float32), axis=-1)
    pd = mx.take_along_axis(P, drafts[:, None], axis=-1)[:, 0]
    qd = mx.take_along_axis(q, qi[:, None], axis=-1)[:, 0]
    if ids is None:
        Q = q
    else:
        Q = mx.zeros(P.shape, mx.float32)
        Q[:, ids] = q
    r = mx.log(mx.maximum(P - Q, 0.0))
    return pd, qd, mx.concatenate([r, s[k:].astype(mx.float32)], axis=0)


def sample_step(s, inp, key, q=None, qi=None, ids=None):
    """one speculative-sampling step: s [L, V] scaled target logits, inp [L] = [pending, d_1..d_k]. Returns
    (y [L], a): the step's tokens are y[:a+1] (a drafts kept, then a residual or bonus token).
    q, qi, ids: drafts sampled from q (see step_dist_q); None: greedy drafts (q = a point mass)."""
    L = s.shape[0]
    ku, kc = mx.random.split(key)
    if L == 1:
        return mx.random.categorical(s, key=kc).astype(mx.int32), mx.array(0, dtype=mx.int32)
    if q is not None:
        pd, qd, r = step_dist_q(s, inp[1:], q, qi, ids)
        acc = (mx.random.uniform(shape=pd.shape, key=ku) * qd < pd).astype(mx.int32)
        a = mx.cumprod(acc).sum()
        x = mx.random.categorical(r, key=kc).astype(mx.int32)
        return mx.where(mx.arange(L) < a, mx.concatenate([inp[1:], x[-1:]]), x), a
    pd, r = step_dist(s, inp[1:])
    acc = (mx.random.uniform(shape=pd.shape, key=ku) < pd).astype(mx.int32)
    a = mx.cumprod(acc).sum()
    x = mx.random.categorical(r, key=kc).astype(mx.int32)
    y = mx.where(mx.arange(L) < a, mx.concatenate([inp[1:], x[-1:]]), x)
    return y, a


class ThinkBudget:
    """mlx-lm logits processor (generate_step's logits_processors) for the thinking budget: the prompt ends inside an
    open thinking block; if none of the first n generated tokens is end_id, the next len(close) tokens are forced (the
    only token the sampler can pick), as generated tokens (they go through the model like any other). The logits are
    returned unchanged otherwise, so a model that closes thinking within n tokens decodes bit-identically. One call
    per generated token (generate_step calls the processors once per step, in order). No device sync: the check on
    the first n tokens stays lazy; .forced() reads it after the generation."""

    def __init__(self, n: int, end_id: int, close):
        self.n, self.end_id, self.close = int(n), int(end_id), [int(t) for t in close]
        self.i = 0                          # tokens generated so far
        self.seen = None                    # lazy: end_id among the first n generated tokens

    def __call__(self, tokens, logits):
        i, self.i = self.i, self.i + 1
        j = i - self.n
        if j < 0 or j >= len(self.close):
            return logits
        if j == 0:                          # tokens = prompt (as passed) + the i generated ones
            self.seen = mx.any(tokens[tokens.shape[-1] - i:][:self.n] == self.end_id)
        V = logits.shape[-1]
        only = mx.where(mx.arange(V) == self.close[j], 0.0, -float("inf")).astype(logits.dtype)
        return mx.where(self.seen, logits, mx.broadcast_to(only, logits.shape))

    def forced(self) -> bool:
        return self.seen is not None and not bool(self.seen.item())


THINK_LOOP = os.environ.get("NX2_THINK_LOOP", "1") != "0"


class ThinkLoop:
    """finds a thinking trace that has started repeating itself: at least `share` of the last `window` tokens end an
    n-gram the trace already contains. Natural long traces reach at most 0.75 (274 traces: AIME, MMLU-Pro, coding-agent chats);
    a trace caught in a verbatim cycle reaches 0.96. The speculative decoders then close thinking as at the budget."""

    def __init__(self, n: int = 16, window: int = 1024, share: float = 0.9):
        self.need, self.seen, self.marks, self.tail, self.count = int(window * share), set(), deque(maxlen=window), deque(
            maxlen=n), 0

    def feed(self, toks) -> bool:
        for t in toks:
            self.tail.append(int(t))
            if len(self.tail) < self.tail.maxlen:
                continue
            h = hash(tuple(self.tail))
            dup = h in self.seen
            self.seen.add(h)
            if len(self.marks) == self.marks.maxlen:
                self.count -= self.marks[0]
            self.marks.append(dup)
            self.count += dup
            if len(self.marks) == self.marks.maxlen and self.count >= self.need:
                return True
        return False


def paged_attend(cache, q, k, v, scale, rope, fused=True):
    """the verify rows' attention on a paged store (rows appended; the caller trims the rejected ones).
    fused: the attend_rows, one page selection per block and step chosen by row 0's queries only (row 0 = the plain
    1-row decode at its position; rows 1..k reuse its pages plus every window key up to their own position), so
    each row's distribution depends on its own prefix only and speculative sampling stays exact to the verify pass.
    A selection ranked by every row's queries (verify_select "all") would make row i depend on the drafts after it:
    never used here. Otherwise, or fused=False: one 1-row decode call per row (the plain long path's own decode
    call, row by row)."""
    R = q.shape[2]
    if fused and R > 1 and hasattr(cache, "attend_rows") and getattr(cache.policy, "verify_select", None) == "first":
        return cache.attend_rows(q, k, v, scale, rope=rope)
    if R == 1:
        return cache.attend(q, k, v, scale, rope=rope)
    return mx.concatenate([cache.attend(q[:, :, i:i + 1], k[:, :, i:i + 1], v[:, :, i:i + 1], scale, rope=rope)
                           for i in range(R)], axis=2)


def snap_allowed(pos: int, step: int, taint, exact_ok: bool) -> bool:
    """a sampled request (exact_ok) resumes at any snapshot; a greedy one only at grid snapshots at or below the
    session's taint point (there its state equals a fresh prefill's, bit for bit)"""
    return exact_ok or (pos % step == 0 and (taint is None or pos <= taint))


def _padded_sdpa(orig, min_keys: int = 1024):
    """mlx-lm's scaled_dot_product_attention with short causal query blocks (9..1023 rows over >= min_keys keys) padded
    in front to 1,024 rows (zero queries whose outputs are dropped): the fused kernel, whose rows do not depend on each
    other, instead of the unfused fallback; anything else goes to orig unchanged"""
    def sdpa(queries, keys, values, cache=None, scale=1.0, mask=None, sinks=None):
        qL, kL = queries.shape[2], keys.shape[2]
        if (8 < qL < 1024 and kL >= max(1024, min_keys) and isinstance(mask, str) and mask == "causal"
                and sinks is None and not hasattr(cache, "bits")):
            pad = 1024 - qL
            qp = mx.concatenate([mx.zeros(queries.shape[:2] + (pad,) + queries.shape[3:], queries.dtype), queries],
                                axis=2)
            return mx.fast.scaled_dot_product_attention(qp, keys, values, scale=scale, mask="causal")[:, :, pad:]
        return orig(queries, keys, values, cache=cache, scale=scale, mask=mask, sinks=sinks)
    sdpa._nx2_padded = True
    return sdpa


def install_padded_sdpa(model, min_keys: int = 8192) -> bool:
    """mlx-lm's own generation (the server's non-speculative path) gets the same padded attention for short prefill
    tails over long histories: installed in the package's module globals (the attention's __call__ resolves the name
    there; a trust_remote_code package is not in sys.modules). Below min_keys nothing changes."""
    for layer in model.layers:
        if layer.is_linear:
            continue
        for cls in type(layer.self_attn).__mro__:
            gl = getattr(cls.__dict__.get("__call__"), "__globals__", None)
            if gl is not None and "scaled_dot_product_attention" in gl:
                if not getattr(gl["scaled_dot_product_attention"], "_nx2_padded", False):
                    gl["scaled_dot_product_attention"] = _padded_sdpa(gl["scaled_dot_product_attention"], min_keys)
                return True
        break
    return False


class SuffixDrafter:
    """Prompt-lookup / suffix drafting over the prompt and the generated text (CPU side, lossless: its drafts are
    verified like any other). When the last n_min (or more) tokens occurred earlier, the tokens that followed that
    occurrence are a draft. Its length is chosen per step to maximise expected accepted tokens per unit of step time:
      E(m) = 1 + sum_{i=1..m} alpha^i       (alpha: per-token acceptance of this match, geometric model)
      cost(L) = synchronous step time for L = m+1 verify rows (prior table, then measured EMA; it grows with the
                distinct experts L rows read, so long false matches cost more than they return on an MoE)
    against the pipelined MTP step's measured tokens / time; no length beats MTP -> MTP.
    alpha of a match: the running acceptance of drafts taken at the same offset (output position - source position:
    one copy run), with a prior from how far the match extends backwards (ell tokens; 1 - 1/(ell - n_min + 3): a
    match of n_min tokens 0.67, of n_min + 7 tokens 0.9); alpha0 is that prior's floor."""

    def __init__(self, hist, n_min=4, lengths=(4, 8, 12, 15), alpha0=0.5, cost_prior=None, mtp_prior=(2.6, 13.5)):
        self.hist, self.n_min, self.lengths = hist, n_min, tuple(sorted(lengths))
        self.index = {}
        self.n_indexed = 0
        self.alpha0 = alpha0
        self.runs = {}                          # offset -> [accepted draft tokens, rejections] of that copy run
        self.last = None                        # (offset, prior) of the pending suffix step
        self.acc_tok, self.rej = alpha0 * 4.0, (1 - alpha0) * 4.0        # all suffix steps (reported only)
        # synchronous step ms by rows (prior; measured EMA replaces it), and the pipelined MTP step
        self.cost = dict(cost_prior or {})
        self.mtp_tokens, self.mtp_ms = mtp_prior
        self.stats = {"suffix_steps": 0, "drafted": 0, "accepted": 0, "zero_accept_steps": 0, "suffix_ms": 0.0,
                      "zero_accept_ms": 0.0, "wasted_rows": 0, "mtp_steps": 0, "mtp_ms": 0.0}
        self._extend_index()

    def _extend_index(self):
        h, n = self.hist, self.n_min
        for e in range(max(self.n_indexed, n - 1), len(h)):
            self.index.setdefault(tuple(h[e - n + 1:e + 1]), []).append(e)
        self.n_indexed = len(h)

    def alpha(self):
        return self.acc_tok / (self.acc_tok + self.rej)

    def step_ms(self, L):
        if L in self.cost:
            return self.cost[L]
        known = sorted(self.cost)
        if not known:
            return 14.0 + 1.6 * (L - 3)
        lo = max([x for x in known if x <= L], default=known[0])
        hi = min([x for x in known if x >= L], default=known[-1])
        if lo == hi:
            return self.cost[lo] * (L / lo) ** 0.5
        return self.cost[lo] + (self.cost[hi] - self.cost[lo]) * (L - lo) / (hi - lo)

    def propose(self):
        """the draft for the step after hist[-1] (list of tokens) or None"""
        self._extend_index()
        h, n = self.hist, self.n_min
        if len(h) <= n:
            return None
        cands = [e for e in self.index.get(tuple(h[-n:]), ())[-8:] if e < len(h) - 1]
        if not cands:
            return None
        best = None
        for e in reversed(cands):                       # longest backward match, then most recent
            ln = n
            while ln < 32 and e - ln >= 0 and h[e - ln] == h[-1 - ln]:
                ln += 1
            if best is None or ln > best[0]:
                best = (ln, e)
        ln, e = best
        avail = len(h) - 1 - e
        off = len(h) - 1 - e
        prior = max(self.alpha0, 1.0 - 1.0 / (ln - n + 3))
        acc, rej = self.runs.get(off, (0.0, 0.0))
        a = (acc + 2.0 * prior) / (acc + rej + 2.0)       # this run's acceptance, 2 prior pseudo-tokens
        self.last = (off, prior)
        rate_mtp = self.mtp_tokens / max(self.mtp_ms, 1e-6)
        pick, rate_best = None, rate_mtp
        for m in self.lengths:
            m = min(m, avail)
            if m < 1:
                continue
            exp_tokens = 1 + sum(a ** i for i in range(1, m + 1))
            rate = exp_tokens / self.step_ms(m + 1)
            if rate > rate_best:
                pick, rate_best = m, rate
        return None if pick is None else h[e + 1:e + 1 + pick]

    def observe_suffix(self, m, accepted, ms):
        self.stats["suffix_steps"] += 1
        self.stats["drafted"] += m
        self.stats["accepted"] += accepted
        self.stats["zero_accept_steps"] += accepted == 0
        self.stats["zero_accept_ms"] += ms if accepted == 0 else 0.0
        self.stats["wasted_rows"] += m - accepted
        self.stats["suffix_ms"] += ms
        self.acc_tok = 0.9 * self.acc_tok + accepted
        self.rej = 0.9 * self.rej + (1 if accepted < m else 0)
        if self.last is not None:                     # the run at this offset: accepted tokens, rejections
            off = self.last[0]
            r = self.runs.setdefault(off, [0.0, 0.0])
            r[0] += accepted
            r[1] += 1 if accepted < m else 0
            if len(self.runs) > 64:
                self.runs.pop(next(iter(self.runs)))
        L = m + 1
        self.cost[L] = ms if L not in self.cost else 0.8 * self.cost[L] + 0.2 * ms

    def observe_mtp(self, tokens, ms):
        self.stats["mtp_steps"] += 1
        self.stats["mtp_ms"] += ms
        self.mtp_tokens = 0.95 * self.mtp_tokens + 0.05 * tokens
        self.mtp_ms = 0.95 * self.mtp_ms + 0.05 * ms


class SpecDecoder:
    def __init__(self, model, head, k: int = 1, draft_ids: Optional[List[int]] = None, mtp_hidden: str = "post",
                 chain_hidden: str = "post", invariant: bool = True, draft: str = "mtp", fuse: bool = True,
                 compile: bool = False, fused_moe: bool = False):
        """draft="none": no MTP pass, the drafts are a fixed token (timing of the verify alone); draft="random":
        random drafts instead (rows that route to different experts);
        fuse: stack projections that share an input into one row-invariant matmul (needs invariant=True);
        compile: run each layer's fixed-shape parts as mx.compile'd graphs (fewer kernels and less Python per step;
        the attention core, whose key length changes every step, stays outside);
        fused_moe: main-model blocks' RMSNorm + MoE + residual add as the multi-row Metal kernels (rows_blocks)"""
        self.model, self.head, self.k = model, head, k
        self.lm = model.language_model
        self.body = self.lm.model
        self.layers = self.body.layers
        self.inv = invariant
        self.draft = draft
        self.mtp_hidden, self.chain_hidden = mtp_hidden, chain_hidden
        self.F = fuse_projections(model) if (fuse and invariant) else None
        self.compiled = compile
        self._cc = {}
        # multi-row fused blocks, one callable per main-model block (None: this file's row-invariant MoE)
        self.RB = rows_blocks(model) if fused_moe else None
        # cross-request reuse (prefill_step: mlx-lm's prefill_step_size; reuse resumes only at multiples of it)
        self.reuse = True
        self.prefill_step = 2048
        self.keep_snapshots = 2
        # also kept: the first keep_early grid snapshots of a prompt (its system prompt + tools part): after a client
        # compacts the chat, only that prefix is shared with the stored session (64 MB each)
        self.keep_early = 2
        # prefill: evaluate the main model every this many blocks inside a chunk (0: one graph per chunk, as mlx-lm);
        # results are identical, the peak is lower (see _prefill_chunk)
        self.prefill_eval_every = 1
        # a prefill chunk of 9..1023 rows (a prompt's tail, a resume remainder) over >= this many keys runs its
        # attention padded in front to 1,024 query rows: MLX's fused kernel instead of the unfused fallback for head
        # dim 256, which materialises 16 x rows x keys scores (measured: +2.1 GB for 768 rows over 96K keys). The tail rows
        # then match a fused 2,048-row chunk, not mlx-lm's own (unfused) prefill, by rounding. 0: never.
        self.prefill_pad_keys = 8192
        self.padded_chunks = 0             # prefill chunks that ran padded attention (diagnostics)
        # sampled requests (exact_end): snapshots also at the exact end of each prompt and of each reply, so the next
        # turn resumes there instead of at the last 2,048-grid point; such a session is "tainted" past the grid point
        # below its first off-grid snapshot (its numerics there differ from a fresh prefill by chunk-boundary rounding),
        # and greedy requests only resume at grid snapshots up to that point (bit-identity kept)
        self.exact_end = False
        self._exact = False
        self._mtp_base = 0                 # paged backend: the MTP head's K/V is a window starting at this position
        self.mtp_window = 8192             # paged backend: positions the MTP head attends to (drafts only: lossless)
        self.paged_fused = True            # paged backend: the fused multi-row attention (False: one call per row)
        self.budget_hit = False            # the last generation reached its thinking budget (close forced)
        self.thinking_tokens = None        # ... and its thinking length, when known
        self.paged_timing = None           # a list: generate_paged appends (graph build, wait for the accepted count,
                                           # trim + emit) seconds per step (diagnostics)
        self.exact_marks = ()              # (sampled) more snapshot positions inside the prompt, e.g. where its
                                           # generation prompt starts (a new user turn re-renders the last assistant
                                           # turn without its open "<think>")
        # decode K/V buffers: prefill allocates prompt + min(max_new, kv_headroom) positions; decoding grows them by
        # kv_grow positions when needed (one layer at a time; kv_headroom 0: allocate prompt + max_new up front)
        self.kv_headroom = 4096
        self.kv_grow = 4096
        self.grow_events = 0
        self.session = None
        self.last_reused = 0
        self.sampling = None               # set by generate(..., sampling=...): speculative sampling
        self.mem_trace = None              # a list: prefill appends (label, active GB, peak GB since the last mark)
        self.suffix = None                 # default suffix-drafting config for generate() (dict for SuffixDrafter)
        self.suffix_stats = None
        self._sfx_cfg = None
        self._mtp_causal = False
        self.sampled_drafts = False        # default for generate(): drafts sampled from the head (True) or greedy
        self._sdraft = False
        if draft_ids is not None:
            ids = mx.array(sorted(set(int(i) for i in draft_ids)), dtype=mx.uint32)
            lh = self.lm.lm_head
            q = nn.QuantizedLinear(lh.weight.shape[1] * 32 // lh.bits, ids.size, bias=False,
                                   group_size=lh.group_size, bits=lh.bits)
            q.weight, q.scales, q.biases = lh.weight[ids], lh.scales[ids], lh.biases[ids]
            mx.eval(q.parameters())
            self.draft_lm, self.draft_ids = q, ids.astype(mx.int32)
        else:
            self.draft_lm, self.draft_ids = self.lm.lm_head, None

    # ------------------------------------------------------------------ building blocks
    def lin(self, layer, x, inv=True):
        return linear_rows(layer, x) if (inv and self.inv) else layer(x)

    @staticmethod
    def mask(pos, L, S):
        return mx.arange(S)[None, :] <= (pos + mx.arange(L))[:, None]

    def attn(self, m, x, s, pos, S, mask, inv=True, f=None, exact_pos=None):
        B, L, _ = x.shape
        if f is not None:
            qg, k, v = f["qkv"](x)
        else:
            qg, k, v = self.lin(m.q_proj, x, inv), self.lin(m.k_proj, x, inv), self.lin(m.v_proj, x, inv)
        q, gate = mx.split(qg.reshape(B, L, m.n_heads, -1), 2, axis=-1)
        gate = gate.reshape(B, L, -1)
        q = m.q_norm(q).transpose(0, 2, 1, 3)
        k = m.k_norm(k.reshape(B, L, m.n_kv, -1)).transpose(0, 2, 1, 3)
        v = v.reshape(B, L, m.n_kv, -1).transpose(0, 2, 1, 3)
        q, k = m.rope(q, offset=pos), m.rope(k, offset=pos)
        p1 = pos.reshape(1)
        K = mx.slice_update(s[0], k, p1, axes=(2,))
        V = mx.slice_update(s[1], v, p1, axes=(2,))
        if exact_pos is None:
            o = mx.fast.scaled_dot_product_attention(q, K[:, :, :S], V[:, :, :S], scale=m.scale, mask=mask)
        else:                     # row i sees exactly exact_pos + 1 + i keys, no mask: the 1-token decode call
            o = mx.concatenate([mx.fast.scaled_dot_product_attention(
                q[:, :, i:i + 1], K[:, :, :exact_pos + 1 + i], V[:, :, :exact_pos + 1 + i], scale=m.scale)
                for i in range(L)], axis=2)
        return self.lin(m.o_proj, o.transpose(0, 2, 1, 3).reshape(B, L, -1) * mx.sigmoid(gate), inv), (K, V)

    def gdn(self, m, x, s, f=None):
        B, S, _ = x.shape
        if f is not None:
            qkv, z = f["qkvz"](x)
            b, a = f["ba"](x)
        else:
            qkv, z = self.lin(m.in_proj_qkv, x), self.lin(m.in_proj_z, x)
            b, a = self.lin(m.in_proj_b, x), self.lin(m.in_proj_a, x)
        z = z.reshape(B, S, m.num_v_heads, m.head_v_dim)
        conv_in = mx.concatenate([s["conv"], qkv], axis=1)
        conv_out = nn.silu(m.conv1d(conv_in))
        q, k, v = [t.reshape(B, S, h, d) for t, h, d in zip(
            mx.split(conv_out, [m.key_dim, 2 * m.key_dim], -1),
            [m.num_k_heads, m.num_k_heads, m.num_v_heads], [m.head_k_dim, m.head_k_dim, m.head_v_dim])]
        q, k = normalize_qk(q, k, inv_scale=m.head_k_dim ** -0.5, eps=1e-6)
        beta = mx.sigmoid(b)
        g = compute_g(m.A_log, a, m.dt_bias)
        y, S_commit = gdn_step(q, k, v, g, beta, s["prev"], s["nrep"], s["S"])
        out = self.lin(m.out_proj, m.norm(y, z).reshape(B, S, -1))
        return out, {"conv_in": conv_in, "S": S_commit, "cur": (q, k, v, g, beta)}

    def moe(self, m, x, inv=True, f=None):
        if f is not None:
            router, seg = f["gate"](x)
            sg, su = f["shared"](x)
        else:
            router, seg = self.lin(m.gate, x, inv), self.lin(m.shared_expert_gate, x, inv)
            sg, su = self.lin(m.shared_expert.gate_proj, x, inv), self.lin(m.shared_expert.up_proj, x, inv)
        gates = mx.softmax(router, axis=-1, precise=True)
        k = m.top_k
        inds = mx.argpartition(gates, kth=-k, axis=-1)[..., -k:]
        scores = mx.take_along_axis(gates, inds, axis=-1)
        if m.norm_topk_prob:
            scores = scores / scores.sum(axis=-1, keepdims=True)
        y = (m.switch_mlp(x, inds) * scores[..., None]).sum(axis=-2)
        shared = self.lin(m.shared_expert.down_proj, swiglu(sg, su), inv)
        return y + mx.sigmoid(seg) * shared

    def ffn(self, i, h, f=None):
        """h + MoE(post_attention_layernorm(h)) for the verify rows of main-model block i"""
        if self.RB is not None:
            L = h.shape[1]
            if L <= 8:
                return self.RB[i](h)
            return mx.concatenate([self.RB[i](h[:, j:j + 8]) for j in range(0, L, 8)], axis=1)   # rows are independent
        layer = self.layers[i]
        return h + self.moe(layer.mlp, layer.post_attention_layernorm(h), f=f)

    # ------------------------------------------------------------------ compiled per-layer pieces
    def _gdn_layer_fn(self, i):
        layer, f = self.layers[i], (self.F[i] if self.F is not None else None)

        def fn(x, conv, S_prev, pq, pk, pv, pg, pb, nrep):
            r, ns = self.gdn(layer.linear_attn, layer.input_layernorm(x),
                             {"conv": conv, "S": S_prev, "prev": (pq, pk, pv, pg, pb), "nrep": nrep}, f)
            h = x + r
            x = self.ffn(i, h, f)
            return (x, ns["conv_in"], ns["S"]) + tuple(ns["cur"])
        return mx.compile(fn)

    def _attn_pre_fn(self, m, ln, f, inv, li=None):
        def fn(x, pos):
            xn = ln(x)
            B, L, _ = xn.shape
            if f is not None:
                qg, k, v = f["qkv"](xn)
            else:
                qg, k, v = self.lin(m.q_proj, xn, inv), self.lin(m.k_proj, xn, inv), self.lin(m.v_proj, xn, inv)
            q, gate = mx.split(qg.reshape(B, L, m.n_heads, -1), 2, axis=-1)
            gate = gate.reshape(B, L, -1)
            q = m.q_norm(q).transpose(0, 2, 1, 3)
            k = m.k_norm(k.reshape(B, L, m.n_kv, -1)).transpose(0, 2, 1, 3)
            v = v.reshape(B, L, m.n_kv, -1).transpose(0, 2, 1, 3)
            return m.rope(q, offset=pos), m.rope(k, offset=pos), v, gate
        return mx.compile(fn)

    def _attn_pre_raw_fn(self, m, ln, f, inv):
        """_attn_pre_fn without the rotary embedding (the paged backend rotates with the session's own)"""
        def fn(x):
            xn = ln(x)
            B, L, _ = xn.shape
            if f is not None:
                qg, k, v = f["qkv"](xn)
            else:
                qg, k, v = self.lin(m.q_proj, xn, inv), self.lin(m.k_proj, xn, inv), self.lin(m.v_proj, xn, inv)
            q, gate = mx.split(qg.reshape(B, L, m.n_heads, -1), 2, axis=-1)
            gate = gate.reshape(B, L, -1)
            q = m.q_norm(q).transpose(0, 2, 1, 3)
            k = m.k_norm(k.reshape(B, L, m.n_kv, -1)).transpose(0, 2, 1, 3)
            v = v.reshape(B, L, m.n_kv, -1).transpose(0, 2, 1, 3)
            return q, k, v, gate
        return mx.compile(fn)

    def _attn_post_fn(self, m, mlp, post_ln, f, inv, li=None):
        def fn(x, o, gate):
            B, L, _ = x.shape
            h = x + self.lin(m.o_proj, o.transpose(0, 2, 1, 3).reshape(B, L, -1) * mx.sigmoid(gate), inv)
            if li is not None:                       # main-model block li
                return self.ffn(li, h, f)
            return h + self.moe(mlp, post_ln(h), inv=inv, f=f)
        return mx.compile(fn)

    def _cfn(self, key, make):
        if key not in self._cc:
            self._cc[key] = make()
        return self._cc[key]

    def attn_core(self, m, q, k, v, s, pos, S, mask, exact_pos=None):
        L = q.shape[2]
        p1 = pos.reshape(1)
        K = mx.slice_update(s[0], k, p1, axes=(2,))
        V = mx.slice_update(s[1], v, p1, axes=(2,))
        if exact_pos is None:
            o = mx.fast.scaled_dot_product_attention(q, K[:, :, :S], V[:, :, :S], scale=m.scale, mask=mask)
        else:
            o = mx.concatenate([mx.fast.scaled_dot_product_attention(
                q[:, :, i:i + 1], K[:, :, :exact_pos + 1 + i], V[:, :, :exact_pos + 1 + i], scale=m.scale)
                for i in range(L)], axis=2)
        return o, (K, V)

    def main_pass_compiled(self, inp, pos, S, st, exact_pos=None, logprobs=False):
        x = self.body.embed_tokens(inp[None])
        L = inp.shape[0]
        mask = self.mask(pos, L, S)
        new = []
        for i, (layer, s) in enumerate(zip(self.layers, st)):
            if layer.is_linear:
                out = self._cfn(("gdn", i), lambda: self._gdn_layer_fn(i))(
                    x, s["conv"], s["S"], *s["prev"], s["nrep"])
                x = out[0]
                new.append({"conv_in": out[1], "S": out[2], "cur": tuple(out[3:])})
            elif hasattr(s, "attend"):            # the long path's paged store: rows appended in place
                f = self.F[i] if self.F is not None else None
                m = layer.self_attn
                q, k, v, gate = self._cfn(("apre_raw", i), lambda: self._attn_pre_raw_fn(m, layer.input_layernorm, f,
                                                                                         True))(x)
                rope = s.rope_override or m.rope          # this session's YaRN, else the model's RoPE
                q, k = rope(q, offset=s.offset), rope(k, offset=s.offset)    # row 0 sits at the store's end
                o = paged_attend(s, q, k, v, m.scale, rope, self.paged_fused)
                x = self._cfn(("apost", i), lambda: self._attn_post_fn(m, layer.mlp, layer.post_attention_layernorm,
                                                                         f, True, i))(x, o, gate)
                new.append(s)
            else:
                f = self.F[i] if self.F is not None else None
                m = layer.self_attn
                q, k, v, gate = self._cfn(("apre", i), lambda: self._attn_pre_fn(m, layer.input_layernorm, f, True,
                                                                                 i))(x, pos)
                o, kv = self.attn_core(m, q, k, v, s, pos, S, mask, exact_pos)
                x = self._cfn(("apost", i), lambda: self._attn_post_fn(m, layer.mlp, layer.post_attention_layernorm,
                                                                         f, True, i))(x, o, gate)
                new.append(kv)
        if logprobs:
            hn, p = self._cfn(("head_lp",), lambda: mx.compile(self._head_lp_fn))(x)
        else:
            hn, p = self._cfn(("head",), lambda: mx.compile(self._head_fn))(x)
        return (x if self.mtp_hidden == "pre" else hn), p, new

    def _head_lp_fn(self, x):
        hn = self.body.norm(x)
        logits = self.lin(self.lm.lm_head, hn)[0]
        return hn, logits - mx.logsumexp(logits, axis=-1, keepdims=True)     # as generate_step, row by row

    def _head_fn(self, x):
        hn = self.body.norm(x)
        logits = self.lin(self.lm.lm_head, hn)[0]
        # exactly mlx-lm's greedy path: argmax of logprobs = logits - logsumexp (bf16), row by row
        return hn, mx.argmax(logits - mx.logsumexp(logits, axis=-1, keepdims=True), axis=-1).astype(mx.int32)

    def mtp_pass_compiled(self, hid, toks, pos, S, mkv, smp=None, causal=None):
        causal = self._mtp_causal if causal is None else causal
        hd = self.head
        blk = hd.layers[0]
        m = blk.self_attn
        z = self._cfn(("mfuse",), lambda: mx.compile(lambda e, h: hd.fuse(e, h)))(self.body.embed_tokens(toks[None]), hid)
        q, k, v, gate = self._cfn(("mpre",), lambda: self._attn_pre_fn(m, blk.input_layernorm, None, False))(z, pos)
        b = self._mtp_base                      # paged backend: the head's K/V holds positions [b, b + window + slack)
        pr, Sr = (pos - b, S - b) if b else (pos, S)
        o, mkv = self.attn_core(m, q, k, v, mkv, pr, Sr, "causal" if causal else self.mask(pr, toks.shape[0], Sr))
        out = self._cfn(("mpost",), lambda: self._attn_post_fn(m, blk.mlp, blk.post_attention_layernorm, None,
                                                                False))(z, o, gate)

        if smp is not None:                     # the proposal: the sampler applied to the head's logprobs
            def lp_fn(out):
                lg = self.draft_lm(hd.norm(out))[0]
                return lg - mx.logsumexp(lg, axis=-1, keepdims=True)
            return out, smp.scaled(self._cfn(("mdraft_lp",), lambda: mx.compile(lp_fn))(out)), mkv

        def draft_fn(out):
            best = mx.argmax(self.draft_lm(hd.norm(out))[0], axis=-1).astype(mx.int32)
            return self.draft_ids[best] if self.draft_ids is not None else best
        best = self._cfn(("mdraft",), lambda: mx.compile(draft_fn))(out)
        return out, best, mkv

    # ------------------------------------------------------------------ main model / MTP passes
    def main_pass(self, inp, pos, S, st, exact_pos=None):
        x = self.body.embed_tokens(inp[None])
        L = inp.shape[0]
        mask = self.mask(pos, L, S)
        new = []
        for i, (layer, s) in enumerate(zip(self.layers, st)):
            f = self.F[i] if self.F is not None else None
            xn = layer.input_layernorm(x)
            if layer.is_linear:
                r, ns = self.gdn(layer.linear_attn, xn, s, f)
            else:
                r, ns = self.attn(layer.self_attn, xn, s, pos, S, mask, f=f, exact_pos=exact_pos)
            h = x + r
            x = self.ffn(i, h, f)
            new.append(ns)
        hn = self.body.norm(x)
        logits = self.lin(self.lm.lm_head, hn)
        return (x if self.mtp_hidden == "pre" else hn), logits[0], new

    def mtp_pass(self, hid, toks, pos, S, mkv, smp=None, causal=None):
        """hid [1, L, H] (already in the form the head takes), toks int [L] -> block output, draft ids [L], cache
        (smp: the proposal's scaled logprobs [L, Vd] instead of draft ids)"""
        causal = self._mtp_causal if causal is None else causal
        if self.compiled:
            return self.mtp_pass_compiled(hid, toks, pos, S, mkv, smp, causal)
        hd = self.head
        blk = hd.layers[0]
        z = hd.fuse(self.body.embed_tokens(toks[None]), hid)
        r, mkv = self.attn(blk.self_attn, blk.input_layernorm(z), mkv, pos, S,
                           "causal" if causal else self.mask(pos, toks.shape[0], S), inv=False)
        h = z + r
        out = h + self.moe(blk.mlp, blk.post_attention_layernorm(h), inv=False)
        if smp is not None:
            lg = self.draft_lm(hd.norm(out))[0]
            return out, smp.scaled(lg - mx.logsumexp(lg, axis=-1, keepdims=True)), mkv
        best = mx.argmax(self.draft_lm(hd.norm(out))[0], axis=-1).astype(mx.int32)
        if self.draft_ids is not None:
            best = self.draft_ids[best]
        return out, best, mkv

    def main_hidden_for_mtp(self, h):
        return h if self.mtp_hidden == "pre" else self.body.norm(h)

    def chain_hidden_for_mtp(self, g):
        return g if self.chain_hidden == "pre" else self.head.norm(g)

    def chain(self, g_last, d1, pos0, S, mkv):
        """k-1 chained 1-token MTP passes; g_last [1,1,H] = MTP block output that produced d1 at position pos0-1"""
        drafts = [d1]
        for j in range(1, self.k):
            g_last, best, mkv = self.mtp_pass(self.chain_hidden_for_mtp(g_last), drafts[-1].reshape(1),
                                              pos0 + (j - 1), S, mkv)
            drafts.append(best[0])
        return drafts, mkv

    def chain_sampled(self, g_last, sq1, pos0, S, mkv, key):
        """drafts sampled from the head: d1 from sq1 [Vd] (scaled proposal logprobs), then k-1 chained passes.
        Returns (drafts, q [k, Vd] fp32 proposal probabilities, qi [k] indices of the drafts in q, mkv)"""
        smp = self.sampling
        keys = mx.random.split(key, self.k)
        ids = self.draft_ids
        sq, drafts, qs, qis = sq1, [], [], []
        for j in range(self.k):
            if j:
                g_last, sqs, mkv = self.mtp_pass(self.chain_hidden_for_mtp(g_last), drafts[-1].reshape(1),
                                                 pos0 + (j - 1), S, mkv, smp)
                sq = sqs[0]
            ix = mx.random.categorical(sq, key=keys[j]).astype(mx.int32)
            qis.append(ix)
            qs.append(mx.softmax(sq.astype(mx.float32), axis=-1))
            drafts.append(ids[ix] if ids is not None else ix)
        return drafts, mx.stack(qs), mx.stack(qis), mkv

    def _trim_snaps(self, snaps):
        return retained_snapshots(snaps, self.prefill_step, self.keep_snapshots, self.keep_early)

    def _prefill_chunk(self, x, cache):
        """The main model over one prompt chunk x [1, n] (K/V and states written into cache) -> pre-norm hidden
        [1, n, H]. The same ops as the package's Body.__call__ (identical results), but evaluated every
        prefill_eval_every blocks: in one graph per chunk every delta-rule block's conv input (2,051 x 8,192 values;
        the conv-state tail is a lazy slice of it that only the final eval reaches) and the blocks' transients stay
        alive to the end of the chunk."""
        body = self.body
        every = self.prefill_eval_every
        if not every or not (hasattr(body, "fa_idx") and hasattr(body, "ssm_idx")):
            captured = []
            orig_norm = body.norm

            class Grab(nn.Module):
                def __call__(self_, h):
                    captured.append(h)
                    return orig_norm(h)
            body.norm = Grab()
            try:
                self.model(x, cache=cache)
            finally:
                body.norm = orig_norm
            h = captured.pop()
            mx.eval(h, [c.state for c in cache])
            return h
        h = body.embed_tokens(x)
        fa_mask = create_attention_mask(h, cache[body.fa_idx])
        ssm_mask = create_ssm_mask(h, cache[body.ssm_idx])
        n = len(self.layers)
        rows, keys = x.shape[1], cache[body.fa_idx].offset + x.shape[1]
        pad = self.prefill_pad_keys and 8 < rows < 1024 and keys >= self.prefill_pad_keys
        g = self._sdpa_globals() if pad else None
        orig = g.get("scaled_dot_product_attention") if g is not None else None
        if orig is not None and getattr(orig, "_nx2_padded", False):    # installed for good (install_padded_sdpa)
            orig = None
        if orig is not None:                         # a short chunk over a long history: fused attention (see attr)
            g["scaled_dot_product_attention"] = _padded_sdpa(orig)
            self.padded_chunks += 1
        try:
            for i, (layer, c) in enumerate(zip(self.layers, cache)):
                h = layer(h, mask=ssm_mask if layer.is_linear else fa_mask, cache=c)
                if (i + 1) % every == 0 or i == n - 1:
                    mx.eval(h, [cc.state for cc in cache[max(0, i + 1 - every):i + 1]])
        finally:
            if orig is not None:
                g["scaled_dot_product_attention"] = orig
        return h

    def _sdpa_globals(self):
        """the module globals the package's attention resolves scaled_dot_product_attention in (a trust_remote_code
        package is not in sys.modules; the patched attention calls the package class's __call__)"""
        if getattr(self, "_sdpa_g", None) is None:
            for layer in self.layers:
                if layer.is_linear:
                    continue
                for cls in type(layer.self_attn).__mro__:
                    gl = getattr(cls.__dict__.get("__call__"), "__globals__", None)
                    if gl is not None and "scaled_dot_product_attention" in gl:
                        self._sdpa_g = gl
                        break
                break
        return getattr(self, "_sdpa_g", None)

    def _mem(self, label):
        if self.mem_trace is not None:
            self.mem_trace.append((label, mx.get_active_memory() / 1e9, mx.get_peak_memory() / 1e9,
                                   mx.get_cache_memory() / 1e9))
            mx.reset_peak_memory()

    # ------------------------------------------------------------------ prefill + steps
    def prefill(self, prompt: List[int], max_new: int, progress=None):
        """Prefill prompt[:-1] with the model's own forward in mlx-lm's chunks (prefill_step_size, counted from
        position 0: chunk boundaries change the kernels, so they must match a fresh prefill), then MTP over the new
        (hidden, next token) pairs -> first drafts. The last prompt token becomes verify row 0.

        Reuse across requests: at every chunk end that lies on that grid the delta-rule states (fp32) and conv tails
        are snapshotted. A new prompt sharing a prefix with the previous one resumes from the last snapshot inside
        the shared prefix: the attention KV below it is still in the buffers (prefill-written, never overwritten by
        decoding), so the resumed prefill runs exactly the chunks a fresh prefill would run from there, bit for bit.
        Decoded tokens (the previous answer) are never reused: their K/V come from verify rows, not prefill chunks."""
        P = len(prompt)
        assert P >= 2
        step, k = self.prefill_step, self.k
        body_tokens = list(prompt[:-1])
        sess = self.session if self.reuse else None
        snap = None
        taint = sess.get("taint") if sess is not None else None
        if sess is not None and sess["step"] == step:
            c = 0
            for a, b in zip(sess["tokens"], body_tokens):
                if a != b:
                    break
                c += 1
            for sp in sess["snaps"]:
                if not snap_allowed(sp["pos"], step, taint, self._exact):
                    continue
                if sp["pos"] <= c and (snap is None or sp["pos"] > snap["pos"]):
                    snap = sp
        s = snap["pos"] if snap is not None else 0
        # the new session's taint: kept below an off-grid or tainted resume point, cleared by a clean one
        self._taint = None if (s % step == 0 and (taint is None or s <= taint)) else min(
            taint if taint is not None else s, (s // step) * step)
        self.last_reused = s
        self._pending_session = None           # a generation that ended early (exception) left its snapshots here
        if sess is not None and not s:
            self.session = sess = None          # nothing reusable: free its buffers before the new ones are allocated
        self._mem("start")
        cache = self.model.make_cache()
        gdn_i = [i for i, l in enumerate(self.layers) if l.is_linear]
        att_i = [i for i, l in enumerate(self.layers) if not l.is_linear]
        # the decode buffers (prompt + max_new) are allocated first and handed to mlx-lm's KVCache objects, which
        # then write the prefill K/V straight into them: no growing cache, no second copy (memory: one KV, not two)
        first = min(max_new, self.kv_headroom) if self.kv_headroom else max_new
        need = int(math.ceil((P + first + 4 * (k + 1) + 64) / 256) * 256)
        a0 = self.head.layers[0].self_attn
        args = self.lm.args
        n_kv, hd_dim = args.num_key_value_heads, args.head_dim
        emb = self.body.embed_tokens
        kv_dt = getattr(emb, "scales", getattr(emb, "weight", None)).dtype     # the activations' dtype (bf16)
        if s and sess["cap"] >= need:
            cap, bufs, mkv = sess["cap"], list(sess["kv"]), sess["mkv"]
        else:
            cap = need if not s else max(need, sess["cap"])
            bufs = []
            for j in range(len(att_i)):
                Kb, Vb = mx.zeros((1, n_kv, cap, hd_dim), kv_dt), mx.zeros((1, n_kv, cap, hd_dim), kv_dt)
                if s:
                    Kb[:, :, :s] = sess["kv"][j][0][:, :, :s]
                    Vb[:, :, :s] = sess["kv"][j][1][:, :, :s]
                bufs.append((Kb, Vb))
            mkv = (mx.zeros((1, a0.n_kv, cap, a0.head_dim), mx.bfloat16),
                   mx.zeros((1, a0.n_kv, cap, a0.head_dim), mx.bfloat16))
            if s:
                mkv[0][:, :, :s] = sess["mkv"][0][:, :, :s]
                mkv[1][:, :, :s] = sess["mkv"][1][:, :, :s]
        for j, i in enumerate(att_i):
            cache[i].keys, cache[i].values = bufs[j]
            cache[i].offset = s
        del bufs                                # the caches hold the only references: slice writes stay in place
        mx.eval([[cache[i].keys, cache[i].values] for i in att_i], mkv)
        if s:
            for j, i in enumerate(gdn_i):
                cache[i][0], cache[i][1] = snap["conv"][j], snap["S"][j]
        snaps = [sp for sp in sess["snaps"] if sp["pos"] <= s] if s else []
        # the reused K/V now lives in the new buffers (copied, or the same arrays): the session's own copy must not
        # stay alive through this prefill (on a long chat's next turn it is ~22 KB per reused token)
        self.session = sess = None
        self._mem("buffers")
        # MTP prefill pairs (h_t, x_{t+1}) for t = max(s-1, 0) .. P-2, run chunk by chunk right after the main
        # model's chunk that produced h (no prompt-long hidden array; causal SDPA, no L x S mask)
        t0 = max(s - 1, 0)
        use_mtp = not (self.draft in ("none", "random") or k == 0)
        kw = {"smp": self.sampling} if self._sdraft else {}
        h_prev = snap.get("h") if s else None  # pre-norm hidden at s-1 (the pair that straddles the resume point;
                                                # None after a reply snapshot: that pair's head K/V came from decoding)
        g = res = None
        self._mtp_causal = True                 # prefill MTP chunks: queries [c0, c1) over keys [0, c1)
        try:
            at = s
            marks = sorted(m for m in self.exact_marks if s < m < P - 1) if self._exact else []
            while at < P - 1:
                n = min(step - at % step, P - 1 - at)     # back on the grid after an off-grid resume
                for m in marks:                           # (sampled) a chunk also ends at each mark
                    if at < m < at + n:
                        n = m - at
                        break
                hc = self._prefill_chunk(mx.array(body_tokens[at:at + n])[None], cache)
                self._mem(f"main {at + n}")
                if use_mtp:
                    hs = mx.concatenate([h_prev, hc], axis=1) if h_prev is not None else hc
                    c0 = at - 1 if h_prev is not None else at
                    hm = self.main_hidden_for_mtp(hs)
                    toks = mx.array(prompt[c0 + 1:at + n + 1], dtype=mx.int32)
                    # only the last pair's block output and draft are used: every other pair needs just the head's
                    # K/V (its attention over the prompt, MoE and draft logits are never computed for them); the
                    # last pair runs alone (one query row; drafts only, so the kernel change cannot alter output)
                    if at + n < P - 1 or hm.shape[1] == 1:
                        g, res, mkv = self.mtp_pass(hm, toks, mx.array(c0, dtype=mx.int32), at + n, mkv, **kw)
                    else:
                        _, _, mkv = self.mtp_pass(hm[:, :-1], toks[:-1], mx.array(c0, dtype=mx.int32), at + n - 1,
                                                  mkv, **kw)
                        mx.eval(mkv)
                        g, res, mkv = self.mtp_pass(hm[:, -1:], toks[-1:], mx.array(at + n - 1, dtype=mx.int32),
                                                    at + n, mkv, **kw)
                    mx.eval(mkv, g, res) if at + n >= P - 1 else mx.eval(mkv)
                    h_prev = None
                at += n
                if at % step == 0 or (self._exact and (at == P - 1 or at in marks)):   # grid, or (sampled) an exact point
                    if at % step:
                        self._taint = min(self._taint if self._taint is not None else at, (at // step) * step)
                    snaps.append({"pos": at, "conv": [cache[i][0] for i in gdn_i], "S": [cache[i][1] for i in gdn_i],
                                  "h": mx.contiguous(hc[:, -1:])})
                    mx.eval(snaps[-1]["h"])
                    snaps[:] = self._trim_snaps(snaps)    # the early ones + the last ones (64 MB each)
                del hc
                if progress:
                    try:
                        progress(at, P)
                    except BaseException:   # cancelled mid-prefill: the prefix done so far stays reusable
                        self.session = {"tokens": body_tokens, "snaps": list(snaps), "cap": cap, "step": step,
                                        "kv": [(cache[i].keys, cache[i].values) for i in att_i], "mkv": mkv}
                        raise
                self._mem(f"mtp {at}")
        finally:
            self._mtp_causal = False
        snaps = self._trim_snaps(snaps) if self.keep_snapshots else []
        if use_mtp and g is None and h_prev is not None:   # resumed exactly at P-1: the straddling pair alone
            self._mtp_causal = True
            g, res, mkv = self.mtp_pass(self.main_hidden_for_mtp(h_prev), mx.array(prompt[t0 + 1:t0 + 2], dtype=mx.int32),
                                        mx.array(t0, dtype=mx.int32), t0 + 1, mkv, **kw)
            self._mtp_causal = False
        self.session = None                    # rebuilt when generation ends (it must hold the final buffers)
        self.cap = cap
        st = []
        for i, (layer, c) in enumerate(zip(self.layers, cache)):
            if layer.is_linear:
                m = layer.linear_attn
                Hk, Hv, Dk, Dv = m.num_k_heads, m.num_v_heads, m.head_k_dim, m.head_v_dim
                L = k + 1
                dummy = (mx.zeros((1, L, Hk, Dk), mx.bfloat16), mx.zeros((1, L, Hk, Dk), mx.bfloat16),
                         mx.zeros((1, L, Hv, Dv), mx.bfloat16), mx.zeros((1, L, Hv), mx.float32),
                         mx.zeros((1, L, Hv), mx.bfloat16))
                st.append({"conv": c[0], "S": c[1], "prev": dummy, "nrep": mx.zeros((1,), mx.int32)})
            else:
                st.append((c.keys, c.values))       # the decode buffers themselves (prefill wrote into them)
        del cache
        pos = mx.array(P - 1, dtype=mx.int32)
        zero = mx.array(0, dtype=mx.int32)
        q = qi = None
        if not use_mtp:
            drafts = [zero] * k
        elif self._sdraft:                    # drafts sampled from the head (key from _generate)
            drafts, q, qi, mkv = self.chain_sampled(g[:, -1:], res[-1], pos, P - 1 + k, mkv, self._prefill_key)
        else:
            drafts, mkv = self.chain(g[:, -1:], res[-1], pos, P - 1 + k, mkv)
        inp = mx.concatenate([mx.array([prompt[-1]], dtype=mx.int32), mx.stack(drafts)]) if k else \
            mx.array([prompt[-1]], dtype=mx.int32)
        state = {"inp": inp, "pos": pos, "st": st, "mkv": mkv, "q": q, "qi": qi}
        mx.eval(state["inp"], state["st"], state["mkv"], *([q, qi] if q is not None else []))
        self._pending_session = {"tokens": body_tokens, "snaps": snaps, "cap": cap, "step": step, "att_i": att_i,
                                 "taint": self._taint}
        return state

    def step(self, state, ub: int, exact_pos: Optional[int] = None, force=None):
        """one speculative step. ub = Python upper bound of state['pos'] (exact_pos: its known value, row-exact
        attention). force: tokens rows 0..j-1 output instead of their own prediction (the thinking budget's close,
        fed as this step's inputs after the pending token: state['inp'] = [pending, force[0], ...]); row j, if any,
        then outputs a token from its own distribution (greedy: its argmax; sampled: drawn from it, as a bonus row),
        and the step keeps j drafts. Returns (new_state, preds [k+1], n_acc)"""
        k = self.k
        inp, pos = state["inp"], state["pos"]
        L = inp.shape[0]                       # k+1 rows for an MTP step; 1 + suffix length for a suffix step
        nd = L - 1
        S = ub + L
        smp = self.sampling
        if self.compiled:
            h, p, new = self.main_pass_compiled(inp, pos, S, state["st"], exact_pos, logprobs=smp is not None)
        else:
            h, logits, new = self.main_pass(inp, pos, S, state["st"], exact_pos)
            # exactly mlx-lm's path: logprobs = logits - logsumexp (bf16), row by row; greedy = their argmax
            p = logits - mx.logsumexp(logits, axis=-1, keepdims=True)
            if smp is None:
                p = mx.argmax(p, axis=-1).astype(mx.int32)
        key = kd = None
        sdraft = smp is not None and self._sdraft and k and self.draft != "none" and not state.get("suffix")
        pres = smp.presence if smp is not None else 0.0
        if pres:                              # presence penalty (vLLM semantics): this reply's tokens so far, row by row
            seen = state.get("seen")
            if seen is None:
                seen = mx.zeros((p.shape[-1],), mx.float32)
            p = presence_rows(p, inp, seen, pres)
        if force is not None:                # forced outputs, then one token of the model's own (if a row is left)
            j = min(len(force), L)
            fz = mx.array(list(force)[:j], dtype=mx.int32)
            if smp is not None:
                if sdraft:
                    key, sk, kd = mx.random.split(state["key"], 3)
                else:
                    key, sk = mx.random.split(state["key"])
                free = (mx.random.categorical(smp.scaled(p[j:j + 1]), key=sk).astype(mx.int32) if j < L else None)
            else:
                free = p[j:j + 1] if j < L else None
            p = fz if free is None else mx.concatenate([fz, free, mx.zeros((L - j - 1,), mx.int32)])
            a = mx.array(min(j, L - 1), dtype=mx.int32)
        elif smp is not None:                # p: logprobs [L, V] -> this step's tokens and accepted count
            if sdraft:
                key, sk, kd = mx.random.split(state["key"], 3)
                p, a = sample_step(smp.scaled(p), inp, sk, q=state["q"], qi=state["qi"], ids=self.draft_ids)
            else:
                key, sk = mx.random.split(state["key"])
                p, a = sample_step(smp.scaled(p), inp, sk)
        elif nd:
            match = (inp[1:] == p[:-1]).astype(mx.int32)
            a = mx.cumprod(match).sum()
        else:
            a = mx.array(0, dtype=mx.int32)
        new_pos = pos + a + 1
        SM = ub + L + k                        # MTP positions written up to the next step's drafts
        q = qi = None
        if self.draft == "random" and k:      # timing only: random drafts (diverse experts), almost always rejected
            V = self.lm.args.vocab_size
            drafts, mkv = list(mx.random.randint(0, V, (k,), dtype=mx.int32)), state["mkv"]
        elif self.draft == "none" or k == 0:
            drafts, mkv = [mx.array(0, dtype=mx.int32)] * k, state["mkv"]
        elif sdraft:
            g, sqs, mkv = self.mtp_pass(h, p, pos, SM, state["mkv"], smp)
            drafts, q, qi, mkv = self.chain_sampled(mx.take(g, a.reshape(1), axis=1),
                                                    mx.take(sqs, a.reshape(1), axis=0)[0], new_pos, SM, mkv, kd)
        else:
            # MTP over the k+1 pairs (h_i, p_i): positions pos .. pos+k; pair a (the last valid one) drafts next
            g, best, mkv = self.mtp_pass(h, p, pos, SM, state["mkv"])
            d1 = best[a]
            drafts, mkv = self.chain(mx.take(g, a.reshape(1), axis=1), d1, new_pos, SM, mkv)
        nxt = p[a].reshape(1)
        inp_next = mx.concatenate([nxt, mx.stack(drafts)]) if k else nxt
        st = []
        for layer, ns in zip(self.layers, new):
            if layer.is_linear:
                ci = ns["conv_in"]
                conv = mx.slice(ci, (a + 1).reshape(1), axes=(1,), slice_size=(ci.shape[0], 3, ci.shape[2]))
                st.append({"conv": conv, "S": ns["S"], "prev": ns["cur"], "nrep": (a + 1).reshape(1), "conv_in": ci})
            else:
                st.append(ns)
        out = {"inp": inp_next, "pos": new_pos, "st": st, "mkv": mkv, "key": key, "q": q, "qi": qi}
        if pres:                              # tokens p[:a+1] emitted; _keep_rows recomputes from seen0 if it keeps fewer
            out.update(seen=presence_seen(seen, p, a + 1), seen0=seen, out=p)
        return out, p, a

    def _keep_rows(self, state, m: int, pos: int):
        """the state a step returned, as if it had kept only its first m rows (m tokens emitted): the delta-rule
        layers commit m rows (conv tail and replay count), the next row-0 position is pos (exact)"""
        st = []
        for layer, x in zip(self.layers, state["st"]):
            if layer.is_linear:
                ci = x["conv_in"]
                conv = mx.slice(ci, mx.array([m], dtype=mx.int32), axes=(1,), slice_size=(ci.shape[0], 3, ci.shape[2]))
                st.append(dict(x, conv=conv, nrep=mx.array([m], dtype=mx.int32)))
            else:
                st.append(x)
        if "seen0" in state:                  # presence penalty: only the m kept tokens were emitted
            state = dict(state, seen=presence_seen(state["seen0"], state["out"], m))
        return dict(state, st=st, pos=mx.array(pos, dtype=mx.int32), q=None, qi=None)

    @staticmethod
    def _force_inputs(pending: int, forced, L: int):
        """a forced step's input rows: the pending token, then the forced tokens (zeros fill unused rows)"""
        inp = [pending] + list(forced)[:L - 1]
        return mx.array(inp + [0] * (L - len(inp)), dtype=mx.int32)

    def kv_bytes_per_token(self) -> int:
        """bytes of decode K/V per position: the main model's attention blocks + the MTP head"""
        a, a0 = self.lm.args, self.head.layers[0].self_attn
        n_att = sum(1 for l in self.layers if not l.is_linear)
        return 2 * (n_att * a.num_key_value_heads * a.head_dim + a0.n_kv * a0.head_dim) * 2

    def _grow(self, state, need: int):
        """Grow the decode K/V buffers (main attention blocks + MTP head) to >= need positions. Called with no step
        in flight. One block at a time, each evaluated before the next: the copy's transient is one block's buffers,
        not the whole K/V. Kernels see the same slices as before (keys [0, S)), so results do not change."""
        cap = int(math.ceil(need / 256) * 256)
        st = state["st"]
        for i, layer in enumerate(self.layers):
            if not layer.is_linear:
                st[i] = self._grow_pair(st[i], cap)
        state["mkv"] = self._grow_pair(state["mkv"], cap)
        self.cap = cap
        self.grow_events += 1
        return state

    @staticmethod
    def _grow_pair(kv, cap):
        n = cap - kv[0].shape[2]
        if n <= 0:
            return kv
        out = tuple(mx.concatenate([A, mx.zeros(A.shape[:2] + (n,) + A.shape[3:], A.dtype)], axis=2) for A in kv)
        mx.eval(out)
        return out

    def _store_session(self, state):
        ps = getattr(self, "_pending_session", None)
        self._pending_session = None           # its snapshots must not outlive this generation (reuse off: 128 MB)
        if ps is None or not self.reuse:
            self.session = None
            return
        kv = [state["st"][i] for i in ps["att_i"]]
        cap = kv[0][0].shape[2] if kv else ps["cap"]
        self.session = {"tokens": ps["tokens"], "snaps": ps["snaps"], "cap": cap, "step": ps["step"],
                        "kv": kv, "mkv": state["mkv"], "taint": ps.get("taint")}
        self._pending_session = None

    def paged_start(self, prompt, cache, h_tail, key=None):
        """the decode state of generate_paged: delta-rule states taken from the cache list, the paged stores as they
        are (prefilled up to P-1), the MTP head's window filled from h_tail and its first drafts. Returns (state,
        head K/V capacity, window W). h_tail None (nothing prefilled in this request): an empty window, the first
        step's drafts are a fixed token (rejected), the head starts drafting from the first verify pass"""
        assert self.mtp_hidden == "post"
        P, k = len(prompt), self.k
        L = k + 1
        st = []
        for layer, c in zip(self.layers, cache):
            if layer.is_linear:
                m = layer.linear_attn
                Hk, Hv, Dk, Dv = m.num_k_heads, m.num_v_heads, m.head_k_dim, m.head_v_dim
                dummy = (mx.zeros((1, L, Hk, Dk), mx.bfloat16), mx.zeros((1, L, Hk, Dk), mx.bfloat16),
                         mx.zeros((1, L, Hv, Dv), mx.bfloat16), mx.zeros((1, L, Hv), mx.float32),
                         mx.zeros((1, L, Hv), mx.bfloat16))
                st.append({"conv": c[0], "S": c[1], "prev": dummy, "nrep": mx.zeros((1,), mx.int32)})
            else:
                assert c.offset == P - 1, (c.offset, P)
                st.append(c)
        # the MTP head's window: pairs (h_t, x_{t+1}) for t = P-1-W .. P-2 in its own K/V buffer (positions relative
        # to _mtp_base; RoPE at the absolute positions)
        W = min(self.mtp_window, h_tail.shape[1], P - 1) if h_tail is not None else 0
        base = P - 1 - W
        a0 = self.head.layers[0].self_attn
        cap = self.mtp_window + 2048
        mkv = (mx.zeros((1, a0.n_kv, cap, a0.head_dim), mx.bfloat16),
               mx.zeros((1, a0.n_kv, cap, a0.head_dim), mx.bfloat16))
        self._mtp_base, self._mtp_causal = base, True
        hm = h_tail[:, h_tail.shape[1] - W:] if W else None
        g = res = None
        try:
            for c0 in range(0, W, 2048):
                n = min(2048, W - c0)
                toks = mx.array(prompt[base + c0 + 1:base + c0 + n + 1], dtype=mx.int32)
                last = c0 + n >= W
                if not last or n == 1:
                    g, res, mkv = self.mtp_pass(hm[:, c0:c0 + n], toks, mx.array(base + c0, dtype=mx.int32),
                                                base + c0 + n, mkv)
                else:                   # the last pair alone (one query row), the others only write their K/V
                    _, _, mkv = self.mtp_pass(hm[:, c0:c0 + n - 1], toks[:-1], mx.array(base + c0, dtype=mx.int32),
                                              base + c0 + n - 1, mkv)
                    mx.eval(mkv)
                    g, res, mkv = self.mtp_pass(hm[:, c0 + n - 1:c0 + n], toks[-1:],
                                                mx.array(base + c0 + n - 1, dtype=mx.int32), base + c0 + n, mkv)
                mx.eval(mkv, g, res) if last else mx.eval(mkv)
        finally:
            self._mtp_causal = False
        del hm
        pos = mx.array(P - 1, dtype=mx.int32)
        if k and g is None:
            drafts = [mx.array(0, dtype=mx.int32)] * k
            inp = mx.concatenate([mx.array([prompt[-1]], dtype=mx.int32), mx.stack(drafts)])
        elif k:
            drafts, mkv = self.chain(g[:, -1:], res[-1], pos, P - 1 + k, mkv)
            inp = mx.concatenate([mx.array([prompt[-1]], dtype=mx.int32), mx.stack(drafts)])
        else:
            inp = mx.array([prompt[-1]], dtype=mx.int32)
        state = {"inp": inp, "pos": pos, "st": st, "mkv": mkv, "q": None, "qi": None, "key": key}
        mx.eval(state["inp"], state["mkv"])
        return state, cap, W

    def generate_paged(self, prompt, cache, h_tail, max_new, on_token=None, stop_ids=(), sampling=None, seed=None,
                       think_budget=None):
        """Speculative decoding on the long path (the paged stores). cache: the model's cache list after a prefill of
        prompt[:-1] (paged stores for the attention blocks, ArraysCache for the delta-rule blocks), used in place;
        h_tail [1, W, H]: the hidden states the MTP head takes (main_hidden_for_mtp form: the model body's output for
        mtp_hidden "post") of the last W positions before P-1, or None (an empty window); the head attends to at most
        mtp_window positions in its own dense K/V, so drafts only: lossless. Steps are synchronous in the stores: the k+1 verify
        rows are appended, the accepted count read, the rejected rows trimmed before the next step's appends; the
        next step's graph is built while the GPU still drafts. Greedy drafts; sampling None: greedy verify, else
        speculative sampling with mx.random.key(seed), exact to the verify pass's distributions. on_token(tokens)
        runs between steps (no step in flight in the stores: they may be grown there) and returns True to stop.
        think_budget (N, end_id, close tokens): as in generate(): the step that reaches N thinking tokens keeps only
        those rows, the close follows as the next step's forced outputs. After the call: self.budget_hit,
        self.thinking_tokens. Returns (tokens, accepted per step, info {"steps", "window"})."""
        assert self.compiled, "the paged backend runs the compiled step"
        bud = think_budget if (think_budget and think_budget[0] > 0) else None
        self.budget_hit, self.thinking_tokens = False, None
        P, k = len(prompt), self.k
        L = k + 1
        self.sampling = sampling
        self._sdraft = False
        key = None
        if sampling is not None:
            key = mx.random.key(seed if seed is not None else int.from_bytes(os.urandom(4), "little"))
        try:
            state, cap, W = self.paged_start(prompt, cache, h_tail, key)
            h_tail = None                       # the window is in the head's K/V: free the hidden states
            paged = [c for c in state["st"] if hasattr(c, "attend")]
            known_pos, out, accepted, stop = P - 1, [], [], set(stop_ids)
            close, thinking = [], bud is not None          # the forced close still to emit; budget still open
            loop = ThinkLoop() if bud is not None and THINK_LOOP else None
            while len(out) < max_new:
                if known_pos + L + k + 64 - self._mtp_base > cap:      # slide the head's window
                    d = known_pos - self.mtp_window - self._mtp_base
                    K, V = state["mkv"]
                    pad = mx.zeros(K.shape[:2] + (d,) + K.shape[3:], K.dtype)
                    state["mkv"] = (mx.concatenate([K[:, :, d:], pad], axis=2),
                                    mx.concatenate([V[:, :, d:], pad], axis=2))
                    mx.eval(state["mkv"])
                    del K, V
                    self._mtp_base += d
                rows = state["inp"].shape[0]
                force = None
                if close:                       # the thinking budget's close: this step's forced outputs
                    force = close[:min(len(close), L)]
                    state["inp"] = self._force_inputs(out[-1], close, L)
                    close = close[L:] if len(force) == L else []
                tm = time.perf_counter() if self.paged_timing is not None else None
                state, p, a = self.step(state, known_pos, None, force=force)
                mx.async_eval(p, a, state["inp"], state["mkv"], [x for x in state["st"] if isinstance(x, dict)])
                if tm is not None:
                    tb = time.perf_counter()
                n = int(a.item()) + 1           # the verify and the sampling are done; the drafts may still run
                if tm is not None:
                    tw = time.perf_counter()
                toks, cut = p[:n].tolist(), False
                if thinking:                    # thinking budget: closed by the model, or cut at N tokens
                    room = bud[0] - len(out)
                    if bud[1] in toks[:room]:
                        thinking, self.thinking_tokens = False, len(out) + toks.index(bud[1])
                    else:
                        if loop is not None and loop.feed(toks[:room]):   # a repeating trace closes after this step
                            room = min(room, len(toks))
                            bud = (len(out) + room, bud[1], bud[2])
                        if len(toks) >= room:
                            toks, n, cut, thinking = toks[:room], room, True, False
                            self.budget_hit, self.thinking_tokens = True, bud[0]
                            close = list(bud[2])
                if rows - n:
                    for c in paged:             # the rejected rows leave the stores (O(1), pages stay valid)
                        c.trim(rows - n)
                if cut:                         # the delta-rule layers commit only the kept rows
                    state = self._keep_rows(state, n, known_pos + n)
                accepted.append(n - 1)
                known_pos += n
                done = False
                for j, tk in enumerate(toks):
                    if tk in stop:
                        toks, done = toks[:j + 1], True
                        break
                out.extend(toks)
                if tm is not None:
                    self.paged_timing.append((tb - tm, tw - tb, time.perf_counter() - tw))
                if (on_token and on_token(toks)) or done:
                    break
            mx.eval(state["inp"], state["mkv"])     # nothing left in flight when the caller takes the stores
        finally:
            self.sampling = None
            self._mtp_base = 0
            self._mtp_causal = False
        return out[:max_new], accepted, {"steps": len(accepted), "window": W}

    def drop_head_graphs(self):
        """forget the compiled MTP-head graphs (they hold the head's arrays): before its weights are freed or
        replaced; they are traced again on first use"""
        for key in [kk for kk in self._cc if kk[0] in ("mfuse", "mpre", "mpost", "mdraft", "mdraft_lp")]:
            del self._cc[key]

    def _gdn_view(self, state):
        """the delta-rule part of a step's state (what a reply snapshot needs). Never the attention K/V: a second
        reference to those buffers would stop the next step's in-place writes (a full copy of the K/V per step)."""
        return {"st": [e if layer.is_linear else None for layer, e in zip(self.layers, state["st"])]}

    def _reply_snapshot(self, state, prompt, out, pos, r):
        """(sampled) a snapshot at the end of the reply, `pos` = len(prompt) - 1 + len(out) processed tokens, inside the
        step whose state is given (its first r rows are the reply's last processed tokens). The attention K/V of
        those positions are in the buffers (later steps write only past them); the delta-rule state is that step's
        committed state with its first r rows replayed (gdn_step with a dummy current row, whose own update is never
        committed), the conv tail the 3 inputs before row r. The session then covers prompt + reply[:-1]."""
        ps = getattr(self, "_pending_session", None)
        if ps is None:
            return
        st = state["st"]
        conv, S = [], []
        rr = mx.array([r], dtype=mx.int32)
        for i, layer in enumerate(self.layers):
            if not layer.is_linear:
                continue
            e = st[i]
            if "conv_in" not in e:                   # the prefill's state (nothing decoded yet): no reply to keep
                return
            dummy = tuple(mx.zeros_like(a[:, :1]) for a in e["prev"])
            ci = e["conv_in"]
            conv.append(mx.contiguous(ci[:, r:r + 3]))
            S.append(gdn_step(*dummy, e["prev"], rr, e["S"])[1])
        mx.eval(conv, S)
        step = ps["step"]
        ps["snaps"] = self._trim_snaps(ps["snaps"] + [{"pos": pos, "conv": conv, "S": S, "h": None}])
        ps["tokens"] = list(prompt) + list(out[:-1])
        p0 = len(prompt) - 1                     # the reply region starts at the last prompt token (a verify row)
        ps["taint"] = min(ps["taint"] if ps.get("taint") is not None else p0, (p0 // step) * step)

    def generate(self, prompt: List[int], max_new: int, on_token=None, stop_ids=(), progress=None,
                 sampling: Optional[Sampling] = None, seed: Optional[int] = None,
                 sampled_drafts: Optional[bool] = None, suffix: Optional[dict] = None, think_budget=None):
        """tokens after the prompt (max_new, or up to and including the first of stop_ids), plus per-step accepted
        counts. sampling=None: greedy (identical to mlx-lm); else speculative sampling with mx.random.key(seed)
        (seed None: a random one), drafts greedy or sampled from the head (sampled_drafts; None: self.sampled_drafts).
        think_budget (N, end_id, close tokens): the prompt ends inside an open thinking block; if the first N tokens
        do not contain end_id, the close tokens follow the N-th token as if generated (forced outputs of the next
        step, so the caches, delta-rule states and MTP context see them), then decoding goes on. Unchanged otherwise.
        After the call: self.budget_hit, self.thinking_tokens (the thinking length when known)."""
        self._budget = think_budget if (think_budget and think_budget[0] > 0) else None
        self.sampling = sampling
        self._exact = sampling is not None and self.exact_end
        self._sdraft = sampling is not None and (self.sampled_drafts if sampled_drafts is None else sampled_drafts)
        self._sfx_cfg = (self.suffix if suffix is None else suffix) if not self._sdraft else None
        if self._budget is not None:
            self._sfx_cfg = None               # suffix steps would cross the budget unsynchronised
        try:
            return self._generate(prompt, max_new, on_token, stop_ids, progress, seed)
        finally:
            self.sampling = None
            self._sdraft = False
            self._exact = False
            self._budget = None

    def _generate(self, prompt, max_new, on_token, stop_ids, progress, seed):
        key = None
        if self.sampling is not None:
            key = mx.random.key(seed if seed is not None else int.from_bytes(os.urandom(4), "little"))
            if self._sdraft:
                key, self._prefill_key = mx.random.split(key)
        state = self.prefill(prompt, max_new, progress)
        state["key"] = key
        P = len(prompt)
        L = self.k + 1
        known_pos = P - 1          # exact position of the pending token at the oldest unread step
        in_flight = []             # (preds, n_acc, rows, suffix drafts or 0, start time) not yet read
        out, accepted = [], []
        sfx = SuffixDrafter(list(prompt), **self._sfx_cfg) if self._sfx_cfg and self.k else None   # False: off
        self.suffix_stats = sfx.stats if sfx else None
        t_mtp = [None]
        # wall time per phase (t_enc: mx.async_eval, which also blocks while Metal's in-flight command buffers are
        # full, so it includes waiting for the GPU) and the process CPU time of the same phases (all threads)
        self.t_build = self.t_wait = self.t_py = self.t_enc = 0.0
        self.c_py = self.c_enc = 0.0
        self.exact_steps = 0
        self.grow_events = 0

        stop = set(stop_ids)
        done = [False]
        reads = []                 # (sampled, exact_end) the last read steps: (state, row-0 position, emitted tokens)
        bud = getattr(self, "_budget", None)        # (N, end_id, close tokens): the thinking budget
        bst = {"open": bud is not None, "hit": False, "kept": 0, "forced": False}
        loop = ThinkLoop() if bud is not None and THINK_LOOP else None
        self.budget_hit, self.thinking_tokens = False, None

        def read_one():
            nonlocal known_pos, bud
            t = time.perf_counter()
            p0, a0, rows, m_sfx, t_start, st_t = in_flight.pop(0)
            n = int(a0.item()) + 1
            toks = p0[:n].tolist()
            t_end = time.perf_counter()
            self.t_wait += t_end - t
            if sfx is not None:
                if m_sfx:
                    sfx.observe_suffix(m_sfx, n - 1, (t_end - t_start) * 1e3)
                else:
                    if t_mtp[0] is not None:
                        sfx.observe_mtp(n, (t_end - t_mtp[0]) * 1e3)
                    t_mtp[0] = t_end
                sfx.hist.extend(toks)
            if done[0]:
                return
            for j, tk in enumerate(toks):
                if tk in stop:
                    toks, done[0] = toks[:j + 1], True
                    break
            if bst["open"]:                           # thinking budget: closed by the model, or cut at N tokens
                room = bud[0] - len(out)
                if bud[1] in toks[:room]:
                    bst["open"] = False
                    self.thinking_tokens = len(out) + toks.index(bud[1])
                else:
                    if loop is not None and loop.feed(toks[:room]):   # a repeating trace: the budget moves to the
                        room = min(room, len(toks) + sum(x[2] for x in in_flight) + rows_max)  # nearest point no
                        bud = (len(out) + room, bud[1], bud[2])       # in-flight step can overrun
                    if len(toks) >= room and not done[0]:
                        toks, n = toks[:room], room   # this step keeps its first `room` rows; the close follows
                        bst.update(open=False, hit=True, kept=room)
                        self.budget_hit, self.thinking_tokens = True, bud[0]
            out.extend(toks)
            accepted.append(n - 1)
            if self._exact:                           # the reply's end can lie inside one of the last read steps
                reads.append((st_t, known_pos, n))
                del reads[:-2]
            known_pos += n
            if on_token and on_token(toks):       # the callback asks to stop (EOS, stop sequence, cancel)
                done[0] = True

        rows_max = max(L, 16 if sfx is not None else 0)
        while len(out) < max_new and not done[0]:
            if bst["hit"] and not bst["forced"]:      # the budget cut the last (synchronous) step: close thinking
                bst["forced"] = True
                state = self._keep_rows(state, bst["kept"], known_pos)
                close = list(bud[2])
                while close and len(out) < max_new and not done[0]:
                    if known_pos + L + self.k + 64 > self.cap:
                        state = self._grow(state, known_pos + L + self.k + 64 + self.kv_grow)
                    j = min(len(close), L)
                    state["inp"] = self._force_inputs(out[-1], close, L)
                    exact = known_pos if straddles(known_pos + 1, known_pos + L) else None
                    state, p, a = self.step(state, known_pos, exact, force=close[:j])
                    mx.async_eval(p, a, state["inp"], state["pos"], state["st"], state["mkv"],
                                  *[state[n] for n in ("key", "q", "qi") if state.get(n) is not None])
                    in_flight.append((p, a, L, 0, time.perf_counter(), self._gdn_view(state) if self._exact else None))
                    read_one()                        # emits the forced tokens (and the model's next one)
                    close = close[j:] if j == L else []
                continue
            if known_pos + sum(x[2] for x in in_flight) + rows_max + self.k + 64 > self.cap:
                while in_flight:                       # K/V buffers full: drain, then grow them (one block at a time)
                    read_one()
                if len(out) >= max_new or done[0]:
                    break
                state = self._grow(state, known_pos + rows_max + self.k + 64 + self.kv_grow)
            if sfx is not None:                        # a suffix draft (decided on the exact, read state)
                draft = sfx.propose()
                if draft is not None and in_flight:
                    while in_flight:
                        read_one()
                    t_mtp[0] = None
                    if len(out) >= max_new or done[0]:
                        break
                    draft = sfx.propose()
                if draft is not None:
                    draft = draft[:max(1, max_new - len(out) - 1)]
                    rows = 1 + len(draft)
                    # multi-row SDPA is identity-tested only up to 4 query rows (k <= 3); a longer suffix step lost
                    # greedy identity on the real model (3 of 5 short prompts): its rows attend one by one, like
                    # the 1-token decode call
                    exact = known_pos if rows > 4 or straddles(known_pos + 1, known_pos + rows) else None
                    self.exact_steps += exact is not None
                    state["inp"] = mx.array([sfx.hist[-1]] + draft, dtype=mx.int32)
                    state["suffix"] = True
                    t0 = time.perf_counter()
                    state, p, a = self.step(state, known_pos, exact)
                    mx.async_eval(p, a, state["inp"], state["pos"], state["st"], state["mkv"],
                                  *[state[n] for n in ("key", "q", "qi") if state.get(n) is not None])
                    in_flight.append((p, a, rows, len(draft), t0, self._gdn_view(state) if self._exact else None))
                    read_one()
                    continue
            sync = False
            if bst["open"] and bud[0] - len(out) <= sum(x[2] for x in in_flight) + rows_max:
                while in_flight:                       # the next step may reach the thinking budget: no step ahead
                    read_one()
                if len(out) >= max_new or done[0] or bst["hit"]:
                    continue
                sync = True
            lb = known_pos + len(in_flight)            # every unread step moves pos by >= 1 ...
            ub = known_pos + sum(x[2] for x in in_flight)   # ... and by <= its rows
            exact = None
            if straddles(lb + 1, ub + L):              # key counts may cross an SDPA plan switch: sync, go exact
                while in_flight:
                    read_one()
                if len(out) >= max_new or done[0]:
                    break
                exact = ub = known_pos
                self.exact_steps += 1
            t0, c0 = time.perf_counter(), time.process_time()
            state, p, a = self.step(state, ub, exact)
            t1, c1 = time.perf_counter(), time.process_time()
            mx.async_eval(p, a, state["inp"], state["pos"], state["st"], state["mkv"],
                          *[state[n] for n in ("key", "q", "qi") if state.get(n) is not None])
            t2, c2 = time.perf_counter(), time.process_time()
            self.t_build += t2 - t0
            self.t_py += t1 - t0               # Python graph construction
            self.t_enc += t2 - t1              # async_eval: encoding + submission + blocking on a full GPU queue
            self.c_py += c1 - c0
            self.c_enc += c2 - c1
            in_flight.append((p, a, L, 0, t0, self._gdn_view(state) if self._exact else None))
            if len(in_flight) >= 2 or sync:
                read_one()
        while len(out) < max_new and in_flight and not done[0]:
            read_one()
        mx.eval(state["st"], state["mkv"])     # the in-flight tail finishes before its buffers are kept
        if self._exact and self.reuse and out:
            kept = out[:max_new]
            S_end = len(prompt) - 1 + len(kept)        # tokens processed for prompt + reply[:-1]
            for st_t, pos_t, n_t in reversed(reads):
                if pos_t < S_end <= pos_t + n_t:
                    self._reply_snapshot(st_t, prompt, kept, S_end, S_end - pos_t)
                    break
        self._store_session(state)
        return out[:max_new], accepted

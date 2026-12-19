"""Nibbler server: an OpenAI-compatible server for Qwen3.6-35B-A3B on Apple silicon, built on mlx_lm.server.

mlx_lm.server's own HTTP API, chat template, tool definitions and tool-call parsing (Qwen's format), stop handling and
usage counts are kept; only the generation loop is replaced.

  python -m nibbler.serve --model mlx-community/Qwen3.6-35B-A3B-4bit-DWQ [mlx_lm.server flags]

The model is loaded into nibbler/model.py's graph (nibbler/load.py; logits identical to mlx-lm's qwen3_5_moe).

Greedy requests (temperature 0; no logprobs, penalties other than presence, logit bias or images) run on the
speculative decoder (nibbler/mtp/spec_engine.py): Qwen3.6's MTP head drafts k tokens, one row-exact verify forward
keeps the longest matching prefix, and the tokens are identical to mlx-lm's greedy decoding. Sampled requests that use
temperature / top-p / min-p / top-k / presence penalty (and seed) run on lossless speculative sampling: the same output
distribution as mlx-lm's sampler (NX2_SPEC_SAMPLING=0 sends them to mlx-lm instead). Their caches are kept across
requests and chats (sessions.py: RAM up to NX2_CACHE_GB, then the SSD). Every other request runs mlx-lm's own
generation on the same loaded model. The fused MoE Metal kernels (nibbler/fused_moe, bit-identical to the reference
graph) are used in mlx-lm's single-token decoding (patch.py) and in the speculative verify forward (RowsBlock).

Long prompts (more than NX2_LONG_TOKENS tokens; default from long_tokens.py, else 49152) run on the paged sparse KV
cache (nibbler/longctx), planned by plan_for_length: the widest store (8, 4, then 3-bit) whose planned prefill peak
(at the store's allocated capacity, plus what the server holds besides the model and this cache: NX2_LONG_EXTRA_GB
0.40, the snapshots and the rest; NX2_LONG_EXTRA_CARRIED_GB 0.50 when a session is carried to new widths) fits
NX2_LONG_BUDGET_GB (default: Metal's recommended working set minus 5.23 GB, the margin measured on a 36 GB Mac,
i.e. 24.92 GB there). The MTP head's weights leave memory for the prefill when the plan has no room for them, and come
back from a quantized copy on the SSD. The store grows per layer as needed; spare future capacity defaults to 8,192
positions. Sampled requests then decode speculatively on the paged stores (NX2_LONG_SPEC=1): the MTP head drafts k
tokens from a sliding window of the last NX2_LONG_MTP_WINDOW positions (its own small K/V; drafts only), one verify
forward appends the k+1 rows to the stores (attend_rows: one page selection per layer and step, chosen by row 0's
queries, so row i depends only on its own prefix and the sampling stays exact to the verify pass), the rejected rows
are trimmed. Greedy requests (and any request whose decode would not fit the memory left after its prefill) decode
with mlx-lm's own loop on the same stores. A prompt whose plan is None (prompt + max_tokens past 262,144 positions,
or past the memory budget) gets HTTP 400, code context_length_exceeded. The long-context attention patch is enabled at
load; it changes nothing for the other caches. Long chats keep their cache across turns like the short ones
("long:<key bits>/<value bits>[:y<YaRN factor>]" sessions in the same store and budgets): snapshots of the delta-rule
states, of the exact window and of the MTP head's window input at prefill-chunk boundaries. Prefill chunks end on the
plan's grid and right after every "<|im_start|>assistant\n" (NX2_LONG_MARKS=1; chunks of 2..8 rows attend like
decode rows), fresh or resumed, and each turn keeps a snapshot at its own generation prompt (with the one before it):
a tool step resumes there, re-reading only the previous turn's re-rendered reply, and a new turn resumes at the
largest snapshot inside its common prefix, so its tokens equal a fresh long-path prefill's. A turn reuses only a
store of the widths and prefill chunk its own plan picks and with capacity for its prompt + reply; otherwise it
prefills afresh (crossing a plan boundary costs one prefill). The long path is not lossless: keys and values are
stored at 8 / 4 / 3 bits and attention reads a selection of pages.

Long mode (opt-in: "nx2": {"long_mode": true} on a request, or NX2_LONG_MODE=1 for every request; a request's own
true / false wins): past 262,144 planned positions (prompt + max_tokens) the long path runs YaRN instead of refusing:
per-session YaRN (factor ceil(planned / 262,144)), the 3/3 store, windowed prefill in 1,024-token chunks, decode remap
off; up to NX2_LONG_MODE_MAX (524,288) positions and the memory budget (3/3 fits ~440K on a 36 GB Mac), else HTTP 400
with the largest prompt that fits. Measured on a fine-tuned build of the same architecture: distinct facts 12/12 at
512K; look-alike items past ~235K are mostly confused. Its answers carry "nx2": {"long_mode": true, "yarn_factor": f, "note": ...} and the header
X-NX2-Long-Mode. Sessions of such chats are keyed by their factor and re-prefilled once when the chat outgrows it.

Serving: one generation at a time, requests wait in arrival order; a client that disconnects cancels its request,
queued or running; /v1/models answers while a generation runs. SIGTERM / SIGINT: the running generation is stopped and
the RAM sessions are written to the SSD before the process exits.

Port: --port, else env NX2_PORT, else 8090. Every mlx_lm.server flag works the same (default sampling: --temp ...).
Env: NX2_SPEC=1 (0: mlx-lm generation only), NX2_K=2, NX2_COMPILE=1, NX2_MTP (the MTP head, Hugging Face layout, from
scripts/fetch_mtp_head.py; default ~/.cache/nibbler/mtp/mtp.safetensors), NX2_MTP_BITS=4, NX2_DRAFT_VOCAB (ids, .npy;
"" = full vocabulary), NX2_FUSED_MOE=1 (mlx-lm path), NX2_FUSED_ROWS=1 (verify forward), NX2_CACHE_GB=4,
NX2_DISK_GB=16, NX2_SESSION_DIR=~/.cache/nibbler/sessions (owner-only, kept out of Time Machine), NX2_SESSION_TTL_H=24
(sessions unused for longer are deleted; 0: no age limit), NX2_SNAPSHOTS=2, NX2_WARMUP=1, NX2_SPEC_SAMPLING=1,
NX2_SAMPLED_DRAFTS=0 (1: drafts sampled from the head's distribution instead of its argmax), NX2_NATIVE_SAMPLING=1
(sampled requests verify with MLX's own multi-row kernels, exact to that verify pass's distribution; 0: row-exact like
greedy), NX2_NATIVE_K=3, NX2_LONGCTX=1, NX2_LONG_TOKENS, NX2_LONG_EXACT=4096, NX2_LONG_POLICY (JSON overrides of the
sparse policy, tests), NX2_SPEC_EVICT_TOKENS=8192, NX2_MLX_CACHE_GB=0.5, NX2_PREFILL_EVERY=1 (speculative prefill:
blocks per eval inside a chunk; 0 = one graph per chunk as mlx-lm, ~1.6 GB higher peak), NX2_LONG_MODE=0 (1: long
mode for every request), NX2_LONG_MODE_MAX=524288, NX2_NATIVE_MAX=262144 (tests lower it), NX2_LONG_BUDGET_GB,
NX2_EXACT_END=1 (sampled requests resume at the exact end of the previous prompt / reply; greedy: the grid),
NX2_CLAMP_MAX_TOKENS=1 / NX2_CLAMP_MIN=1024 (a prompt that fits with a smaller reply gets max_tokens lowered, header
X-NX2-Max-Tokens; HTTP 400 only when not even CLAMP_MIN reply tokens fit),
NX2_PAD_SDPA=1 (short prefill tails over >= 8,192 keys use padded fused attention, also on mlx-lm's own path),
NX2_THINK_LOOP=1 (0: a thinking trace that repeats itself runs on to its budget instead of closing early),
NX2_LONG_SPEC=1 (sampled long requests decode speculatively), NX2_LONG_SPEC_K=3, NX2_LONG_MTP_WINDOW=2048,
NX2_LONG_SPEC_FUSED=1 (0: one 1-row paged attention call per verify row: each row then sees exactly the pages the
plain decode would pick), NX2_LONG_SPEC_MARGIN_GB (decode transients on top of the memory after the prefill),
NX2_HEAD_CACHE (the quantized MTP head's copy on the SSD, written once, ~0.48 GB; default: "head" next to
NX2_SESSION_DIR), NX2_LONG_MARKS=1 (0: long prefills split on the grid only and snapshot only there),
NX2_LONG_SHORT_ROWS=8.
Request extension "nx2": {"position_reserve": 32768} keeps the same YaRN planning horizon across reply caps (it does
not increase the reply allocation). "nx2": {"long_mode": true | false} (past 262,144 positions, see Long mode).
"nx2": {"thinking_budget": N} closes the thinking block after N tokens.
Request extension (tests and diagnostics): "nx2": {"spec": false, "fresh": true, "reuse": false, "store": false,
"evict": true, "long": false | "force"} (fresh: mlx-lm's path without its LRU prompt cache, i.e. a full fresh
prefill). GET /nx2/stats: session store and the last requests' numbers.
"""
import json, logging, os, select, signal, socket, sys, threading, time
from collections import deque

HERE = os.path.dirname(os.path.abspath(__file__))
PKG = os.path.dirname(HERE)                      # nibbler/
REPO = os.path.dirname(PKG)
for p in (f"{PKG}/mtp", f"{PKG}/fused_moe", HERE, REPO):
    if p not in sys.path:
        sys.path.insert(0, p)

import mlx.core as mx  # noqa: E402
import numpy as np  # noqa: E402
import mlx_lm.server as S  # noqa: E402
from mlx_lm.generate import wired_limit  # noqa: E402
import mlx_lm.sample_utils as SU  # noqa: E402


def presence_penalty_vllm(penalty, context_size=20):
    """mlx-lm's presence penalty (make_presence_penalty) with vLLM's semantics, the ones the Qwen model card's presets
    assume: every token generated so far in this reply, once each; the prompt is not counted (context_size unused)"""
    st = {"p0": None}

    def proc(tokens, logits):
        if st["p0"] is None:                 # the first call: everything so far is the prompt, not this reply
            st["p0"] = len(tokens)
            return logits
        gen = tokens[st["p0"]:]
        if len(gen):
            logits[:, gen] -= penalty
        return logits
    return proc


SU.make_presence_penalty = presence_penalty_vllm

from sessions import SessionStore, model_identity  # noqa: E402
from spec_engine import ThinkBudget  # noqa: E402

def env(key, default):
    return os.environ.get(key, default)


def _text(m) -> str:
    c = m.get("content") if isinstance(m, dict) else None
    if isinstance(c, str):
        return c
    if isinstance(c, list):
        return "\n".join(p.get("text", "") for p in c if isinstance(p, dict) and isinstance(p.get("text"), str))
    return ""


def gen_prompt_mark(prompt, tokenizer):
    """the position right after the generation prompt's "<|im_start|>assistant\n": a new user turn re-renders the
    previous assistant turn from there on differently (the template drops the open "<think>"), so a snapshot there
    is what such a next turn can reuse; () if not found"""
    try:
        im = tokenizer.convert_tokens_to_ids("<|im_start|>")
    except Exception:
        return ()
    for i in range(len(prompt) - 1, max(len(prompt) - 64, -1), -1):
        if prompt[i] == im:
            return (i + 3,) if i + 3 < len(prompt) - 1 else ()
    return ()


def gen_marks(prompt, tokenizer) -> list:
    """every position right after an "<|im_start|>assistant\n" in prompt (ascending): the long path's prefill splits
    there (and on its grid), so a turn's snapshot at its own generation prompt is a chunk boundary of any later
    prefill of the chat, fresh or resumed, and resuming there is bit-identical to a fresh prefill"""
    ids = getattr(tokenizer, "_nx_genmark_ids", None)
    if ids is None:
        try:
            ids = tuple(tokenizer.encode("<|im_start|>assistant\n", add_special_tokens=False))
        except Exception:
            ids = ()
        tokenizer._nx_genmark_ids = ids
    if len(ids) != 3 or len(prompt) < 4:
        return []
    a = np.asarray(prompt, dtype=np.int64)
    hit = (a[:-2] == ids[0]) & (a[1:-1] == ids[1]) & (a[2:] == ids[2])
    return [int(i) + 3 for i in np.nonzero(hit)[0]]


def think_ids(tokenizer):
    """(the token that closes thinking, the close sequence "\n</think>\n\n" as the chat template ends a thinking
    block, tokenised) or None when the tokenizer has no single closing token"""
    got = getattr(tokenizer, "_nx_think_ids", 0)
    if got == 0:
        got = None
        try:
            end = tokenizer.encode("</think>", add_special_tokens=False)
            close = tokenizer.encode("\n</think>\n\n", add_special_tokens=False)
            if len(end) == 1 and end[0] in close:
                got = (end[0], list(close))
        except Exception:
            pass
        tokenizer._nx_think_ids = got
    return got


def long_boundaries(end: int, marks, step: int) -> list:
    """the long path's chunk ends in (0, end), ascending: every gen mark, and every `step` positions counted from the
    previous gen mark (or 0). Fresh and resumed prefills of a chat cut at these same positions; a turn's new text
    (from the previous turn's mark on) is only cut by the grid once it is longer than step."""
    out, starts = [], [0] + [m for m in marks if 0 < m < end]
    for i, a in enumerate(starts):
        b = starts[i + 1] if i + 1 < len(starts) else end
        out.extend(range(a + step, b, step))
        if i + 1 < len(starts):
            out.append(b)
    return out


def suffix_config(mtp_tokens: float, mtp_ms: float) -> dict:
    """SuffixDrafter settings: match length NX2_SUFFIX_MIN, draft lengths, synchronous step ms by verify rows (from the
    measured verify forward: ~8.7 ms for 1 row + ~2.2 ms per further row, +1.5 ms for the readback), MTP prior"""
    return {"n_min": SUFFIX_MIN, "lengths": (4, 8, 12, 15), "alpha0": 0.5,
            "cost_prior": {L: round(10.15 + 2.2 * (L - 1), 2) for L in range(2, 17)}, "mtp_prior": (mtp_tokens, mtp_ms)}


RUNTIME_REVISION = "nibbler-0.1.0"
CACHE_ROOT = os.path.expanduser("~/.cache/nibbler")
MTP_DEFAULT = os.path.join(CACHE_ROOT, "mtp", "mtp.safetensors")      # scripts/fetch_mtp_head.py writes it
RECENT = deque(maxlen=50)                  # the last requests' numbers, for /nx2/stats
SEQ = [0]
try:                                       # set from bench_long.py's crossover (--write-default)
    from long_tokens import LONG_TOKENS_DEFAULT
except ImportError:
    LONG_TOKENS_DEFAULT = 49152
LONG_TOKENS = int(env("NX2_LONG_TOKENS", str(LONG_TOKENS_DEFAULT)))
LONG_EXACT = int(env("NX2_LONG_EXACT", "4096"))          # the exact bf16 window (tests set it small)
NATIVE_MAX = int(env("NX2_NATIVE_MAX", "262144"))     # the model's positions (recall collapses past them; tests lower it)
LONG_MODE = env("NX2_LONG_MODE", "0") == "1"           # long mode for every request
LONG_MODE_MAX = int(env("NX2_LONG_MODE_MAX", "524288")) # long mode: positions measured (512K)
LONG_MODE_LADDER = [((3, 3), 1024)]                    # past NATIVE_MAX only the 3/3 store is measured
LONG_MODE_NOTE = (f"beyond {NATIVE_MAX:,} positions: measured for finding distinct facts; similar items can be "
                  "confused")
def default_budget_gb() -> float:
    """the planned prefill peak allowed: Metal's recommended working set minus the margin measured on a 36 GB M5 Max
    (recommended 30.15 GB, largest prefill peak that completed 24.92 GB)"""
    try:
        info = mx.device_info() if hasattr(mx, "device_info") else mx.metal.device_info()
        return round(info["max_recommended_working_set_size"] / 1e9 - 5.23, 2)
    except Exception:
        return 24.92


LONG_BUDGET_GB = float(env("NX2_LONG_BUDGET_GB", "") or default_budget_gb())
LONG_EXTRA_GB = float(env("NX2_LONG_EXTRA_GB", "0.40"))     # what the server holds besides the model and the long
LONG_EXTRA_CARRIED_GB = float(env("NX2_LONG_EXTRA_CARRIED_GB", "0.50"))   # cache during a prefill, added to the
                                                             # planned peak (measured: fresh or resumed
                                                             # 0.19-0.39 GB, carried, i.e. width conversion, 0.43-0.50)
LONG_HEADROOM = int(env("NX2_LONG_HEADROOM", "8192"))      # extra store capacity, so later turns fit without growth
LONG_SNAPSHOTS = int(env("NX2_LONG_SNAPSHOTS", "2"))
LONG_FREE_HEAD = env("NX2_LONG_FREE_HEAD", "1") == "1"      # long prompts free the MTP head (rebuilt when needed)
LONG_REPLY_ALLOC = int(env("NX2_LONG_REPLY_ALLOC", "8192"))  # store positions allocated for the reply up front ...
LONG_GROW = int(env("NX2_LONG_GROW", "16384"))               # ... then grown by this many while decoding (admission
                                                             # still counts prompt + max_tokens)
LONG_CARRY = env("NX2_LONG_CARRY", "1") == "1"               # plan changes carry the chat's session over (no re-prefill)
LONG_MARKS = env("NX2_LONG_MARKS", "1") == "1"   # long prefills also split after every "<|im_start|>assistant\n"
                                                 # and snapshot at the request's own one (0: the grid only)
LONG_SPEC = env("NX2_LONG_SPEC", "1") == "1"                 # sampled long requests: speculative decoding on the paged stores
LONG_SPEC_K = int(env("NX2_LONG_SPEC_K", "3"))
LONG_MTP_WINDOW = int(env("NX2_LONG_MTP_WINDOW", "2048"))    # positions the MTP head attends to on the long path (512-8K: same acceptance)
LONG_SPEC_FUSED = env("NX2_LONG_SPEC_FUSED", "1") == "1"     # the fused multi-row paged attention (0: per-row calls)
LONG_SPEC_MARGIN_GB = float(env("NX2_LONG_SPEC_MARGIN_GB", "0.45"))   # verify transients + head window on top of the
                                                             # memory after the prefill (+ the head when it was out)
HEAD_CACHE = os.path.expanduser(env("NX2_HEAD_CACHE", os.path.join(os.path.dirname(os.path.expanduser(
    env("NX2_SESSION_DIR", "~/.cache/nibbler/sessions")).rstrip("/")), "head")))   # the quantized MTP head's copy
SPEC_EVICT_TOKENS = int(env("NX2_SPEC_EVICT_TOKENS", "8192"))  # bigger speculative prefills first move RAM sessions
SPEC_KV_HEADROOM = int(env("NX2_KV_HEADROOM", "4096"))   # speculative K/V past the prompt allocated at prefill ...
SPEC_KV_GROW = int(env("NX2_KV_GROW", "4096"))           # ... then grown by this many positions while decoding
SPEC_PREFILL_MARGIN_GB = float(env("NX2_SPEC_PREFILL_MARGIN_GB", "0.95"))   # prefill transients + states (measured 0.92)
SPEC_DECODE_MARGIN_GB = float(env("NX2_SPEC_DECODE_MARGIN_GB", "0.65"))     # decode transients + states (measured <= 0.57)
CLAMP = env("NX2_CLAMP_MAX_TOKENS", "1") == "1"   # a prompt that fits with a smaller reply: max_tokens lowered to
CLAMP_MIN = int(env("NX2_CLAMP_MIN", "1024"))     # what fits (at least this many), not HTTP 400
EXACT_END = env("NX2_EXACT_END", "1") == "1"   # sampled requests: snapshots at each prompt's and reply's end (the
                                               # next turn resumes there, not at the 2,048 grid); greedy: grid only
SUFFIX = env("NX2_SUFFIX", "0") == "1"                   # prompt-lookup drafts on top of MTP (copying answers)
SUFFIX_MIN = int(env("NX2_SUFFIX_MIN", "4"))
MLX_CACHE_GB = float(env("NX2_MLX_CACHE_GB", "0.5"))           # MLX's buffer cache limit (freed buffers kept)


class ContextTooLong(Exception):
    pass
# the chosen page-selection policy
LONG_POLICY = {"mode": "sparse", "top_k": 32, "budget_c": 12.7, "sink_pages": 1, "window_pages": 64, "agg": "lse",
               "rerank": 8, "kernel": True, "share": False, "remap": False, "dense_below": 16384,
               **json.loads(env("NX2_LONG_POLICY", "{}"))}
LONG_SHORT_ROWS = int(env("NX2_LONG_SHORT_ROWS", "8"))   # prefill chunks of 2..this many rows attend like decode rows
                                                         # (short_rows; no 1,024-row padded pass), if supported


def long_rule() -> str:
    """the long path's chunking rule, part of the session identity (sessions of another rule are never resumed):
    the grid, the gen marks, short_rows; set in LONG_POLICY here (once, before anything plans with it)"""
    if "_rule" not in LONG_RULE:
        rule = "seggrid+genmarks" if LONG_MARKS else "grid"
        try:
            import inspect
            d = f"{PKG}/longctx"
            if d not in sys.path:
                sys.path.append(d)
            from paged_cache import SparsePolicy
            if LONG_SHORT_ROWS > 1 and "short_rows" in inspect.signature(SparsePolicy.__init__).parameters:
                LONG_POLICY.setdefault("short_rows", LONG_SHORT_ROWS)
            if LONG_POLICY.get("short_rows"):
                rule += f"+short{LONG_POLICY['short_rows']}"
        except Exception:
            pass
        LONG_RULE["_rule"] = rule
    return LONG_RULE["_rule"]


LONG_RULE = {}
PROVIDER = [None]                          # the model provider, for the shutdown handler
CURRENT = {"req": None}                    # the request being generated
IDLE = threading.Event()                   # set while no generation runs
IDLE.set()


def n_tokens(tokenizer, text: str) -> int:
    if not text:
        return 0
    try:
        return len(tokenizer.encode(text, add_special_tokens=False))
    except TypeError:
        return len(tokenizer.encode(text))


class Cancelled(Exception):
    pass


class LongCodec:
    """long-path sessions for SessionStore: {"kind": "long", "tokens", "step", "cache" (the cache list, live),
    "snaps": [{"pos", "xbase", "xk", "xv" (per paged layer), "conv", "S" (per delta-rule layer), "h" (optional: the
    model body's output for the last <= NX2_LONG_MTP_WINDOW positions before pos, the MTP head's window when a
    speculative turn resumes there)}]}. Snapshots hold
    references (MLX arrays are immutable: later writes copy), so taking one costs no copy. The SSD copy is the state at
    the last snapshot (the layout: pages, summaries, exact sinks and window, delta-rule states)."""

    def __init__(self, provider):
        self.mp = provider

    @staticmethod
    def _paged(c):
        return hasattr(c, "xbase")

    def nbytes(self, sess):
        n = sum(c.reserved_nbytes for c in sess["cache"] if self._paged(c))
        n += sum(a.nbytes for c in sess["cache"] if not self._paged(c) for a in c.cache if a is not None)
        for sp in sess["snaps"]:
            n += sum(a.nbytes for a in sp["xk"] + sp["xv"] + sp["conv"] + sp["S"])
            n += sp["h"].nbytes if sp.get("h") is not None else 0
        return n

    def compact(self, sess):
        return sess if sess["snaps"] else None

    def arrays(self, sess):
        sp = sess["snaps"][-1]
        s, A, layers = sp["pos"], {}, []
        pj = gj = 0
        for i, c in enumerate(sess["cache"]):
            if self._paged(c):
                P = c.page
                for nm, t in (("k", c.k), ("v", c.v)):
                    for j, part in enumerate(("q", "s", "b")):
                        A[f"{i}.{nm}{part}"] = mx.contiguous(t[j][..., :s, :])
                A[f"{i}.summ"] = mx.contiguous(c.summ[:, :, : s // P, :])
                A[f"{i}.sk"], A[f"{i}.sv"] = c.sk, c.sv
                xb = sp["xbase"][pj]
                A[f"{i}.xk"] = mx.contiguous(sp["xk"][pj][..., : s - xb, :])
                A[f"{i}.xv"] = mx.contiguous(sp["xv"][pj][..., : s - xb, :])
                layers.append({"type": "kv", "H": c.H, "D": c.D, "dtype": str(c.dtype).split(".")[-1],
                               "xbase": xb, "cap": c.cap})
                pj += 1
            else:
                A[f"{i}.conv"], A[f"{i}.S"] = sp["conv"][gj], sp["S"][gj]
                layers.append({"type": "gdn"})
                gj += 1
        if sp.get("h") is not None:
            A["h"] = sp["h"]
        return A, {"pos": [s], "step": sess["step"], "layers": layers, "bits": sess["bits"], "exact": sess["exact"],
                   "policy": sess["policy"], "yarn_factor": sess.get("yarn_factor"),
                   "original_max": sess.get("original_max", 262144)}

    def restore(self, A, meta, tokens):
        # Consume loaded arrays as each layer is evaluated; retaining A would keep a second full cache alive.
        from paged_cache import SparsePolicy
        L = self.mp.long
        s = meta["pos"][0]
        saved_cap = max(ly.get("cap", 0) for ly in meta["layers"])
        # Only [0, s) was serialized. Do not restore an old chat's unused future reservation;
        # the request/decode loop grows the per-layer stores if it actually needs more positions.
        cap = min(saved_cap, s + LONG_REPLY_ALLOC + 512 + min(LONG_GROW, LONG_HEADROOM))
        cache = L["patch"].make_cache(self.mp.model, SparsePolicy(**meta["policy"]), bits=meta["bits"],
                                      exact=meta["exact"], capacity=cap, yarn_factor=meta.get("yarn_factor"),
                                      original_max=meta.get("original_max", 262144))
        snap = {"pos": s, "xbase": [], "xk": [], "xv": [], "conv": [], "S": [], "h": A.pop("h", None)}
        for i, (c, ly) in enumerate(zip(cache, meta["layers"])):
            if ly["type"] == "kv":
                c.H, c.D, c.dtype = ly["H"], ly["D"], getattr(mx, ly["dtype"])
                c._ensure(max(s + 1, min(cap, ly.get("cap", 0))))
                for nm, t in (("k", c.k), ("v", c.v)):
                    for j, part in enumerate(("q", "s", "b")):
                        t[j][..., :s, :] = A.pop(f"{i}.{nm}{part}")
                if s // c.page:
                    c.summ[:, :, : s // c.page, :] = A.pop(f"{i}.summ")
                c.sk, c.sv = A.pop(f"{i}.sk"), A.pop(f"{i}.sv")
                XC = c.exact + c.exact_slack
                c.xbase = ly["xbase"]
                c.xk = mx.zeros((1, c.H, XC, c.D), c.dtype)
                c.xv = mx.zeros((1, c.H, XC, c.D), c.dtype)
                c.xk[..., : s - c.xbase, :] = A.pop(f"{i}.xk")
                c.xv[..., : s - c.xbase, :] = A.pop(f"{i}.xv")
                c.offset = s
                mx.eval(c.state)
                for key, val in (("xbase", c.xbase), ("xk", c.xk), ("xv", c.xv)):
                    snap[key].append(val)
            else:
                c[0], c[1] = A.pop(f"{i}.conv"), A.pop(f"{i}.S")
                mx.eval(c[0], c[1])
                snap["conv"].append(c[0])
                snap["S"].append(c[1])
        return {"kind": meta.get("kind", "long"), "tokens": tokens, "step": meta["step"], "cache": cache, "snaps": [snap],
                "bits": meta["bits"], "exact": meta["exact"], "policy": meta["policy"],
                "yarn_factor": meta.get("yarn_factor"), "original_max": meta.get("original_max", 262144)}


def _resolve(repo: str):
    """a Hugging Face repo id -> its local snapshot directory (already downloaded by the load)"""
    from mlx_lm.utils import _download
    return _download(repo)


class NX2ModelProvider(S.ModelProvider):
    """mlx-lm's model provider; after a load it also builds the speculative decoder and applies the fused MoE patch."""

    def __init__(self, cli_args):
        self.spec = None
        self.spec_native = None
        self.store = None
        self.long = None
        self.loaded = threading.Event()          # set when a load (model, decoder, long path) has finished
        PROVIDER[0] = self
        super().__init__(cli_args)

    def reset(self):
        super().reset()
        self.spec = None
        self.store = None

    def load(self, model_path, adapter_path=None, draft_model_path=None):
        # One model per server: a request naming another model (a client's default id, another package) is served by
        # the loaded model instead of loading a second ~21 GB one next to it, which ends in a Metal out-of-memory error on a 36 GB Mac.
        # NX2_ONE_MODEL=0 restores mlx-lm's switching.
        if self.model_key is not None and env("NX2_ONE_MODEL", "1") != "0":
            wanted = (self._model_map.get(model_path, model_path), self._adapter_map.get(model_path, adapter_path),
                      self._draft_model_map.get(draft_model_path, draft_model_path))     # as mlx-lm maps them
            if wanted != self.model_key:
                warned = self.__dict__.setdefault("_foreign_ids", set())
                if model_path not in warned:
                    warned.add(model_path)
                    logging.warning(f"[nx2] request for model {model_path!r}: served by the loaded {self.model_key[0]!r}")
                model_path, adapter_path, draft_model_path = self.model_key
        return super().load(model_path, adapter_path, draft_model_path)

    def _load(self, model_path, adapter_path=None, draft_model_path=None):
        super()._load(model_path, adapter_path, draft_model_path)
        self.is_batchable = False                     # one sequence at a time, in arrival order
        self.spec_freed = False
        self.head_gb = 0.0
        self.kv_bpt, self.idle_gb = 0, 0.0
        if env("NX2_SPEC", "1") != "0" and self.draft_model is None and not adapter_path:
            try:
                mtp = env("NX2_MTP", MTP_DEFAULT)
                local = model_path if os.path.isdir(os.path.expanduser(model_path)) else str(_resolve(model_path))
                ident = model_identity(local, {"prefill_step": self.cli_args.prefill_step_size,
                                                    "mtp": os.path.realpath(mtp),
                                                    "mtp_bits": int(env("NX2_MTP_BITS", "4")),
                                                    "long_chunks": long_rule()})
                long_codec = LongCodec(self)
                self.store = SessionStore(ident, int(float(env("NX2_CACHE_GB", "4")) * 2**30),
                                          env("NX2_SESSION_DIR", "~/.cache/nibbler/sessions"),
                                          int(float(env("NX2_DISK_GB", "16")) * 2**30), log=logging.info,
                                          codecs={"long": long_codec},      # kinds "long:<key bits>/<value bits>"
                                          ttl_s=float(env("NX2_SESSION_TTL_H", "24")) * 3600)
                self.build_spec()
            except Exception as e:
                logging.warning(f"[nx2] speculative decoder unavailable ({e!r}); mlx-lm generation only")
                self.spec = self.store = None
        self.long = None
        if env("NX2_LONGCTX", "1") != "0":
            try:                                      # the long-context module is also called patch.py: load it by path
                import importlib.util
                d = f"{PKG}/longctx"
                if d not in sys.path:
                    sys.path.append(d)
                spec = importlib.util.spec_from_file_location("longctx_patch", f"{d}/patch.py")
                lp = importlib.util.module_from_spec(spec)
                spec.loader.exec_module(lp)
                from paged_cache import SparsePolicy
                long_rule()                           # LONG_POLICY's short_rows set before any plan uses it
                lp.enable(self.model)
                lp.set_weights_gb(self.model, env("NX2_WEIGHTS_GB", "") or None)   # planner's weight term
                if NATIVE_MAX != lp.NATIVE:              # tests: a small threshold for the planner's windowed decision
                    lp.NATIVE = NATIVE_MAX
                self.long = {"patch": lp, "policy": SparsePolicy(**LONG_POLICY), "bits": 8, "exact": LONG_EXACT}
                logging.info(f"[nx2] long prompts (> {LONG_TOKENS} tokens): paged sparse cache, prefill chunks "
                             f"{long_rule()}")
            except Exception as e:
                logging.warning(f"[nx2] long-context path unavailable ({e!r})")
        if env("NX2_FUSED_MOE", "1") != "0":
            try:
                from patch import patch_model
                patch_model(self.model, mode="block")          # logs which blocks run the kernels
            except Exception as e:
                logging.warning(f"[nx2] fused MoE patch not applied ({e!r})")
        if env("NX2_PAD_SDPA", "1") == "1":         # short prefill tails over >= 8,192 keys: fused attention, also on
            try:                                      # mlx-lm's own path (its unfused fallback holds 16 x rows x keys)
                from spec_engine import install_padded_sdpa
                install_padded_sdpa(self.model, 8192)
            except Exception as e:
                logging.warning(f"[nx2] padded attention not installed ({e!r})")
        mx.clear_cache()
        ram = sum(e["nbytes"] for e in self.store.ram) if self.store is not None else 0
        self.idle_gb = (mx.get_active_memory() - ram) / 1e9     # model + MTP head + decoders, no requests
        logging.info(f"[nx2] idle {self.idle_gb:.2f} GB; speculative K/V {self.kv_bpt / 1024:.1f} KB per position, "
                     f"prompt + {SPEC_KV_HEADROOM} allocated at prefill, grown by {SPEC_KV_GROW}")
        if self.long is not None and getattr(self, "spec_long", None) is not None and env("NX2_WARMUP", "1") != "0":
            try:                                      # trace the paged verify step's graphs now, not in a long request
                from paged_cache import SparsePolicy
                from spec_engine import Sampling
                w = self.tokenizer.encode("Hello, how are you today?") * 3
                c = self.long["patch"].make_cache(self.model, SparsePolicy(**LONG_POLICY), bits=8, exact=LONG_EXACT,
                                                  capacity=256)
                h = self.model.language_model.model(mx.array(w[:-1])[None], cache=c)
                mx.eval([x.state for x in c] + [h])
                self.spec_long.generate_paged(w, c, h, 6, sampling=Sampling(0.6, top_p=0.95, top_k=20), seed=0)
                del c, h
                mx.clear_cache()
            except Exception as e:
                logging.warning(f"[nx2] paged warm-up failed ({e!r}); the long path traces on first use")
        if self.long is not None:
            self.long["reserve_gb"] = self.long_reserve_gb()
            self.long["window"] = self.long_window()
            logging.info(f"[nx2] long mode ({'on for every request' if LONG_MODE else 'opt-in'}): up to "
                         f"{self.long['window']:,} positions (prompt + reply) at this budget")
            logging.info(f"[nx2] long-path memory budget {LONG_BUDGET_GB} GB for the planned prefill peak, which counts "
                         f"{max(LONG_EXTRA_GB, self.long['reserve_gb']):.2f} GB held besides the model and the long "
                         f"cache ({LONG_EXTRA_CARRIED_GB:.2f} GB when a session is carried to new widths; snapshot "
                         f"reserve {self.long['reserve_gb']:.2f} GB)")
        self.loaded.set()

    def build_spec(self):
        """the MTP head + speculative decoder (at load, and again after a long prompt freed them)"""
        from mlx.utils import tree_flatten
        from mtp_head import load_mtp
        from spec_engine import SpecDecoder
        t0 = time.perf_counter()
        bits = int(env("NX2_MTP_BITS", "4"))
        head = load_mtp(self.model, path=env("NX2_MTP", MTP_DEFAULT), bits=bits)
        V = self.model.language_model.args.vocab_size
        dv = env("NX2_DRAFT_VOCAB", f"{PKG}/mtp/draft_vocab_32768.npy")
        ids = sorted({int(i) for i in np.load(dv) if int(i) < V}) if dv else None
        fm = env("NX2_FUSED_ROWS", "1") != "0"

        def make(fused):
            return SpecDecoder(self.model, head, k=int(env("NX2_K", "2")), draft_ids=ids,
                               compile=env("NX2_COMPILE", "1") != "0", fused_moe=fused)
        tries = [fm] + ([False] if fm else [])
        dec = None
        for n, fused in enumerate(tries):          # the fused kernels need the real shapes (not a toy model's)
            try:
                dec = make(fused)
                break
            except Exception as e:
                if n == len(tries) - 1:
                    raise
                logging.warning(f"[nx2] fused verify kernels unavailable: {e!r}")
        dec.prefill_step = self.cli_args.prefill_step_size
        dec.sampled_drafts = env("NX2_SAMPLED_DRAFTS", "0") == "1"   # sampling: drafts sampled from the head
        dec.keep_snapshots = int(env("NX2_SNAPSHOTS", "2"))
        dec.prefill_eval_every = int(env("NX2_PREFILL_EVERY", "1"))    # blocks per eval in a prefill chunk (0: one graph)
        dec.kv_headroom, dec.kv_grow = SPEC_KV_HEADROOM, SPEC_KV_GROW
        dec.exact_end = EXACT_END
        dec.suffix = suffix_config(2.6, 13.5) if SUFFIX else None
        self.spec_native = None
        if env("NX2_NATIVE_SAMPLING", "1") == "1":    # sampled requests: MLX's own multi-row kernels in the verify
            nat = SpecDecoder(self.model, head, k=int(env("NX2_NATIVE_K", "3")), draft_ids=None,
                              compile=env("NX2_COMPILE", "1") != "0", fused_moe=dec.RB is not None,
                              invariant=False)
            nat.draft_lm, nat.draft_ids = dec.draft_lm, dec.draft_ids        # one draft head for both
            nat.prefill_step, nat.sampled_drafts, nat.keep_snapshots = dec.prefill_step, dec.sampled_drafts, dec.keep_snapshots
            nat.prefill_eval_every = dec.prefill_eval_every
            nat.kv_headroom, nat.kv_grow = dec.kv_headroom, dec.kv_grow
            nat.exact_end = dec.exact_end
            nat.suffix = suffix_config(3.0, 16.1) if SUFFIX else None
            self.spec_native = nat
        self.spec_long = None
        if self.spec_native is not None and LONG_SPEC:   # the long path's decoder: native verify on the paged stores
            if LONG_SPEC_K == self.spec_native.k:
                self.spec_long = self.spec_native
            else:
                lg = SpecDecoder(self.model, head, k=LONG_SPEC_K, draft_ids=None, compile=True,
                                 fused_moe=dec.RB is not None, invariant=False)
                lg.draft_lm, lg.draft_ids = dec.draft_lm, dec.draft_ids
                self.spec_long = lg
            self.spec_long.mtp_window, self.spec_long.paged_fused = LONG_MTP_WINDOW, LONG_SPEC_FUSED
        self.head_gb = (sum(v.nbytes for _, v in tree_flatten(head.parameters()))
                        + (sum(v.nbytes for _, v in tree_flatten(dec.draft_lm.parameters())) if ids else 0)) / 1e9
        self.head_resident, self._head_src = True, (os.path.realpath(env("NX2_MTP", MTP_DEFAULT)), bits)
        self.spec, self.spec_freed = dec, False
        if env("NX2_WARMUP", "1") != "0":     # trace the compiled step graphs now, not in the first request
            w = self.tokenizer.encode("Hello, how are you today?")
            dec.reuse = False
            dec.generate(w + w, 6)
            dec.reuse, dec.session = True, None
            if self.spec_native is not None:
                from spec_engine import Sampling
                self.spec_native.reuse = False
                self.spec_native.generate(w + w, 6, sampling=Sampling(0.6, top_p=0.95, top_k=20), seed=0)
                self.spec_native.reuse, self.spec_native.session = True, None
        self.kv_bpt = dec.kv_bytes_per_token()
        logging.info(f"[nx2] speculative decoder ready in {time.perf_counter() - t0:.1f} s: k={dec.k}, "
                     f"compiled={dec.compiled}, fused verify MoE={dec.RB is not None}, "
                     f"draft vocabulary {len(ids) if ids else 'full'}, head {self.head_gb:.2f} GB, "
                     f"sessions {self.store.summary() if self.store else None}")

    def _head_file(self) -> str:
        """the quantized head's copy on the SSD, named after its source file and width"""
        src, bits = self._head_src
        st = os.stat(src)
        return os.path.join(HEAD_CACHE, f"mtp_q{bits}_{st.st_size}_{int(st.st_mtime)}.safetensors")

    def _decoders(self):
        seen = []
        for d in (self.spec, self.spec_native, getattr(self, "spec_long", None)):
            if d is not None and all(d is not e for e in seen):
                seen.append(d)
        return seen

    def offload_head(self):
        """the MTP head's weights out of memory (a long prefill needs it), the decoders kept (their main-model graphs
        stay traced); restore_head() loads them back from the quantized copy on the SSD (written once)"""
        import gc
        from mlx.utils import tree_flatten, tree_map
        if self.spec is None or not self.head_resident:
            return
        head = self.spec.head
        path = self._head_file()
        if not os.path.exists(path):
            os.makedirs(HEAD_CACHE, exist_ok=True)
            tmp = f"{path}.{os.getpid()}.tmp.safetensors"
            mx.save_safetensors(tmp, dict(tree_flatten(head.parameters())))
            os.replace(tmp, path)
        for d in self._decoders():
            d.drop_head_graphs()                   # compiled MTP graphs hold the head's arrays
            d.session = None
        head.update(tree_map(lambda a: mx.zeros((1,), a.dtype), head.parameters()))
        self.head_resident = False
        gc.collect()
        mx.clear_cache()

    def restore_head(self):
        if self.spec is None or self.head_resident:
            return
        from mlx.utils import tree_unflatten
        head = self.spec.head
        head.update(tree_unflatten(list(mx.load(self._head_file()).items())))
        mx.eval(head.parameters())
        self.head_resident = True

    def free_spec(self):
        """drop the MTP head and the decoder (a long prompt needs the memory); build_spec() brings them back"""
        import gc
        if self.spec is None:
            return
        self.spec = self.spec_native = self.spec_long = None
        self.spec_freed = True
        gc.collect()
        mx.clear_cache()
        logging.info("[nx2] speculative decoder freed for a long prompt")

    def spec_peak_gb(self, n: int, max_new: int) -> float:
        """predicted peak of a speculative request (n prompt + max_new reply tokens) besides RAM sessions: the larger of
        the prefill (K/V for the prompt + the first headroom, plus the measured prefill transients and states) and the
        end of decoding (K/V grown to prompt + reply, plus the measured decode transients). 0 = no decoder sizes yet."""
        if not getattr(self, "kv_bpt", 0):
            return 0.0
        b = self.kv_bpt / 1e9
        pre = (n + min(max_new, SPEC_KV_HEADROOM or max_new) + 512) * b + SPEC_PREFILL_MARGIN_GB
        dec = (n + max_new + SPEC_KV_GROW + 512) * b + SPEC_DECODE_MARGIN_GB
        return self.idle_gb + max(pre, dec)

    def long_plan(self, n, max_new, long_mode=False, carried=False, position_reserve=0):
        """the plan for an n-token prompt + max_new reply tokens (store width, chunk, policy, capacity) whose planned
        prefill peak fits NX2_LONG_BUDGET_GB: the NONKV_GB[step] + plan_kv_gb(capacity, bits, windowed, step,
        prefill_tokens=n) + what the server holds besides the model and the cache (LONG_EXTRA_GB, at least the
        snapshot reserve; LONG_EXTRA_CARRIED_GB for a carried prefill, carried=True), at the capacity the store is
        allocated with (prompt + reply + 512 + headroom: the headroom for the next turns is the largest that fits).
        None: too long. Past NATIVE_MAX planned positions only in long mode (up to LONG_MODE_MAX): the 3/3 store,
        windowed prefill, per-session YaRN (plan["yarn_factor"]); below them the plan is exactly the plan without
        long mode."""
        L = self.long
        lp = L["patch"]
        extra = max(LONG_EXTRA_CARRIED_GB if carried else LONG_EXTRA_GB, L.get("reserve_gb", 0.0))
        budget = LONG_BUDGET_GB
        # A client may reserve the same positional horizon across reply caps (position_reserve). The output cap still controls
        # memory admission/allocation; only RoPE/prefill policy uses this stable horizon.
        horizon = n + (max(max_new, position_reserve) if long_mode else max_new)
        beyond = horizon > NATIVE_MAX
        if beyond and (not long_mode or n + max_new > LONG_MODE_MAX):
            return None
        factor = -(-min(horizon, LONG_MODE_MAX) // NATIVE_MAX) if beyond else None
        kw = dict(beyond_native=True, ladder=LONG_MODE_LADDER, yarn_factor=factor) if beyond else {}
        # the planner plans at prompt + reply; 0.006 GB is the 512 positions of slack the store is allocated with on top
        plan = lp.plan_for_length(n, base_policy=LONG_POLICY, max_new=max_new, budget_gb=budget - 0.006,
                                  extra_gb=extra, **kw)
        if plan is None:
            return None
        if beyond:          # = the yarn_factor_for, on the server's threshold (tests lower it)
            plan["yarn_factor"] = factor
        lim = min(NATIVE_MAX * (plan.get("yarn_factor") or 1), LONG_MODE_MAX if beyond else NATIVE_MAX)
        step = plan["prefill_step"]

        def peak(cap):
            return lp.NONKV_GB[step] + lp.plan_kv_gb(cap, plan["bits"], windowed=beyond, step=step,
                                                     prefill_tokens=n) + extra
        for h in (LONG_HEADROOM, LONG_HEADROOM // 2, LONG_HEADROOM // 4, 0):
            if n + max_new + h <= lim and peak(n + max_new + 512 + h) <= budget:
                break
        cap = n + max_new + 512 + h
        return dict(plan, exact=LONG_EXACT, capacity=cap, headroom=h, budget_gb=budget, extra_gb=round(extra, 3),
                    planned_peak_gb=round(peak(cap), 2), carried=carried)

    def long_window(self) -> int:
        """the largest prompt + reply (positions) a long-mode request is admitted with at this budget (the 3/3 plan
        past NATIVE_MAX, at most LONG_MODE_MAX): for clients' compaction thresholds"""
        lo, hi = 0, LONG_MODE_MAX
        while lo < hi:
            mid = (lo + hi + 1) // 2
            if self.long_plan(mid - 1, 1, True) is not None:
                lo = mid
            else:
                hi = mid - 1
        return lo

    def long_reserve_gb(self) -> float:
        """memory the server holds during a long prefill besides the model and the long cache (the planner budget
        covers those two): the MTP head unless it is freed first, and the prefill snapshots (exact windows + delta-rule
        states)"""
        if os.environ.get("NX2_LONG_RESERVE_GB"):
            return float(os.environ["NX2_LONG_RESERVE_GB"])
        a = self.model.language_model.args
        n_attn = sum(1 for l in self.model.layers if not l.is_linear)
        n_gdn = len(self.model.layers) - n_attn
        conv_dim = 2 * a.linear_num_key_heads * a.linear_key_head_dim + a.linear_num_value_heads * a.linear_value_head_dim
        window = n_attn * 2 * (LONG_EXACT + 2048) * a.num_key_value_heads * a.head_dim * 2
        gdn = n_gdn * (a.linear_num_value_heads * a.linear_key_head_dim * a.linear_value_head_dim * 4 + 3 * conv_dim * 2)
        head = 0.0 if LONG_FREE_HEAD else self.head_gb
        hwin = LONG_MTP_WINDOW * a.hidden_size * 2 if LONG_SPEC else 0     # each snapshot's MTP-head window (bf16)
        return head + LONG_SNAPSHOTS * (window + gdn + hwin) / 1e9


class HRing:
    """the model body's output for the last <= W positions before `end` (the MTP head's input on the long path), in
    chunk pieces; tail() is a contiguous copy (a snapshot keeps it, not the chunks)"""

    def __init__(self, W, h0=None, end=0):
        self.W, self.parts, self.end = W, [], end
        if W and h0 is not None and h0.shape[1]:
            self.parts.append(h0[:, -W:])

    def push(self, h):
        if not self.W:
            return
        self.parts.append(h[:, -self.W:])
        self.end += h.shape[1]
        tot = sum(x.shape[1] for x in self.parts)
        while len(self.parts) > 1 and tot - self.parts[0].shape[1] >= self.W:
            tot -= self.parts.pop(0).shape[1]

    def tail(self):
        if not self.parts:
            return None
        h = mx.concatenate(self.parts, axis=1) if len(self.parts) > 1 else self.parts[0]
        h = mx.contiguous(h[:, max(0, h.shape[1] - self.W):])
        mx.eval(h)
        return h


class Emitter:
    """turns accepted tokens into mlx_lm.server Responses exactly as stream_generate + _serve_single do: EOS ends with
    "stop" (not detokenized), the max_tokens-th token ends with "length", a stop sequence ends with "stop".
    A reply closes its thinking once. A further </think> at the start of a line of the visible reply, closing no <think>
    of the reply itself, ends the turn the same way as EOS: the model writes the template's close there instead of
    <|im_end|>, and an answer follows a close, so it would write the whole answer again."""

    def __init__(self, rqueue, tokenizer, matcher, max_tokens, ctx, cancel, thinking_open=False):
        self.q, self.matcher, self.max, self.ctx, self.cancel = rqueue, matcher, max_tokens, ctx, cancel
        self.eos = set(tokenizer.eos_token_ids)
        self.tokenizer = tokenizer
        closing = think_ids(tokenizer)
        opening = tokenizer.encode("<think>", add_special_tokens=False) if closing else []
        self.think_close = closing[0] if closing else None
        self.think_open = opening[0] if len(opening) == 1 else None
        self.thinking = thinking_open                 # the prompt ends inside an open thinking block
        self.tags_open = 0                            # <think> tags the visible reply opened and has not closed
        self.prev = None
        self.detok = tokenizer.detokenizer
        self.detok.reset()
        self.n = 0
        self.finished = False
        self.t_first = None

    def _put(self, text, token, finish):
        self.q.put(S.Response(text, token, 0.0, finish, ()))

    def _stray_close(self, t):
        """t is a </think> that closes nothing, at the start of a line of the visible reply"""
        if t == self.think_close:
            if self.thinking:
                self.thinking = False
            elif self.tags_open:
                self.tags_open -= 1
            elif self.prev is not None and self.tokenizer.decode([self.prev]).endswith("\n"):
                return True
        elif t == self.think_open and not self.thinking:
            self.tags_open += 1
        return False

    def feed(self, toks):
        if self.t_first is None:
            self.t_first = time.perf_counter()
        for t in toks:
            if self.finished:
                return True
            if t in self.eos or self._stray_close(t):
                self.matcher.advance(t)
                self.detok.finalize()
                self._put(self.detok.last_segment, t, "stop")
                self.finished = True
                return True
            self.prev = t
            self.detok.add_token(t)
            self.n += 1
            stop = self.matcher.advance(t)
            if self.n >= self.max:
                self.detok.finalize()
                self._put(self.detok.last_segment, t, "stop" if stop else "length")
                self.finished = True
                return True
            if stop:
                self._put(self.detok.last_segment, t, "stop")
                self.finished = True
                return True
            self._put(self.detok.last_segment, t, None)
            if self.ctx._should_stop or (self.cancel is not None and self.cancel.is_set()):
                self.finished = True
                return True
        return False


class NX2ResponseGenerator(S.ResponseGenerator):
    def _is_batchable(self, args):
        return False

    def generate(self, request, generation_args, progress_callback=None):
        ctx, it = super().generate(request, generation_args, progress_callback)
        request._nx_ctx = ctx                         # the disconnect watcher stops it
        return ctx, it

    def _spec_ok(self, request, args):
        """None: mlx-lm's path; "greedy" or a Sampling: the speculative decoder"""
        msgs = request.messages or []
        sp = args.sampling
        lg = args.logits                              # a penalty of 0 (or a repetition penalty of 1) changes nothing
        active = (lg.logit_bias or lg.repetition_penalty not in (None, 0, 1) or lg.frequency_penalty
                  or (lg.presence_penalty and sp.temperature == 0))   # a sampled request's presence penalty: spec path
        if (args.logprobs or args.top_logprobs > 0 or active
                or self.cli_args.kv_bits is not None or any(S._image_parts(msgs))):
            return None
        if sp.temperature == 0:
            return "greedy"
        V = self.model_provider.model.language_model.args.vocab_size
        if (env("NX2_SPEC_SAMPLING", "1") == "0" or sp.xtc_probability > 0 or not (0 <= sp.top_k < V)
                or not (0 <= sp.min_p <= 1)):
            return None
        from spec_engine import Sampling
        return Sampling(sp.temperature, top_p=sp.top_p, min_p=sp.min_p, top_k=sp.top_k,
                        presence=lg.presence_penalty or 0.0)

    def _serve_single(self, request, stream):
        rqueue, req, args = request
        cancel = getattr(req, "_nx_cancel", None)
        if cancel is not None and cancel.is_set():
            rqueue.put(Cancelled("client disconnected before its turn"))
            return
        CURRENT["req"] = req
        IDLE.clear()
        try:
            self._serve_one(rqueue, req, args, stream, cancel)
        finally:
            CURRENT["req"] = None
            IDLE.set()

    def _think_budget(self, req, initial_state):
        """(N, closing token, close tokens) for a request that asks "nx2": {"thinking_budget": N > 0} and whose prompt
        ends inside an open thinking block (the template's thinking generation prompt), else None"""
        opts = getattr(req, "_nx_opts", None) or {}
        try:
            n = int(opts.get("thinking_budget") or 0)
        except (TypeError, ValueError):
            n = 0
        ids = think_ids(self.model_provider.tokenizer)
        if n <= 0 or initial_state != "reasoning" or ids is None:
            return None
        return (n, ids[0], ids[1])

    @staticmethod
    def _think_info(req, tb, forced, thinking_tokens):
        """the request's thinking-budget outcome (usage and the /nx2/stats record); {} without a budget"""
        if not tb:
            return {}
        info = {"thinking_budget": tb[0], "thinking_forced": bool(forced), "thinking_tokens": thinking_tokens}
        req._nx_think = info
        return info

    def _serve_one(self, rqueue, req, args, stream, cancel):
        opts = getattr(req, "_nx_opts", None) or {}
        mode = None
        mp = self.model_provider
        if mp.long is not None and opts.get("long", True) and self._maybe_long(req, args.max_tokens):
            prompt = self._tokenize(mp.tokenizer, req, args)[0]
            if self.use_long(len(prompt), args.max_tokens) or opts.get("long") == "force":
                try:
                    self._serve_long(rqueue, req, args, stream, cancel, prompt, mode, opts)
                except Exception as e:
                    logging.exception("[nx2] long-context request failed")
                    rqueue.put(e)
                return
        if mp.spec is not None and not getattr(mp, "head_resident", True) and opts.get("spec", True):
            if mp.store is not None:
                mp.store.evict_all()                 # the long chat's cache to the SSD before the head comes back
            try:
                mp.restore_head()
            except Exception:
                logging.exception("[nx2] could not restore the MTP head; rebuilding the speculative decoder")
                mp.spec = mp.spec_native = mp.spec_long = None
                mp.spec_freed = True
        if mp.spec is None and mp.spec_freed and opts.get("spec", True):
            if mp.store is not None:
                mp.store.evict_all()                 # the long chat's cache to the SSD before the head comes back
            try:
                mp.build_spec()
            except Exception:
                logging.exception("[nx2] could not rebuild the speculative decoder; mlx-lm generation only")
                mp.spec_freed = False
        how = self._spec_ok(req, args) if (mp.spec is not None and opts.get("spec", True)) else None
        if how is None:
            t0 = time.perf_counter()
            if opts.get("fresh"):                     # tests: mlx-lm's path with a fresh prefill (no LRU cache)
                self.prompt_cache = S.LRUPromptCache(self.cli_args.prompt_cache_size)
            tb = self._think_budget(req, self._tokenize(mp.tokenizer, req, args)[3]) if opts.get(
                "thinking_budget") else None
            budget = ThinkBudget(*tb) if tb else None
            orig = S._make_logits_processors
            if budget is not None:                    # mlx-lm's loop: the close is forced by a logits processor
                req._nx_think = {"thinking_budget": tb[0], "proc": budget}
                S._make_logits_processors = lambda a, _o=orig: list(_o(a) or []) + [budget]
            try:
                super()._serve_single((rqueue, req, args), stream)
            finally:
                S._make_logits_processors = orig
            SEQ[0] += 1
            forced = budget.forced() if budget is not None else False
            RECENT.append({"seq": SEQ[0], "path": "mlx-lm", "seconds": round(time.perf_counter() - t0, 3),
                           "mode": mode, **({"thinking_budget": tb[0], "thinking_forced": forced,
                                             "thinking_tokens": tb[0] if forced else None} if tb else {}),
                           **({} if tb else {"thinking_forced": False})})
            return
        try:
            self._serve_spec(rqueue, req, args, stream, opts, cancel, mode, None if how == "greedy" else how)
        except Exception as e:
            logging.exception("[nx2] speculative request failed")
            rqueue.put(e)

    def _maybe_long(self, req, max_new):
        """cheap pre-check before tokenizing: can the request need the long path (use_long)? Characters bound tokens."""
        if getattr(req, "_nx_opts", {}).get("long") == "force":
            return True
        body = getattr(req, "_nx_body", None)
        if not isinstance(body, dict):
            return True
        n = len(json.dumps(body.get("messages") or body.get("prompt") or "", ensure_ascii=False))
        return self.use_long(n + len(json.dumps(body.get("tools") or [])) + 256, max_new)

    def use_long(self, n, max_new):
        """the long path for an n-token prompt + max_new reply tokens: past the measured speculative cutoff
        (LONG_TOKENS: speed crossover and prefill peak), or when the speculative path's K/V for prompt + reply would
        not fit the memory budget (it grows while decoding)"""
        return n > LONG_TOKENS or self.model_provider.spec_peak_gb(n, max_new) > LONG_BUDGET_GB

    @staticmethod
    def long_mode(req) -> bool:
        """long mode for this request: its "nx2": {"long_mode": ...} if given, else the server's NX2_LONG_MODE"""
        v = (getattr(req, "_nx_opts", None) or {}).get("long_mode")
        return LONG_MODE if v is None else bool(v)

    @staticmethod
    def position_reserve(opts):
        value = opts.get("position_reserve", 0)
        return min(value, NATIVE_MAX) if isinstance(value, int) and not isinstance(value, bool) and value > 0 else 0

    def long_plan(self, n, max_new, long_mode=False, carried=False, position_reserve=0):
        """the provider's plan (NX2ModelProvider.long_plan)"""
        return self.model_provider.long_plan(n, max_new, long_mode, carried, position_reserve)

    def long_fit(self, max_new, long_mode, hi):
        """the largest prompt (<= hi tokens) with a plan for this reply length"""
        lo = 0
        while lo < hi:
            mid = (lo + hi + 1) // 2
            if self.long_plan(mid, max_new, long_mode) is not None:
                lo = mid
            else:
                hi = mid - 1
        return lo

    def long_error(self, n, max_new, long_mode=False):
        """the client-facing reason a plan is None. It starts the way OpenAI-compatible clients recognise an overflow
        (pi, for example, compacts and retries on it): "Input length (N) exceeds model's maximum context length
        (M)." with N the prompt tokens and M the most prompt tokens that fit with this max_tokens; details follow."""
        if n + max_new > NATIVE_MAX and not long_mode:
            m = max(NATIVE_MAX - max_new, 0)
            fit = self.long_fit(max_new, True, max(LONG_MODE_MAX - max_new, 0))
            detail = (f" The limit is {NATIVE_MAX:,} positions including the reply ({n} prompt tokens + {max_new} "
                      f"max_tokens = {n + max_new}). Long mode (\"nx2\": {{\"long_mode\": true}}) reads up to {fit} "
                      f"prompt tokens with this max_tokens, for finding distinct facts (similar items past ~235K are "
                      f"often confused).")
        else:
            m = self.long_fit(max_new, long_mode, n)
            if long_mode and n + max_new > LONG_MODE_MAX:
                detail = (f" Long mode is measured up to {LONG_MODE_MAX:,} positions including the reply ({n} prompt "
                          f"tokens + {max_new} max_tokens = {n + max_new}).")
            else:
                detail = (f" This machine's memory holds at most {m} prompt tokens with {max_new} max_tokens"
                          f"{' in long mode' if long_mode else ''}: lower max_tokens or shorten the conversation.")
        return f"Input length ({n}) exceeds model's maximum context length ({m})." + detail

    def _carry_long(self, sess, kind, s, plan, capacity):
        """a session of another plan as a long-path session at this plan (resumable at s): the speculative session's
        dense K/V become paged stores (patch.paged_from_dense's per-layer from_dense, its delta-rule states at s kept),
        or a long session of other widths is re-stored at this plan's widths (patch.convert_widths); one layer at a time.
        Later tokens differ slightly from a fresh long-path prefill (quantized past keys and values)."""
        from paged_cache import PagedKVCache, SparsePolicy
        from mlx_lm.models.cache import ArraysCache
        mp = self.model_provider
        lp = mp.long["patch"]
        pol = SparsePolicy(**plan["policy"])
        if kind == "short":
            snap = next(sp for sp in sess["snaps"] if sp["pos"] == s)
            early = [sp for sp in sess["snaps"] if sp["pos"] < s][:2]
            if early and mp.store is not None:       # its early part stays a speculative session: after the client
                e = max(sp["pos"] for sp in early)   # compacts, the system prompt + tools are still a stored prefix
                mp.store.put({"tokens": list(sess["tokens"][:e]), "snaps": early, "cap": e, "step": sess["step"],
                              "kv": [(K[:, :, :e], V[:, :, :e]) for K, V in sess["kv"]],
                              "mkv": tuple(a[:, :, :e] for a in sess["mkv"])})
                mp.store.evict_all()                 # to the SSD: the long prefill needs the RAM
            kv, sess["mkv"] = sess["kv"], None
            cache, aj, gj = [], 0, 0
            for i, layer in enumerate(mp.model.layers):
                if layer.is_linear:
                    c = ArraysCache(size=2)
                    c[0], c[1] = snap["conv"][gj], snap["S"][gj]
                    gj += 1
                else:
                    K, V = kv[aj]
                    kv[aj] = None                        # the dense layer goes as soon as it is paged
                    c = PagedKVCache.from_dense(K, V, s, pol, i, bits=plan["bits"], exact=plan["exact"],
                                                capacity=max(capacity, s + 1))
                    del K, V                             # (the _own: the store keeps no view of the dense arrays)
                    aj += 1
                cache.append(c)
            paged = [c for c in cache if LongCodec._paged(c)]
            snaps = [{"pos": s, "xbase": [c.xbase for c in paged], "xk": [c.xk for c in paged],
                      "xv": [c.xv for c in paged], "conv": [c[0] for c in cache if not LongCodec._paged(c)],
                      "S": [c[1] for c in cache if not LongCodec._paged(c)]}]
            return {"cache": cache, "snaps": snaps}
        if kind == f"long:{plan['k_bits']}/{plan['v_bits']}":      # same widths, another prefill chunk: as it is
            return {"cache": sess["cache"], "snaps": [sp for sp in sess["snaps"] if sp["pos"] <= s]}
        cache = lp.convert_widths(sess["cache"], plan["bits"], exact=plan["exact"],
                                  capacity=max(capacity, max(c.cap for c in sess["cache"] if LongCodec._paged(c))))
        for c in cache:
            if LongCodec._paged(c):
                c.policy = pol
        return {"cache": cache, "snaps": [sp for sp in sess["snaps"] if sp["pos"] <= s]}

    def _serve_long(self, rqueue, req, args, stream, cancel, prompt, mode, opts=None):
        """the paged sparse KV cache, resumed from this chat's long session when one matches. Sampled requests that
        the speculative decoder takes (_spec_ok): the prefill as mlx-lm's (same chunks), then speculative decoding on
        the paged stores (SpecDecoder.generate_paged); every other request: mlx-lm's generation (sampler, logits
        processors, seed)."""
        from mlx_lm.generate import generate_step
        request_started = time.perf_counter()
        mx.reset_peak_memory()
        opts = opts or {}
        mp = self.model_provider
        model, tok, L, store = mp.model, mp.tokenizer, mp.long, mp.store
        lmode = self.long_mode(req)
        plan = self.long_plan(len(prompt), args.max_tokens, lmode, position_reserve=self.position_reserve(opts))
        if plan is None:
            raise ContextTooLong(self.long_error(len(prompt), args.max_tokens, lmode))
        yf = plan.get("yarn_factor")
        if yf:
            req._nx_long_info = {"long_mode": True, "yarn_factor": yf, "note": LONG_MODE_NOTE}
        marks = gen_marks(prompt, tok) if LONG_MARKS else []
        keep = LONG_SNAPSHOTS

        def derive(pl):
            """the plan's store kind, chunk, capacities and chunk boundaries"""
            k = (f"long:{pl.get('k_bits', pl['bits'])}/{pl.get('v_bits', pl['bits'])}"       # store widths,
                 + (f":y{yf}" if yf else ""))                                                # YaRN factor
            st_ = pl["prefill_step"]
            w_ = pl["capacity"]                      # prompt + max_tokens (+ headroom): what admission counted
            n_ = min(w_, len(prompt) + min(args.max_tokens, LONG_REPLY_ALLOC) + 512)   # what this turn needs now
            b_ = long_boundaries(len(prompt) - 1, marks, st_)
            # allocated when the store is created or grown (growth then waits LONG_GROW positions, not one per turn)
            return k, st_, w_, n_, min(w_, n_ + min(LONG_GROW, LONG_HEADROOM)), b_, set(b_)
        kind, step, worst, need, alloc, bounds, bset = derive(plan)
        how = None                                   # a Sampling: speculative decoding on the paged stores
        if LONG_SPEC and getattr(mp, "spec_long", None) is not None and opts.get("spec", True):
            how = self._spec_ok(req, args)
            how = how if (how is not None and how != "greedy") else None
        head = "kept"
        t_h = time.perf_counter()
        self.prompt_cache = S.LRUPromptCache(self.cli_args.prompt_cache_size)  # release fallback caches before restore
        mx.clear_cache()
        if LONG_FREE_HEAD and mp.spec is not None:
            # Restore/conversion can temporarily hold a source and destination layer. Free the head before
            # lookup too; generate_paged restores it after prefill only when decode has enough room.
            if env("NX2_LONG_HEAD_OFFLOAD", "1") == "1":
                head = "offloaded" if mp.head_resident else "out"
                mp.offload_head()
            else:
                mp.free_spec()
                head, how = "freed", None
        head_out_s = time.perf_counter() - t_h
        sess, s, where, carry = None, 0, None, None
        t_take = time.perf_counter()
        if store is not None and opts.get("evict"):
            store.evict_all()
        if store is not None and opts.get("reuse", True):     # same store widths (the kind says it)
            sess, s, where = store.take(prompt[:-1], step, kind=kind, evict_others=True)
            if sess is not None and L["patch"].needs_reprefill(sess["cache"], len(prompt) + args.max_tokens,
                                                               original_max=NATIVE_MAX):
                sess, s, where = None, 0, "re-prefill (YaRN)"    # its rotary embedding is too short for this chat
            plan_c = self.long_plan(len(prompt), args.max_tokens, lmode, carried=True,
                                    position_reserve=self.position_reserve(opts)) if (
                sess is None and LONG_CARRY and not yf) else None   # a carried prefill holds more (measured)
            if plan_c is not None:                   # the plan changed: another width, or the 94,208 crossing
                bset_c = derive(plan_c)[6]
                carry = store.take_carry(prompt[:-1], plan_c["prefill_step"], lambda k: k == "short" or (
                    k.startswith("long:") and ":y" not in k),        # same widths at another chunk: taken as is
                    pos_ok=lambda p: p in bset_c, evict_others=True)   # a chunk boundary of that plan's prefill
                if carry[0] is not None:
                    s, where = carry[1], carry[2]
                    plan = plan_c
                    kind, step, worst, need, alloc, bounds, bset = derive(plan)
                else:
                    carry = None
        t_take = time.perf_counter() - t_take
        if store is not None:
            store.evict_all()                        # the long prompt's cache needs the RAM: the others to the SSD
        mem = {"start": mx.get_active_memory() / 1e9, "lookup_peak": mx.get_peak_memory() / 1e9}
        tm = {"take": round(t_take, 3)}
        mx.clear_cache()
        tm["head_out"] = round(head_out_s, 3)
        mem["freed"] = mx.get_active_memory() / 1e9
        mx.reset_peak_memory()
        stop_sequences, text_sm = self._make_state_machine(mp.model_key, tok, args.stop_words)
        initial_state = self._tokenize(tok, req, args)[3]
        ctx = S.GenerationContext(has_thinking=tok.has_thinking, has_tool_calling=tok.has_tool_calling,
                                  tool_parser=tok.tool_parser, text_sm=text_sm, initial_state=initial_state,
                                  prompt=prompt)
        req._nx_ctx_long = ctx                  # the disconnect watcher stops it
        rqueue.put(ctx)
        t_conv, grown = time.perf_counter(), False
        if carry is not None:                        # converted, not re-prefilled (from_dense / convert_widths)
            sess = self._carry_long(carry[0], carry[3], s, plan, alloc)
        tm["carry"] = round(time.perf_counter() - t_conv, 3)
        if sess is not None and min(c.cap for c in sess["cache"] if LongCodec._paged(c)) < need:
            L["patch"].grow_cache(sess["cache"], alloc)   # was "too small" -> re-prefill; one layer at a time
            grown = True
        t_conv = time.perf_counter() - t_conv
        mem["ready"], mem["ready_peak"] = mx.get_active_memory() / 1e9, mx.get_peak_memory() / 1e9
        if sess is not None:                         # resume: the cache as a fresh prefill had it at position s
            cache = sess["cache"]
            snap = next(sp for sp in sess["snaps"] if sp["pos"] == s)
            pj = gj = 0
            for c in cache:
                if LongCodec._paged(c):
                    c.offset, c.xbase = s, snap["xbase"][pj]
                    c.xk, c.xv = snap["xk"][pj], snap["xv"][pj]
                    c.policy._shared = None
                    c.last_selected = None
                    pj += 1
                else:
                    c[0], c[1] = snap["conv"][gj], snap["S"][gj]
                    gj += 1
            snaps = [sp for sp in sess["snaps"] if sp["pos"] <= s]
            h0 = snap.get("h")
        else:
            s, snaps, h0 = 0, [], None
            from paged_cache import SparsePolicy
            cache = L["patch"].make_cache(model, SparsePolicy(**plan["policy"]), bits=plan["bits"], exact=plan["exact"],
                                          capacity=alloc, yarn_factor=yf, original_max=NATIVE_MAX)
        ctx.prompt_cache_count = s
        if args.seed is not None:
            mx.random.seed(args.seed)
        em = Emitter(rqueue, tok, stop_sequences.matcher(), args.max_tokens, ctx, cancel,
                     thinking_open=initial_state == "reasoning")
        ring = HRing(LONG_MTP_WINDOW if LONG_SPEC else 0, h0, s)   # the MTP head's window input (resumes with the chat)
        last_mark = marks[-1] if marks and s < marks[-1] < len(prompt) - 1 else None   # this turn's own generation
                                                                                         # prompt: snapshot there
        grid_pts = set(bounds) - set(marks)          # grid boundaries (counted from the previous mark): snapshots too

        def progress(done, total):
            if cancel is not None and cancel.is_set():
                raise Cancelled("client disconnected during prefill")
            at = s + done                            # a chunk end on the grid, or this turn's gen mark: snapshot
            if done and (at in grid_pts or at == last_mark) and at <= len(prompt) - 1:
                sp = {"pos": at, "xbase": [], "xk": [], "xv": [], "conv": [], "S": [], "h": ring.tail()}
                for c in cache:
                    if LongCodec._paged(c):
                        sp["xbase"].append(c.xbase)
                        sp["xk"].append(c.xk)
                        sp["xv"].append(c.xv)
                    else:
                        sp["conv"].append(c[0])
                        sp["S"].append(c[1])
                snaps.append(sp)
                del snaps[:-keep]
            rqueue.put((s + done, len(prompt)))

        tb = self._think_budget(req, initial_state)  # the thinking budget, if asked for and thinking is open
        think_out, box = None, {}
        t0 = time.perf_counter()
        n = 0
        decode, spec_info, acc, n_chunks = "plain", {}, [], None
        try:
            with wired_limit(model, [stream]):
                paged = [c for c in cache if LongCodec._paged(c)]
                box["cap"] = min(c.cap for c in paged)

                def grow_ahead(rows=1):
                    if paged[0].offset + 64 + rows >= box["cap"] and box["cap"] < worst:   # one layer at a time
                        box["cap"] = L["patch"].grow_cache(cache, min(worst, box["cap"] + LONG_GROW))

                t_p = time.perf_counter()
                n_chunks = self._long_prefill(prompt, s, cache, step, progress, ring, marks)
                tm["prefill"] = round(time.perf_counter() - t_p, 3)
                hist = mx.array(prompt[:-1], dtype=mx.int32)      # the processors see the whole prompt, as before

                def procs():                          # (+ the thinking budget's close, forced as generated tokens)
                    own = [lambda toks, lg, _p=p_: _p(mx.concatenate([hist, toks]), lg)
                           for p_ in (S._make_logits_processors(args) or [])]
                    if tb:
                        box["budget"] = ThinkBudget(*tb)
                        own.append(box["budget"])
                    return own

                if how is None:
                    mem["prefilled"], mem["prefill_peak"] = mx.get_active_memory() / 1e9, mx.get_peak_memory() / 1e9
                    progress(len(prompt) - s, len(prompt) - s)
                    for t, _ in generate_step(mx.array(prompt[-1:]), model, max_tokens=args.max_tokens,
                                              sampler=S._make_sampler(args, tok), logits_processors=procs(),
                                              prompt_cache=cache, prefill_step_size=step):
                        n += 1
                        if em.feed([int(t)]):
                            break
                        grow_ahead()
                else:
                    h_tail = ring.tail()
                    ring.parts = []
                    mem["prefilled"], mem["prefill_peak"] = mx.get_active_memory() / 1e9, mx.get_peak_memory() / 1e9
                    extra = 0.0 if mp.head_resident else mp.head_gb
                    if mem["prefilled"] + extra + LONG_SPEC_MARGIN_GB > LONG_BUDGET_GB:
                        decode = "plain (no room for the head)"
                        h_tail = None
                        for t, _ in generate_step(mx.array(prompt[-1:]), model, max_tokens=args.max_tokens,
                                                  sampler=S._make_sampler(args, tok), logits_processors=procs(),
                                                  prompt_cache=cache, prefill_step_size=step):
                            n += 1
                            if em.feed([int(t)]):
                                break
                            grow_ahead()
                    else:
                        decode = "spec"
                        t_h = time.perf_counter()
                        mp.restore_head()
                        spec_info["head_restore_s"] = round(time.perf_counter() - t_h, 3)
                        mem["head"] = mx.get_active_memory() / 1e9
                        mx.reset_peak_memory()        # from here: the decode's own peak (decode_peak)
                        dec = mp.spec_long
                        rows = dec.k + 1

                        def on_token(toks):
                            if em.feed(toks):
                                return True
                            grow_ahead(rows)
                            return False

                        grow_ahead(rows)
                        progress(len(prompt) - s, len(prompt) - s)
                        spec_info["window_sum"] = (round(float(mx.sum(h_tail.astype(mx.float32)).item()), 3)
                                                   if h_tail is not None else None)   # tests: resume-independent
                        hb = [h_tail]
                        h_tail = None                 # the decoder drops its own reference once the window is in
                        out, acc, info = dec.generate_paged(prompt, cache, hb.pop(), args.max_tokens,
                                                            on_token=on_token, sampling=how, seed=args.seed,
                                                            think_budget=tb)
                        think_out = (dec.budget_hit, dec.thinking_tokens)
                        n = len(out)
                        spec_info.update(k=dec.k, window=info["window"], steps=len(acc), fused=dec.paged_fused,
                                         tokens_per_step=round((sum(acc) + len(acc)) / max(len(acc), 1), 3))
        except Cancelled:
            pass
        if think_out is None and tb and box.get("budget") is not None:
            f_ = box["budget"].forced()              # mlx-lm's decode: the processor knows
            think_out = (f_, tb[0] if f_ else None)
        think = self._think_info(req, tb, *(think_out or (False, None)))
        if not em.finished:
            em.detok.finalize()
            em._put(em.detok.last_segment, 0, "stop")
        t1 = time.perf_counter()
        mem["end"], mem["gen_peak"] = mx.get_active_memory() / 1e9, mx.get_peak_memory() / 1e9
        if "head" in mem:                            # the speculative decode reset the peak after the prefill
            mem["decode_peak"] = mem["gen_peak"]
            mem["gen_peak"] = max(mem["gen_peak"], mem.get("prefill_peak", 0.0))
        kv_gb = round(L["patch"].kv_nbytes(cache) / 2**30, 3)
        if store is not None and opts.get("store", True) and snaps:
            mx.eval([c.state for c in cache])
            store.put({"kind": kind, "tokens": list(prompt[:-1]), "step": step, "cache": cache, "snaps": snaps,
                       "bits": plan["bits"], "exact": plan["exact"], "policy": plan["policy"], "yarn_factor": yf,
                       "original_max": NATIVE_MAX}, kind=kind)
        rqueue.put(None)
        SEQ[0] += 1
        RECENT.append({"seq": SEQ[0], "path": "long-spec" if decode == "spec" else "long", "decode": decode,
                       "thinking_forced": False, **think,
                       "head": head, "spec": spec_info or None, "prompt": len(prompt), "reused": s, "from": where,
                       "prefilled": len(prompt) - 1 - s, "chunks": n_chunks,
                       "gen_marks": len(marks), "snapshots": [sp["pos"] for sp in snaps],
                       "kind": kind, "step": step, "capacity": min(c.cap for c in cache if LongCodec._paged(c)),
                       "planned_capacity": worst, "long_mode": lmode, "yarn_factor": yf,
                       "carried_from": carry[3] if carry else None, "grown": grown, "carry_s": round(t_conv, 3),
                       "mem_gb": {k: round(v, 2) for k, v in mem.items()},
                       "planned_peak_gb": plan["planned_peak_gb"], "extra_gb": plan.get("extra_gb"),
                       "budget_gb": plan["budget_gb"], "peak_gb": round(max(mem.values()), 2),
                       "tokens": em.n, "ttft_s": round(em.t_first - request_started, 3) if em.t_first else None,
                       "session_lookup_s": round(t_take, 4),
                       "t_s": dict(tm, grow=round(t_conv - tm.get("carry", 0.0), 3),
                                   head_in=spec_info.get("head_restore_s")),
                       "decode_tps": round(max(em.n - 1, 0) / max(t1 - em.t_first, 1e-9), 1) if em.t_first else None,
                       "kv_gb": kv_gb, "mode": mode})
        del cache, snaps, sess
        mx.clear_cache()

    def _long_prefill(self, prompt, s, cache, step, progress, ring, marks=()):
        """prompt[s:-1] into the paged stores in chunks that end at long_boundaries(...) (marks: the positions after
        "<|im_start|>assistant\n"; none: every step positions from 0, mlx-lm's generate_step chunks), the same
        boundaries a fresh prefill of the chat uses, so every boundary state equals a fresh prefill's; each chunk's
        model-body output goes into ring (the MTP head's input for the last positions; progress() snapshots take its
        tail). Returns the number of chunks."""
        body = self.model_provider.model.language_model.model
        end, T = len(prompt) - 1, len(prompt) - s
        ends = [b for b in long_boundaries(end, marks, step) if b > s] + [end]
        a, n_chunks = s, 0
        progress(0, T)
        for b in ends:
            if b <= a:
                continue
            h = body(mx.array(prompt[a:b])[None], cache=cache)
            mx.eval([c.state for c in cache] + [h])
            ring.push(h)
            del h
            n_chunks += 1
            a = b
            progress(a - s, T)
            mx.clear_cache()
        return n_chunks

    def _serve_spec(self, rqueue, req, args, stream, opts, cancel, mode, sampling=None):
        mp = self.model_provider
        model, tokenizer, dec, store = mp.model, mp.tokenizer, mp.spec, mp.store
        if sampling is not None and getattr(mp, "spec_native", None) is not None:
            dec = mp.spec_native                     # sampled: the faster, not row-exact verify pass
        prompt, _, _, initial_state, _ = self._tokenize(tokenizer, req, args)
        if len(prompt) < 2:                          # nothing to prefill: mlx-lm's own path
            return S.ResponseGenerator._serve_single(self, (rqueue, req, args), stream)
        stop_sequences, text_sm = self._make_state_machine(mp.model_key, tokenizer, args.stop_words)
        ctx = S.GenerationContext(has_thinking=tokenizer.has_thinking, has_tool_calling=tokenizer.has_tool_calling,
                                  tool_parser=tokenizer.tool_parser, text_sm=text_sm, initial_state=initial_state,
                                  prompt=prompt)
        rqueue.put(ctx)
        if opts.get("evict"):
            store.evict_all()
        sess, where = None, None
        t0 = time.perf_counter()
        if opts.get("reuse", True):                  # greedy: grid snapshots only (bit-identity); sampled: any
            sess, _, where = store.take(prompt[:-1], dec.prefill_step, exact_ok=sampling is not None and EXACT_END)
        peak = mp.spec_peak_gb(len(prompt), args.max_tokens)
        if len(prompt) > SPEC_EVICT_TOKENS or sum(e["nbytes"] for e in store.ram) / 1e9 + peak > LONG_BUDGET_GB:
            store.evict_all()                        # the memory is needed: other chats' caches to the SSD
        t_take = time.perf_counter() - t0
        dec.session = sess
        dec.exact_marks = gen_prompt_mark(prompt, tokenizer) if sampling is not None and EXACT_END else ()
        keep = sess if not opts.get("store", True) else None   # store false: the store ends as it began
        mx.reset_peak_memory()
        mem = {"start": mx.get_active_memory() / 1e9}
        sess = None              # the decoder frees the session's K/V once copied into its buffers: hold no reference
        em = Emitter(rqueue, tokenizer, stop_sequences.matcher(), args.max_tokens, ctx, cancel,
                     thinking_open=initial_state == "reasoning")

        def progress(done, total):
            if cancel is not None and cancel.is_set():
                raise Cancelled("client disconnected during prefill")
            rqueue.put((done, total))

        feed = em.feed

        def on_token(toks):                          # the first token: the prefill's peak, apart from decoding
            if "prefill_peak" not in mem:
                mem["prefill_peak"], mem["prefilled"] = mx.get_peak_memory() / 1e9, mx.get_active_memory() / 1e9
            return feed(toks)

        tb = self._think_budget(req, initial_state)
        t1 = time.perf_counter()
        try:
            with wired_limit(model, [stream]):
                out, acc = dec.generate(prompt, args.max_tokens, on_token=on_token, progress=progress,
                                        sampling=sampling, seed=args.seed,
                                        suffix=None if opts.get("suffix", True) else False, think_budget=tb)
        except Cancelled:                            # mid-prefill: keep the prefix done so far (or what was taken)
            part, dec.session = dec.session, None
            if opts.get("store", True) and part is not None:
                store.put(part)
            elif keep is not None:
                store.put(keep)
            raise
        t2 = time.perf_counter()
        if not em.finished:                          # cancelled between readouts: close the stream cleanly
            em.detok.finalize()
            em._put(em.detok.last_segment, out[-1] if out else 0, "stop")
        ctx.prompt_cache_count = dec.last_reused
        think = self._think_info(req, tb, dec.budget_hit, dec.thinking_tokens)
        mem["decoded"], mem["gen_peak"] = mx.get_active_memory() / 1e9, mx.get_peak_memory() / 1e9
        new_sess, dec.session = dec.session, None
        if opts.get("store", True) and new_sess is not None:
            store.put(new_sess)
        elif keep is not None:
            store.put(keep)
        del new_sess, keep
        rqueue.put(None)
        steps = max(len(acc), 1)
        ttft = (em.t_first - t1) if em.t_first else None
        SEQ[0] += 1
        rec = {"seq": SEQ[0], "path": "spec" if sampling is None else "spec-sampling", "k": dec.k,
               "verify": "row-exact" if dec is mp.spec else "native", "prompt": len(prompt), "reused": dec.last_reused, "from": where, "tokens": em.n,
               "steps": len(acc), "tokens_per_step": round((sum(acc) + len(acc)) / steps, 3),
               "ttft_s": round(ttft + t_take, 4) if ttft is not None else None, "session_lookup_s": round(t_take, 4),
               "decode_tps": round(em.n / max(t2 - em.t_first, 1e-9), 1) if em.t_first else None, "mode": mode,
               "kv_capacity": dec.cap, "kv_growths": dec.grow_events, "predicted_peak_gb": round(peak, 2),
               "peak_gb": round(mx.get_peak_memory() / 1e9, 2), "mem_gb": {k: round(v, 2) for k, v in mem.items()},
               "suffix": dict(dec.suffix_stats) if dec.suffix_stats else None, "thinking_forced": False, **think}
        RECENT.append(rec)
        logging.info(f"[nx2] {json.dumps(rec)}")


class NX2Handler(S.APIHandler):
    def do_GET(self):
        if self.path.rstrip("/") == "/nx2/stats":
            mp = self.response_generator.model_provider
            lg = getattr(mp, "long", None)
            body = json.dumps({"pid": os.getpid(), "runtime_revision": RUNTIME_REVISION, "sessions": mp.store.summary() if mp.store else None,
                               "long": {"reserve_gb": round(lg.get("reserve_gb", 0.0), 3), "budget_gb": LONG_BUDGET_GB,
                                        "extra_gb": {"fresh": round(max(LONG_EXTRA_GB, lg.get("reserve_gb", 0.0)), 3),
                                                     "carried": round(max(LONG_EXTRA_CARRIED_GB,
                                                                          lg.get("reserve_gb", 0.0)), 3)},
                                        "threshold": LONG_TOKENS, "chunks": long_rule()} if lg else None,
                               "spec_loaded": mp.spec is not None,
                               "head_resident": bool(mp.spec is not None and getattr(mp, "head_resident", False)),
                               "long_spec": {"on": LONG_SPEC, "k": LONG_SPEC_K, "mtp_window": LONG_MTP_WINDOW,
                                             "fused": LONG_SPEC_FUSED} if lg else None,
                               "memory": {"idle_gb": round(getattr(mp, "idle_gb", 0.0), 3),
                                          "kv_bytes_per_token": getattr(mp, "kv_bpt", 0), "kv_headroom": SPEC_KV_HEADROOM,
                                          "kv_grow": SPEC_KV_GROW, "budget_gb": LONG_BUDGET_GB,
                                          "active_gb": round(mx.get_active_memory() / 1e9, 3),
                                          "exact_snapshots": 3, "grid_snapshots": int(env("NX2_SNAPSHOTS", "2"))},
                               "suffix": SUFFIX,
                               "long_mode": {"max_tokens": lg.get("window"), "default_on": LONG_MODE,
                                             "native": NATIVE_MAX, "measured_up_to": LONG_MODE_MAX, "store": "3/3",
                                             "yarn": "per session, factor ceil(positions / native)",
                                             "budget_gb": LONG_BUDGET_GB,
                                             "note": LONG_MODE_NOTE} if lg else None,
                               "spec": mp.spec is not None, "fused_rows": mp.spec is not None and mp.spec.RB is not None,
                               "recent": list(RECENT)}).encode()
            self._set_completion_headers(200)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
            return
        return super().do_GET()

    def _nx_think_usage(self, resp):
        """the thinking budget's outcome in usage: thinking_forced, and the thinking tokens as OpenAI's
        completion_tokens_details.reasoning_tokens when known"""
        req = getattr(self, "_nx_req", None)
        info = getattr(req, "_nx_think", None)
        if info is None or not isinstance(resp.get("usage"), dict):
            return
        proc = info.get("proc")
        if proc is not None:                         # mlx-lm's own loop: the processor knows after the generation
            info = {"thinking_budget": info["thinking_budget"], "thinking_forced": proc.forced(),
                    "thinking_tokens": info["thinking_budget"] if proc.forced() else None}
        resp["usage"]["thinking_forced"] = bool(info.get("thinking_forced"))
        if info.get("thinking_tokens") is not None:
            resp["usage"]["completion_tokens_details"] = {"reasoning_tokens": int(info["thinking_tokens"])}

    def completion_usage_response(self, prompt_token_count=None, completion_token_count=None,
                                  prompt_cache_count=None):
        n = getattr(getattr(self, "_nx_req", None), "_nx_usage", None)
        resp = super().completion_usage_response(prompt_token_count, completion_token_count if n is None else n,
                                                 prompt_cache_count)
        info = getattr(getattr(self, "_nx_req", None), "_nx_long_info", None)
        if info:
            resp["nx2"] = dict(info)
        self._nx_think_usage(resp)
        return resp

    def generate_response(self, text, finish_reason, prompt_token_count=None, completion_token_count=None, *a, **kw):
        n = getattr(getattr(self, "_nx_req", None), "_nx_usage", None)
        if n is not None and completion_token_count is not None:
            completion_token_count = n
        resp = super().generate_response(text, finish_reason, prompt_token_count, completion_token_count, *a, **kw)
        info = getattr(getattr(self, "_nx_req", None), "_nx_long_info", None)
        if info and (finish_reason is not None or not self.stream):     # long mode past 262K: the last packet says so
            resp["nx2"] = dict(info)
        self._nx_think_usage(resp)
        return resp

    def _nx_long_header(self):
        req = getattr(self, "_nx_req", None)
        info = getattr(req, "_nx_long_info", None)
        if info:
            self.send_header("X-NX2-Long-Mode", f"yarn_factor={info['yarn_factor']}; {info['note']}")
        cl = getattr(req, "_nx_clamped", None)
        if cl:
            self.send_header("X-NX2-Max-Tokens", f"{cl[1]} (requested {cl[0]}; the prompt fits only with this many)")

    def _set_completion_headers(self, status_code: int = 200):
        super()._set_completion_headers(status_code)
        if status_code == 200:
            self._nx_long_header()

    def _set_stream_headers(self, status_code: int = 200):
        super()._set_stream_headers(status_code)
        if status_code == 200:
            self._nx_long_header()

    def _nx_error(self, status, message, code=None, param=None):
        body = json.dumps({"error": {"message": message, "type": "invalid_request_error", "param": param,
                                     "code": code}}).encode()
        self._set_completion_headers(status)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _nx_long_check(self, request):
        """a prompt for the long path whose plan is None (past 262,144 positions with the reply, or past the memory
        budget): the reason, else None. Runs before the request is queued, so the client gets a 400, not a crash."""
        from types import SimpleNamespace
        gen = self.response_generator
        mp = gen.model_provider
        mp.loaded.wait(timeout=900)                  # the first requests can arrive while the model loads
        if getattr(mp, "long", None) is None or getattr(mp, "model", None) is None:
            return None
        opts = request._nx_opts
        if not opts.get("long", True) or not gen._maybe_long(request, self.max_tokens):
            return None
        try:
            n = len(gen._tokenize(mp.tokenizer, request, SimpleNamespace(chat_template_kwargs=self.chat_template_kwargs))[0])
        except Exception:
            return None
        if not gen.use_long(n, self.max_tokens) and opts.get("long") != "force":
            return None
        lmode = gen.long_mode(request)
        reserve = gen.position_reserve(opts)
        plan = gen.long_plan(n, self.max_tokens, lmode, position_reserve=reserve)
        if plan is None and CLAMP and self.max_tokens > CLAMP_MIN and gen.long_plan(n, CLAMP_MIN, lmode, position_reserve=reserve) is not None:
            lo, hi = CLAMP_MIN, self.max_tokens - 1      # the prompt fits: the largest reply budget that does too
            while lo < hi:
                mid = (lo + hi + 1) // 2
                if gen.long_plan(n, mid, lmode, position_reserve=reserve) is not None:
                    lo = mid
                else:
                    hi = mid - 1
            logging.info(f"[nx2] max_tokens {self.max_tokens} -> {lo}: {n} prompt tokens fit with that reply budget")
            request._nx_clamped = (self.max_tokens, lo)
            self.max_tokens = lo
            plan = gen.long_plan(n, lo, lmode, position_reserve=reserve)
        if plan is None:
            return gen.long_error(n, self.max_tokens, lmode)
        if plan.get("yarn_factor"):                  # known before the headers go out
            request._nx_long_info = {"long_mode": True, "yarn_factor": plan["yarn_factor"], "note": LONG_MODE_NOTE}
        return None

    def handle_completion(self, request, stop_words):
        self._nx_req = request
        request._nx_body = self.body if isinstance(self.body, dict) else None
        request._nx_http_stream = bool(self.stream)
        request._nx_opts = (self.body.get("nx2") or {}) if isinstance(self.body, dict) else {}
        err = self._nx_long_check(request)
        if err is not None:
            logging.info(f"[nx2] refused: {err}")
            return self._nx_error(400, err, code="context_length_exceeded", param="messages")
        request._nx_cancel = threading.Event()
        done = threading.Event()
        sock = self.connection

        def watch():                                 # a closed socket = the client gave up: cancel the request
            while not done.is_set():
                try:
                    r, _, _ = select.select([sock], [], [], 0.1)
                    if not r:
                        continue
                    if sock.recv(1, socket.MSG_PEEK):
                        time.sleep(0.25)             # pipelined bytes, not a close
                        continue
                except (OSError, ValueError):
                    pass
                request._nx_cancel.set()
                for name in ("_nx_ctx", "_nx_ctx_long"):
                    ctx = getattr(request, name, None)
                    if ctx is not None:
                        ctx.stop()
                return

        th = threading.Thread(target=watch, daemon=True)
        th.start()
        try:
            super().handle_completion(request, stop_words)
        except (BrokenPipeError, ConnectionResetError):       # the client left; its generation is stopped
            request._nx_cancel.set()
            logging.info("[nx2] client disconnected")
        finally:
            done.set()


def run(host, port, model_provider, server_class=S.ThreadingHTTPServer, handler_class=S.APIHandler):
    prompt_cache = S.LRUPromptCache(model_provider.cli_args.prompt_cache_size)
    response_generator = NX2ResponseGenerator(model_provider, prompt_cache)
    S._run_http_server(host, port, response_generator, server_class=server_class, handler_class=NX2Handler)


def save_on_exit(signum, frame):
    """SIGTERM / SIGINT: stop the running generation (its session goes back to the store), write the RAM sessions
    to the SSD, exit."""
    logging.info(f"[nx2] signal {signum}: saving sessions")
    try:
        req = CURRENT["req"]
        if req is not None:
            ev = getattr(req, "_nx_cancel", None)
            if ev is not None:
                ev.set()
            for name in ("_nx_ctx", "_nx_ctx_long"):
                ctx = getattr(req, name, None)
                if ctx is not None:
                    ctx.stop()
            IDLE.wait(10)
        mp = PROVIDER[0]
        if mp is not None and mp.store is not None:
            mp.store.evict_all()
            logging.info(f"[nx2] sessions saved: {mp.store.summary()}")
    except Exception:
        logging.exception("[nx2] saving sessions at exit failed")
    logging.shutdown()
    os._exit(0)


def main():
    if "--port" not in sys.argv:
        sys.argv += ["--port", env("NX2_PORT", "8090")]
    mx.set_cache_limit(int(MLX_CACHE_GB * 2**30))
    signal.signal(signal.SIGTERM, save_on_exit)
    signal.signal(signal.SIGINT, save_on_exit)
    from nibbler.load import load as nibbler_load
    S.load = nibbler_load                      # Qwen3.6 checkpoints load into nibbler/model.py's graph
    S.ModelProvider = NX2ModelProvider
    S.run = run
    S.main()


if __name__ == "__main__":
    main()

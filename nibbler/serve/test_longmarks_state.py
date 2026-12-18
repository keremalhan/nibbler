"""The long path's state at a generation-prompt snapshot equals a fresh prefill's, bit for bit (toy package;
in process, the server's own prefill code nx2_server._long_prefill and HRing). A coding agent's request shape: tools, thinking
kwargs with preserve_thinking.
  1 turn 1's prompt prefilled; snapshot at its generation prompt (after the last "<|im_start|>assistant\\n"); its
    tail prefilled and decode rows appended past it (as a reply does); then the snapshot restored as a resume does
    and turn 2's prompt (turn 1 + assistant + tool result + generation prompt) prefilled from there
  2 turn 2's prompt prefilled from position 0 on a new cache
  -> every paged store (keys, values, page summaries, exact sinks and window), every delta-rule state and the MTP
     head's window input are identical; also with an exact window that shifts inside the resumed part (window 128),
     at two store widths (8/8, 3/3), in long mode's windowed prefill (YaRN, small window)
  3 control: with the grid-only rule (chunks never split at generation prompts) the same resume at the generation
    prompt differs from the fresh prefill (so check 1 measures something)
  python nibbler/serve/test_longmarks_state.py --toy-dir DIR
"""
import argparse, importlib.util, json, os, sys, types

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
ap = argparse.ArgumentParser()
ap.add_argument("--toy-dir", required=True)
A = ap.parse_args()
os.environ.setdefault("NX2_LONG_EXACT", "128")
sys.argv = [sys.argv[0]]
sys.path.insert(0, HERE)
import mlx.core as mx  # noqa: E402
import numpy as np  # noqa: E402
import nx2_server as NX  # noqa: E402
sys.path.insert(0, ROOT)
from nibbler.load import load  # noqa: E402

model, tok = load(A.toy_dir, trust_remote_code=True)
d = f"{ROOT}/nibbler/longctx"
if d not in sys.path:
    sys.path.append(d)
_spec = importlib.util.spec_from_file_location("longctx_patch", f"{d}/patch.py")
lp = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(lp)
from paged_cache import PagedKVCache, SparsePolicy  # noqa: E402
lp.enable(model)
gen = types.SimpleNamespace(model_provider=types.SimpleNamespace(model=model))
ok = True


def check(name, cond, info=""):
    global ok
    ok &= bool(cond)
    print(("PASS " if cond else "FAIL ") + name + (f"  {info}" if info else ""), flush=True)


TOOLS = [{"type": "function", "function": {"name": "read_file", "description": "Read a file of the workspace.",
                                           "parameters": {"type": "object", "properties": {"path": {"type": "string"}},
                                                          "required": ["path"]}}}]
SYSTEM = {"role": "system", "content": "You are a coding agent. Use the tools when they help."}
src = ""
for comp in ("mtp", "serve"):
    dd = f"{ROOT}/nibbler/{comp}"
    for f in sorted(os.listdir(dd)):
        if f.endswith(".py") and not f.startswith("._"):
            src += open(os.path.join(dd, f), errors="ignore").read()
ids = tok.encode(src)


def render(msgs, think):
    return tok.apply_chat_template([SYSTEM] + msgs, tools=TOOLS, add_generation_prompt=True, enable_thinking=think,
                                   preserve_thinking=True)


u = [{"role": "user", "content": "Read this:\n" + tok.decode(ids[:3500]) + "\nWhat does it do?"}]
call = {"id": "c1", "type": "function", "function": {"name": "read_file", "arguments": {"path": "a.py"}}}
t2 = u + [{"role": "assistant", "content": "Let me look at a.py.", "tool_calls": [call]},
          {"role": "tool", "tool_call_id": "c1", "content": tok.decode(ids[5000:5700])}]
P1, P2 = render(u, True), render(t2, False)


def state(cache, ring):
    out = {}
    for i, c in enumerate(cache):
        if isinstance(c, PagedKVCache):
            n = c.offset
            parts = (list(c.k) if isinstance(c.k, tuple) else [c.k]) + (list(c.v) if isinstance(c.v, tuple) else [c.v])
            for j, a in enumerate(parts):
                out[f"{i}.kv{j}"] = np.array(a[..., :n, :].astype(mx.float32) if a.dtype != mx.uint32 else a[..., :n, :])
            out[f"{i}.summ"] = np.array(c.summ[:, :, : n // c.page, :].astype(mx.float32))
            if c.xk is not None:
                out[f"{i}.x"] = (c.xbase, np.array(c.xk[..., : n - c.xbase, :].astype(mx.float32)),
                                 np.array(c.xv[..., : n - c.xbase, :].astype(mx.float32)))
            if c.sk is not None:
                out[f"{i}.s"] = (np.array(c.sk.astype(mx.float32)), np.array(c.sv.astype(mx.float32)))
            out[f"{i}.n"] = n
        else:
            out[f"{i}.conv"] = np.array(c[0].astype(mx.float32))
            out[f"{i}.S"] = np.array(c[1].astype(mx.float32))
    t = ring.tail()
    out["h"] = np.array(t.astype(mx.float32)) if t is not None else None
    return out


def same(a, b):
    bad = []
    for k in a:
        x, y = a[k], b.get(k)
        if isinstance(x, tuple):
            eq = all((np.array_equal(p, q) if isinstance(p, np.ndarray) else p == q) for p, q in zip(x, y))
        elif isinstance(x, np.ndarray):
            eq = y is not None and x.shape == y.shape and np.array_equal(x, y)
        else:
            eq = x == y
        if not eq:
            bad.append(k)
    return bad


def run(bits, step, policy, yarn, marks_on):
    W = 2048
    mk = (lambda p: NX.gen_marks(p, tok)) if marks_on else (lambda p: [])

    def new():
        return lp.make_cache(model, SparsePolicy(**policy), bits=bits, exact=128, capacity=len(P2) + 512,
                             yarn_factor=yarn, original_max=4096 if yarn else 262144)
    nop = lambda done, total: None
    # 1 incremental: turn 1 to its generation prompt (snapshot), its tail, a reply's decode rows; resume; turn 2
    c1 = new()
    ring = NX.HRing(W, None, 0)
    m1 = mk(P1)
    gm = NX.gen_marks(P1, tok)[-1]                       # control (marks off): the same position, grid-only chunks
    NX.NX2ResponseGenerator._long_prefill(gen, P1[:gm + 1], 0, c1, step, nop, ring, m1)   # prompt[0:gm]
    snap = {"x": [(c.xbase, c.xk, c.xv) for c in c1 if isinstance(c, PagedKVCache)],
            "g": [(c[0], c[1]) for c in c1 if not isinstance(c, PagedKVCache)], "h": ring.tail()}
    NX.NX2ResponseGenerator._long_prefill(gen, P1, gm, c1, step, nop, NX.HRing(W, snap["h"], gm), m1)
    for _ in range(40):                                  # decode rows past the prompt (overwritten on resume)
        model(mx.array([[int(np.random.randint(0, 1000))]]), cache=c1)
    mx.eval([c.state for c in c1])
    pj = gj = 0
    for c in c1:                                         # the server's resume
        if isinstance(c, PagedKVCache):
            c.offset = gm
            c.xbase, c.xk, c.xv = snap["x"][pj]
            c.policy._shared = None
            pj += 1
        else:
            c[0], c[1] = snap["g"][gj]
            gj += 1
    ring1 = NX.HRing(W, snap["h"], gm)
    NX.NX2ResponseGenerator._long_prefill(gen, P2, gm, c1, step, nop, ring1, mk(P2))
    s1 = state(c1, ring1)
    # 2 fresh
    c2 = new()
    ring2 = NX.HRing(W, None, 0)
    NX.NX2ResponseGenerator._long_prefill(gen, P2, 0, c2, step, nop, ring2, mk(P2))
    s2 = state(c2, ring2)
    return gm, same(s1, s2)


print(f"     chunking rule {NX.long_rule()}", flush=True)       # also sets short_rows when supported
pol = dict(NX.LONG_POLICY)
for bits, step, policy, yarn, name in (((8, 8), 1024, pol, None, "8/8, step 1024"),
                                       ((3, 3), 1024, pol, None, "3/3, step 1024"),
                                       ((8, 8), 512, pol, None, "8/8, step 512 (the exact window shifts more)"),
                                       ((3, 3), 1024, dict(pol, prefill_window=1024, prefill_top_k=4,
                                                           prefill_rerank=2, prefill_remap=True), 2,
                                        "long mode: 3/3, YaRN x2, windowed prefill")):
    gm, bad = run(bits, step, policy, yarn, True)
    check(f"1-2 {name}: resumed at the generation prompt ({gm}) == fresh prefill, every store and state", not bad,
          f"{len(bad)} differing arrays {bad[:4]}")
gm, bad = run((8, 8), 1024, pol, None, False)
check(f"3 control: grid-only chunks, the same resume at {gm} differs from a fresh prefill", len(bad) > 0,
      f"{len(bad)} differing arrays")
print("LONGMARKS STATE TEST PASSED" if ok else "LONGMARKS STATE TEST FAILED", flush=True)
sys.exit(0 if ok else 1)

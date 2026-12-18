"""Long-path snapshots at the generation prompt (toy package), a coding agent's request shape (tools;
chat_template_kwargs enable_thinking + preserve_thinking; a user step thinks at T 0.6 / 0.95 / 20, a tool step does
not at 0.7 / 0.8 / 20; seeded). Forced small thresholds: NX2_LONG_TOKENS=3000, exact window 128, prefill step 1024.
  1 a tool step resumes at the previous turn's generation prompt (right after its "<|im_start|>assistant\\n"), not at
    the grid; it re-reads only that turn's re-rendered reply; its text equals the same request on a fresh prefill
    (sampled: speculative decode; and greedy: mlx-lm's decode, bit for bit)
  2 a second tool step resumes at the first one's generation prompt; == fresh
  3 the SSD copy resumes there too; == fresh
  4 a fresh prefill's chunks end at the grid and at every generation prompt of the chat; a session keeps two
    snapshots: the last grid one and this turn's generation prompt
  5 cancel mid-decode keeps the session at the generation prompt (the next tool step resumes there)
  6 NX2_LONG_MARKS=0 (the grid only, as before): the same tool step resumes at the grid and re-reads more
  7 a plan change after tool steps (every snapshot at a generation prompt) carries the session over from there
  python nibbler/serve/test_longmarks.py --toy-dir DIR
"""
import argparse, http.client, json, os, shutil, signal, socket, subprocess, sys, tempfile, time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
ap = argparse.ArgumentParser()
ap.add_argument("--toy-dir", required=True)
A = ap.parse_args()
tmp = tempfile.mkdtemp(prefix="nx2-longmarks-")
say = lambda *a: print(time.strftime("%H:%M:%S"), *a, flush=True)
ok = True
STEP = 1024


def check(name, cond, info=""):
    global ok
    ok &= bool(cond)
    say(("PASS " if cond else "FAIL ") + name + (f"  {info}" if info else ""))


def free_port():
    with socket.socket() as s_:
        s_.bind(("127.0.0.1", 0))
        return s_.getsockname()[1]


def start(extra=None):
    port = free_port()
    env = dict(os.environ, NX2_SESSION_DIR=f"{tmp}/sessions_{port}", NX2_WEIGHTS_GB="20.73", NX2_CACHE_GB="6",
               NX2_DISK_GB="8", NX2_MTP=os.path.join(A.toy_dir, "mtp.safetensors"), NX2_LONG_EXACT="128",
               NX2_LONG_TOKENS="3000", NX2_LONG_REPLY_ALLOC="64", NX2_LONG_GROW="256", NX2_LONG_BUDGET_GB="24.2",
               **(extra or {}))
    proc = subprocess.Popen([sys.executable, f"{HERE}/nx2_server.py", "--model",
                             A.toy_dir, "--trust-remote-code", "--port", str(port), "--max-tokens", "32",
                             "--prefill-step-size", str(STEP), "--log-level", "INFO"],
                            stdout=open(f"{tmp}/server_{port}.log", "w"), stderr=subprocess.STDOUT, env=env,
                            start_new_session=True)
    t0 = time.time()
    while True:
        try:
            if get(port, "/nx2/stats").get("pid") == proc.pid:
                return proc, port
        except Exception:
            if proc.poll() is not None or time.time() - t0 > 300:
                sys.exit(f"server did not start, see {tmp}/server_{port}.log")
            time.sleep(0.5)


def get(port, path):
    c = http.client.HTTPConnection("127.0.0.1", port, timeout=600)
    c.request("GET", path)
    r = json.loads(c.getresponse().read())
    c.close()
    return r


TOOLS = [{"type": "function", "function": {"name": "read_file", "description": "Read a file of the workspace.",
                                           "parameters": {"type": "object", "properties": {"path": {"type": "string"}},
                                                          "required": ["path"]}}}]
SYSTEM = {"role": "system", "content": "You are a coding agent working in the user's repository. Use the tools when "
                                      "they help."}


def body_of(msgs, think, max_tokens=48, seed=7, greedy=False, nx2=None, stream=False):
    smp = dict(temperature=0.6, top_p=0.95, top_k=20) if think else dict(temperature=0.7, top_p=0.8, top_k=20)
    if greedy:
        smp = dict(temperature=0.0)
    b = {"model": "default_model", "messages": [SYSTEM] + msgs, "max_tokens": max_tokens, "tools": TOOLS,
         "chat_template_kwargs": {"enable_thinking": think, "preserve_thinking": True}, "seed": seed, **smp,
         **({"nx2": nx2} if nx2 else {})}
    if stream:
        b["stream"] = True
    return b


def post(port, msgs, think=False, leave_after=None, **kw):
    b = body_of(msgs, think, stream=bool(leave_after), **kw)
    c = http.client.HTTPConnection("127.0.0.1", port, timeout=3600)
    c.request("POST", "/v1/chat/completions", json.dumps(b), {"Content-Type": "application/json"})
    r = c.getresponse()
    if leave_after:
        n = 0
        for line in r:
            if line.startswith(b"data:"):
                n += 1
                if n >= leave_after:
                    break
        r.close()
        c.close()
        time.sleep(1.5)
        return None
    out = json.loads(r.read())
    c.close()
    return out


def rec(port):
    return get(port, "/nx2/stats")["recent"][-1]


msg = lambda o: o["choices"][0]["message"]
from mlx_lm.tokenizer_utils import load as load_tok  # noqa: E402
from pathlib import Path  # noqa: E402
tok = load_tok(Path(A.toy_dir))
src = ""
for comp in ("mtp", "serve", "longctx"):
    d = f"{ROOT}/nibbler/{comp}"
    for f in sorted(os.listdir(d)):
        if f.endswith(".py") and not f.startswith("._"):
            src += open(os.path.join(d, f), errors="ignore").read()
ids = tok.encode(src)
IM = tok.encode("<|im_start|>assistant\n", add_special_tokens=False)


def render(msgs, think, gen=True):
    """the prompt tokens as the server renders them (tool-call arguments parsed, as mlx-lm's server does)"""
    import copy
    ms = copy.deepcopy([SYSTEM] + msgs)
    for mm in ms:
        for tc in mm.get("tool_calls") or []:
            f = tc.get("function") or {}
            if isinstance(f.get("arguments"), str):
                f["arguments"] = json.loads(f["arguments"])
    return tok.apply_chat_template(ms, tools=TOOLS, add_generation_prompt=gen, enable_thinking=think,
                                   preserve_thinking=True)


def marks(p):
    return [i + 3 for i in range(len(p) - 2) if p[i:i + 3] == IM]


def boundaries(end, gm, step):
    """chunk ends in (0, end): every generation prompt, and every step positions after the previous one (or 0)"""
    out, starts = [], [0] + [m for m in gm if 0 < m < end]
    for i, a in enumerate(starts):
        b = starts[i + 1] if i + 1 < len(starts) else end
        out.extend(range(a + step, b, step))
        if i + 1 < len(starts):
            out.append(b)
    return out


def assistant(o, n_call):
    """the assistant message as a coding agent sends it back: content, a tool call (the toy's text never parses as one)"""
    call = {"id": f"call_{n_call}", "type": "function",
            "function": {"name": "read_file", "arguments": json.dumps({"path": f"src/f{n_call}.py"})}}
    return {"role": "assistant", "content": (msg(o).get("content") or "")[:200], "tool_calls": [call]}


def tool(n_call, lo, hi):
    return {"role": "tool", "tool_call_id": f"call_{n_call}", "content": tok.decode(ids[lo:hi])}


def chat_steps(port, greedy=False):
    """turn 1 (user step, thinking) + two tool steps; per step: (record, reply, prompt tokens, fresh reply, fresh
    record)"""
    u = [{"role": "user", "content": "Read this:\n" + tok.decode(ids[:4200]) + "\nWhat does it do?"}]
    o1 = post(port, u, think=True, greedy=greedy)
    r1 = rec(port)
    out = [(r1, o1, render(u, True), None, None)]
    m = u
    for i, (lo, hi) in enumerate(((6000, 6400), (7000, 7300)), 1):
        m = m + [assistant(out[-1][1], i), tool(i, lo, hi)]
        o = post(port, m, greedy=greedy, seed=20 + i)
        r = rec(port)
        of = post(port, m, greedy=greedy, seed=20 + i, nx2={"reuse": False, "store": False})
        rf = rec(port)
        out.append((r, o, render(m, False), of, rf))
    return out, m


proc, PORT = start()
try:
    for greedy in (False, True):
        tag = "greedy" if greedy else "sampled"
        steps, m = chat_steps(PORT, greedy)
        r1, _, p1, _, _ = steps[0]
        for i in (1, 2):
            r, o, p, of, rf = steps[i]
            prev = steps[i - 1][2]
            gm_prev = marks(prev)[-1]
            check(f"{i} {tag}: tool step {i} resumes at the previous turn's generation prompt; == fresh prefill",
                  r.get("reused") == gm_prev and msg(o) == msg(of) and r.get("path", "").startswith("long")
                  and (r.get("path") == "long-spec") == (not greedy),
                  f"resumed at {r.get('reused')} (previous gen mark {gm_prev}, grid {gm_prev // r['step'] * r['step']}), "
                  f"prefilled {r.get('prefilled')} of {r.get('prompt')}, path {r.get('path')}, snapshots "
                  f"{r.get('snapshots')}")
        r, _, p, _, rf = steps[2]
        st = r["step"]                                   # the long plan's chunk (the grid), not the short path's
        gm = marks(p)
        bounds = set(boundaries(len(p) - 1, gm, st))
        sv = r["reused"]
        exp_snaps = sorted({x for x in steps[1][0]["snapshots"] if x <= sv}
                           | {g for g in bounds - set(gm) if g > sv} | {gm[-1]})[-2:]
        check(f"4 {tag}: a fresh prefill's chunks end at the grid and at every generation prompt; the session keeps "
              f"its two latest snapshots (this turn's generation prompt last)",
              rf.get("chunks") == len(bounds) + 1 and r.get("snapshots") == exp_snaps,
              f"fresh chunks {rf.get('chunks')} (expected {len(bounds) + 1}: grid {st}, {len(gm)} generation "
              f"prompts), snapshots {r.get('snapshots')} (expected {exp_snaps})")
    # 3 the SSD copy (the last sampled chat's session was stored by tool step 2; evict and repeat it)
    steps, m = chat_steps(PORT, False)
    r2, o2, p2, of2, _ = steps[2]
    o3 = post(PORT, m, seed=22, nx2={"evict": True})
    r3 = rec(PORT)
    check("3 the SSD copy resumes at the generation prompt; == fresh", r3.get("from") == "disk"
          and r3.get("reused") == marks(p2)[-1] and msg(o3) == msg(of2),
          f"from {r3.get('from')} at {r3.get('reused')} (gen mark {marks(p2)[-1]})")
    # 5 cancel mid-decode keeps the generation-prompt snapshot
    m5 = m + [assistant(o3, 9), tool(9, 8000, 8300)]
    post(PORT, m5, max_tokens=400, leave_after=4, seed=31)
    rc = rec(PORT)
    m6 = m5 + [assistant({"choices": [{"message": {"content": "Partial."}}]}, 10), tool(10, 8400, 8500)]
    post(PORT, m6, seed=32)
    rn = rec(PORT)
    check("5 cancel mid-decode keeps the session at the generation prompt", rn.get("reused") == marks(render(m5, False))[-1],
          f"cancelled after {rc.get('tokens')} tokens; next resumed at {rn.get('reused')} (gen mark "
          f"{marks(render(m5, False))[-1]})")
    # 7 a plan change after tool steps (every snapshot at a generation prompt): carried over, not re-prefilled
    m7 = m6 + [assistant({"choices": [{"message": {"content": "Done."}}]}, 11), tool(11, 8600, 8700)]
    post(PORT, m7, max_tokens=200000, leave_after=3, seed=33)
    r7 = rec(PORT)
    check("7 plan change after tool steps: carried from the generation-prompt snapshot (not re-prefilled)",
          r7.get("carried_from") == "long:8/8" and r7.get("kind") != "long:8/8"
          and r7.get("reused") == marks(render(m6, False))[-1],
          f"{r7.get('carried_from')} -> {r7.get('kind')}, resumed at {r7.get('reused')} (gen mark "
          f"{marks(render(m6, False))[-1]}), prefilled {r7.get('prefilled')}")
finally:
    os.killpg(proc.pid, signal.SIGTERM)
    proc.wait(timeout=120)

proc, PORT = start({"NX2_LONG_MARKS": "0"})
try:
    steps, m = chat_steps(PORT, False)
    r, o, p, of, rf = steps[1]
    gm_prev = marks(steps[0][2])[-1]
    check("6 NX2_LONG_MARKS=0 (as before): the tool step resumes at the grid, re-reads more; == fresh",
          r.get("reused", 0) % r["step"] == 0 and r.get("reused", 0) < gm_prev and msg(o) == msg(of),
          f"resumed at {r.get('reused')} (the gen mark would be {gm_prev}), prefilled {r.get('prefilled')}")
finally:
    os.killpg(proc.pid, signal.SIGTERM)
    proc.wait(timeout=120)
shutil.rmtree(tmp, ignore_errors=True)
print("LONGMARKS TEST PASSED" if ok else "LONGMARKS TEST FAILED")
sys.exit(0 if ok else 1)

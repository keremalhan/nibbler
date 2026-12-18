"""Long mode past the native positions (toy package), with a forced small threshold: NX2_NATIVE_MAX=4096
stands for 262,144, NX2_LONG_MODE_MAX=12288 for 524,288; prompts over NX2_LONG_TOKENS=1024 take the long path.
Requests have a coding agent's request shape: tools present; a user-message step thinks (T 0.6 / top-p 0.95 / top-k 20), a
tool step does not (T 0.7 / 0.8 / 20); seeded, so a fresh prefill and a reused session must give the same tokens.
  1 default: prompt + max_tokens past the threshold -> HTTP 400 (context_length_exceeded) that names long mode
  2 opt-in ("nx2": {"long_mode": true}): answered on the long path with the 3/3 store, YaRN x2 (session kind
    long:3/3:y2), "nx2" field {"long_mode", "yarn_factor", "note"} and the X-NX2-Long-Mode header
  3 the same chat again reuses its y2 session; == a fresh long-mode prefill
  4 the chat grows past 2x the threshold: YaRN x3, the y2 session is not reused (one re-prefill); == fresh
  5 below the threshold long mode changes nothing: same tokens with it on and off (a user step and a tool step), no
    metadata, kind without :y
  5b a prompt below the threshold whose max_tokens (2,048) carries it past: refused by default, YaRN x2 in long mode
  6 long mode past NX2_LONG_MODE_MAX -> 400; the window in /nx2/stats (long_mode.max_tokens)
  7 a 1-token warm-up with "nx2": {"store": false, "long_mode": true} answers one token, stores nothing
  8 NX2_LONG_MODE=1 (a second server): accepted without the opt-in; a request's "long_mode": false still refuses
  9 patch.needs_reprefill on caches made with and without YaRN (the check run before a long session is reused)
  python nibbler/serve/test_longmode.py --toy-dir DIR      (make_toy_package.py DIR first)
"""
import argparse, http.client, importlib.util, json, os, shutil, signal, socket, subprocess, sys, tempfile, time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
ap = argparse.ArgumentParser()
ap.add_argument("--toy-dir", required=True)
A = ap.parse_args()
T, TMAX = 4096, 12288
tmp = tempfile.mkdtemp(prefix="nx2-longmode-")
say = lambda *a: print(time.strftime("%H:%M:%S"), *a, flush=True)
ok = True


def check(name, cond, info=""):
    global ok
    ok &= bool(cond)
    say(("PASS " if cond else "FAIL ") + name + (f"  {info}" if info else ""))


def free_port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def start(port, extra_env, name):
    env = dict(os.environ, NX2_SESSION_DIR=f"{tmp}/sessions-{name}", NX2_WEIGHTS_GB="20.73", NX2_CACHE_GB="6",
               NX2_DISK_GB="8", NX2_MTP=os.path.join(A.toy_dir, "mtp.safetensors"), NX2_LONG_EXACT="128",
               NX2_NATIVE_MAX=str(T), NX2_LONG_MODE_MAX=str(TMAX), NX2_LONG_TOKENS="1024", **extra_env)
    cmd = [sys.executable, f"{HERE}/nx2_server.py", "--model", A.toy_dir,
           "--trust-remote-code", "--port", str(port), "--max-tokens", "32", "--prefill-step-size", "64",
           "--log-level", "INFO"]
    p = subprocess.Popen(cmd, stdout=open(f"{tmp}/{name}.log", "w"), stderr=subprocess.STDOUT, env=env,
                         start_new_session=True)
    t0 = time.time()
    while time.time() - t0 < 300:
        try:
            if get(port, "/nx2/stats").get("pid") == p.pid:
                return p
        except Exception:
            if p.poll() is not None:
                sys.exit(f"server died, see {tmp}/{name}.log")
            time.sleep(0.5)
    sys.exit("server did not start")


def get(port, path):
    c = http.client.HTTPConnection("127.0.0.1", port, timeout=600)
    c.request("GET", path)
    r = json.loads(c.getresponse().read())
    c.close()
    return r


TOOLS = [{"type": "function", "function": {"name": n, "description": d, "parameters": {
    "type": "object", "properties": {q: {"type": "string"} for q in ps}, "required": list(ps)}}}
    for n, d, ps in (("read_file", "Read a file of the workspace.", ("path",)),
                     ("write_file", "Write a file of the workspace.", ("path", "content")),
                     ("run", "Run a shell command in the workspace.", ("command",)))]
SYSTEM = {"role": "system", "content": "You are a coding agent working in the user's repository. Use the tools when "
                                      "they help."}


def post(port, msgs, nx2=None, max_tokens=32, stream=False, think=True, seed=7):
    """a coding agent's request shape: tools always; thinking on (user step, T 0.6 / 0.95 / 20) or off (tool step, 0.7 / 0.8 / 20)"""
    smp = dict(temperature=0.6, top_p=0.95, top_k=20) if think else dict(temperature=0.7, top_p=0.8, top_k=20)
    body = {"model": "default_model", "messages": [SYSTEM] + msgs, "max_tokens": max_tokens, "tools": TOOLS,
            "chat_template_kwargs": {"enable_thinking": think}, "seed": seed, **smp}
    if nx2 is not None:
        body["nx2"] = nx2
    if stream:
        body.update(stream=True, stream_options={"include_usage": True})
    c = http.client.HTTPConnection("127.0.0.1", port, timeout=3600)
    c.request("POST", "/v1/chat/completions", json.dumps(body), {"Content-Type": "application/json"})
    r = c.getresponse()
    hdr = r.getheader("X-NX2-Long-Mode")
    if not stream:
        out = json.loads(r.read())
        c.close()
        return r.status, out, hdr
    content, last = "", []
    for line in r:
        line = line.decode().strip()
        if not line.startswith("data:") or line == "data: [DONE]":
            continue
        ev = json.loads(line[5:])
        last.append(ev)
        for ch in ev.get("choices", []):
            content += (ch.get("delta") or {}).get("content") or ""
    c.close()
    return r.status, {"content": content, "events": last}, hdr


# prompts of a known size: the toy package uses the real tokenizer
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


def msgs(n_tokens):
    return [{"role": "user", "content": "Read this:\n" + tok.decode(ids[:n_tokens]) + "\nSummarise it."}]


def tool_step(n_tokens):
    """a tool step: the agent read a file, the tool returned it, the model continues without thinking"""
    call = {"id": "call_1", "type": "function", "function": {"name": "read_file", "arguments": '{"path": "src/a.py"}'}}
    return [{"role": "user", "content": "What does src/a.py do?"},
            {"role": "assistant", "content": "", "tool_calls": [call]},
            {"role": "tool", "tool_call_id": "call_1", "content": tok.decode(ids[:n_tokens])}]


def overflow(msg):
    """the wording OpenAI-compatible clients (pi, for example) recognise, N > M"""
    import re
    m = re.match(r"Input length \((\d+)\) exceeds model's maximum context length \((\d+)\)\.", msg or "")
    return bool(m) and int(m.group(1)) > int(m.group(2))


def recent(port):
    return get(port, "/nx2/stats")["recent"][-1]


P1, P2, P3, P4 = msgs(3000), msgs(4500), msgs(8300), msgs(12400)
port = free_port()
proc = start(port, {}, "optin")
try:
    # 1 default refusal
    st, out, _ = post(port, P2)
    err = (out.get("error") or {}) if isinstance(out, dict) else {}
    check("1 default: past the threshold -> 400 context_length_exceeded, overflow wording clients know, names long mode",
          st == 400 and err.get("code") == "context_length_exceeded" and "long_mode" in err.get("message", "")
          and overflow(err.get("message")), err.get("message", "")[:220])
    # 2 opt-in
    st, a2, hdr = post(port, P2, {"long_mode": True})
    r2 = recent(port)
    n2 = a2.get("nx2") or {}
    check("2 opt-in: long path, 3/3 store, YaRN x2 (kind long:3/3:y2), nx2 field and header",
          st == 200 and r2.get("path", "").startswith("long") and r2.get("kind") == "long:3/3:y2" and r2.get("yarn_factor") == 2
          and n2.get("long_mode") is True and n2.get("yarn_factor") == 2 and "distinct facts" in n2.get("note", "")
          and hdr and "yarn_factor=2" in hdr, f"kind {r2.get('kind')}, prompt {r2.get('prompt')}, header {hdr!r}")
    c2 = a2["choices"][0]["message"]
    # 3 reuse with the same factor, identity
    st, b2, _ = post(port, P2, {"long_mode": True})
    rb = recent(port)
    st, f2, _ = post(port, P2, {"long_mode": True, "reuse": False, "store": False})
    check("3 same chat: reuses its y2 session; == fresh long-mode prefill",
          rb.get("reused", 0) > 0 and rb.get("kind") == "long:3/3:y2"
          and b2["choices"][0]["message"] == c2 == f2["choices"][0]["message"],
          f"reused {rb.get('reused')} from {rb.get('from')}")
    # streamed: the last packet carries the metadata
    st, s2, hdr_s = post(port, P2, {"long_mode": True, "store": False}, stream=True)
    tail = [e.get("nx2") for e in s2["events"] if e.get("nx2")]
    check("2b streamed: header and the last packets carry the long-mode metadata, same text",
          st == 200 and hdr_s and tail and tail[-1].get("yarn_factor") == 2 and s2["content"] == (c2.get("content") or ""),
          f"{len(tail)} packets with nx2")
    # 4 growth past 2T: factor 3, no reuse of the y2 session
    st, a3, _ = post(port, P3, {"long_mode": True})
    r3 = recent(port)
    st, f3, _ = post(port, P3, {"long_mode": True, "reuse": False, "store": False})
    check("4 chat past 2x the threshold: YaRN x3, the y2 session not reused (re-prefill); == fresh",
          r3.get("kind") == "long:3/3:y3" and r3.get("reused", 0) == 0 and (a3.get("nx2") or {}).get("yarn_factor") == 3
          and a3["choices"][0]["message"] == f3["choices"][0]["message"],
          f"kind {r3.get('kind')}, reused {r3.get('reused')}, from {r3.get('from')}")
    # 5 below the threshold: long mode changes nothing (a user step with thinking, a tool step without)
    same, kinds = True, []
    for m, think in ((P1, True), (tool_step(3000), False)):
        st, x_on, h_on = post(port, m, {"long_mode": True, "reuse": False, "store": False}, think=think)
        k_on = recent(port).get("kind")
        st, x_off, h_off = post(port, m, {"reuse": False, "store": False}, think=think)
        k_off = recent(port).get("kind")
        same &= (x_on["choices"][0]["message"] == x_off["choices"][0]["message"] and "nx2" not in x_on
                 and h_on is None and k_on == k_off and ":y" not in (k_on or ""))
        kinds.append((k_on, k_off))
    check("5 below the threshold: same message with long mode on and off (user step + tool step), no metadata, "
          "kind without :y", same, f"kinds {kinds}")
    # 5b max_tokens carries a short prompt past the threshold: clamped by default (the prompt fits), YaRN in long mode
    P0 = msgs(2400)                                  # room for >= NX2_CLAMP_MIN (1,024) reply tokens below T
    st0, o0, h0 = post(port, P0, {"store": False}, max_tokens=2048)
    r0 = recent(port)
    st1, o1, _ = post(port, P0, {"long_mode": True, "store": False}, max_tokens=2048)
    check("5b prompt ~2,600 + max_tokens 2,048 past the threshold: max_tokens lowered by default, YaRN x2 in "
          "long mode", st0 == 200 and o0["usage"]["completion_tokens"] <= T - r0.get("prompt", T) and h0 is None
          and st1 == 200 and (o1.get("nx2") or {}).get("yarn_factor") == 2,
          f"statuses {st0} / {st1}, replies {o0.get('usage', {}).get('completion_tokens')} / "
          f"{o1.get('usage', {}).get('completion_tokens')} tokens")
    # 6 long-mode maximum, window
    st, out, _ = post(port, P4, {"long_mode": True})
    err = (out.get("error") or {}) if isinstance(out, dict) else {}
    win = (get(port, "/nx2/stats").get("long_mode") or {})
    check("6 long mode past NX2_LONG_MODE_MAX -> 400 (overflow wording); /nx2/stats long_mode.max_tokens = the window",
          st == 400 and "Long mode is measured" in err.get("message", "") and overflow(err.get("message"))
          and win.get("max_tokens") == TMAX,
          f"{err.get('message', '')[:120]}; window {win.get('max_tokens')}")
    # 7 warm-up with long mode
    s_before = get(port, "/nx2/stats")["sessions"]
    st, w, _ = post(port, [{"role": "user", "content": "hi"}], {"store": False, "long_mode": True}, max_tokens=1)
    s_after = get(port, "/nx2/stats")["sessions"]
    check("7 warm-up (max_tokens 1, store false, long_mode true): one token, store unchanged",
          st == 200 and w["usage"]["completion_tokens"] == 1 and w["choices"][0]["finish_reason"] == "length"
          and (s_before["ram_sessions"], s_before["disk_sessions"]) == (s_after["ram_sessions"], s_after["disk_sessions"]),
          f"path {recent(port).get('path')}")
finally:
    os.killpg(proc.pid, signal.SIGTERM)
    proc.wait(timeout=60)
# 8 NX2_LONG_MODE=1
port2 = free_port()
proc2 = start(port2, {"NX2_LONG_MODE": "1"}, "env")
try:
    st, a, _ = post(port2, P2)
    st_off, out_off, _ = post(port2, P2, {"long_mode": False})
    check("8 NX2_LONG_MODE=1: accepted without the opt-in (y2); \"long_mode\": false on a request still refuses",
          st == 200 and (a.get("nx2") or {}).get("yarn_factor") == 2 and st_off == 400,
          f"statuses {st} / {st_off}")
finally:
    os.killpg(proc2.pid, signal.SIGTERM)
    proc2.wait(timeout=60)
# 9 needs_reprefill
from mlx_lm import load  # noqa: E402
model, _ = load(A.toy_dir, trust_remote_code=True)
spec = importlib.util.spec_from_file_location("longctx_patch", f"{ROOT}/nibbler/longctx/patch.py")
lp = importlib.util.module_from_spec(spec)
sys.path.append(f"{ROOT}/nibbler/longctx")
spec.loader.exec_module(lp)
lp.enable(model)
y2 = lp.make_cache(model, bits=3, capacity=9000, yarn_factor=2, original_max=T)
plain = lp.make_cache(model, bits=3, capacity=9000)
cases = {"y2 cache, chat to 2T-1": (y2, 2 * T - 1, False), "y2 cache, chat past 2T": (y2, 2 * T + 1, True),
         "plain cache, chat within T": (plain, T, False), "plain cache, chat past T": (plain, T + 1, True)}
res = {k: lp.needs_reprefill(c, n, original_max=T) for k, (c, n, _) in cases.items()}
check("9 needs_reprefill: True exactly when the chat outgrows the session's rotary embedding",
      all(res[k] == want for k, (_, _, want) in cases.items()), json.dumps(res))
shutil.rmtree(tmp, ignore_errors=True)
print("LONG MODE TEST PASSED" if ok else "LONG MODE TEST FAILED")

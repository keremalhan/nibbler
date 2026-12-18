"""Speculative decoding on the long path (toy package), a coding agent's request shape (tools present;
user steps think at T 0.6 / 0.95 / 20, tool steps do not at 0.7 / 0.8 / 20; seeded). Forced small thresholds:
NX2_LONG_TOKENS=3000, exact window 128, prefill step 1024, reply store 64 then growth by 256.
  1 a sampled long request decodes speculatively on the paged stores (path long-spec, k, window, tokens per step);
    a greedy one keeps mlx-lm's decode (path long)
  2 seeded: the same request twice on fresh prefills -> the same text and the same MTP-head window
  3 2-turn reuse: a tool step resumed from turn 1's long session (RAM) == the same step on a fresh prefill, text and
    head window (the snapshots carry the head's window input, so the drafts do not depend on where the turn resumed);
    again from the SSD copy
  4 the head: a short sampled request after the long ones runs speculatively again (head back from its SSD copy) and
    gives the same text as before any long request
  5 cancel mid-decode keeps the session (the next request resumes); max_tokens ends with "length"; the clamp lowers
    a too-large max_tokens and the reply still decodes speculatively
  6 no room for the head after the prefill (NX2_LONG_SPEC_MARGIN_GB forced huge): mlx-lm's decode on the same stores,
    the request answers (path long, decode "plain (no room for the head)")
  python nibbler/serve/test_longspec.py --toy-dir DIR
"""
import argparse, http.client, json, os, shutil, signal, socket, subprocess, sys, tempfile, time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
ap = argparse.ArgumentParser()
ap.add_argument("--toy-dir", required=True)
A = ap.parse_args()
tmp = tempfile.mkdtemp(prefix="nx2-longspec-")
say = lambda *a: print(time.strftime("%H:%M:%S"), *a, flush=True)
ok = True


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
    env = dict(os.environ, NX2_SESSION_DIR=f"{tmp}/sessions", NX2_WEIGHTS_GB="20.73", NX2_CACHE_GB="6", NX2_DISK_GB="8",
               NX2_MTP=os.path.join(A.toy_dir, "mtp.safetensors"), NX2_LONG_EXACT="128", NX2_LONG_TOKENS="3000",
               NX2_LONG_REPLY_ALLOC="64", NX2_LONG_GROW="256", NX2_HEAD_CACHE=f"{tmp}/head", **(extra or {}))
    proc = subprocess.Popen([sys.executable, f"{HERE}/nx2_server.py", "--model",
                             A.toy_dir, "--trust-remote-code", "--port", str(port), "--max-tokens", "32",
                             "--prefill-step-size", "1024", "--log-level", "INFO"],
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


def post(port, msgs, nx2=None, max_tokens=48, think=True, seed=7, leave_after=None, greedy=False):
    smp = dict(temperature=0.6, top_p=0.95, top_k=20) if think else dict(temperature=0.7, top_p=0.8, top_k=20)
    if greedy:
        smp = dict(temperature=0.0)
    body = {"model": "default_model", "messages": [SYSTEM] + msgs, "max_tokens": max_tokens, "tools": TOOLS,
            "chat_template_kwargs": {"enable_thinking": think}, "seed": seed, **smp, **({"nx2": nx2} if nx2 else {})}
    if leave_after:
        body["stream"] = True
    c = http.client.HTTPConnection("127.0.0.1", port, timeout=3600)
    c.request("POST", "/v1/chat/completions", json.dumps(body), {"Content-Type": "application/json"})
    r = c.getresponse()
    if leave_after:                                  # read a few packets, then leave (the server cancels)
        hdr, n = dict(r.getheaders()), 0
        for line in r:
            if line.startswith(b"data:"):
                n += 1
                if n >= leave_after:
                    break
        r.close()
        c.close()
        time.sleep(1.5)
        return {"_headers": hdr, "_packets": n}
    out = json.loads(r.read())
    out["_headers"] = dict(r.getheaders())
    c.close()
    return out


def rec(port):
    return get(port, "/nx2/stats")["recent"][-1]


def msg(o):
    return o["choices"][0]["message"]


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
user = lambda n: [{"role": "user", "content": "Read this:\n" + tok.decode(ids[:n]) + "\nSummarise it."}]


def turn2(n1, n2, reply=""):
    call = {"id": "call_1", "type": "function", "function": {"name": "read_file", "arguments": '{"path": "b.py"}'}}
    return user(n1) + [{"role": "assistant", "content": reply, "tool_calls": [call]},
                       {"role": "tool", "tool_call_id": "call_1", "content": tok.decode(ids[n1:n1 + n2])}]


proc, PORT = start()
try:
    short = [{"role": "user", "content": "Name three sorting algorithms."}]
    s0 = post(PORT, short, {"reuse": False, "store": False}, seed=3)
    r_s0 = rec(PORT)
    # 1 sampled long request -> long-spec; greedy -> plain decode
    a = post(PORT, user(4200))
    r1 = rec(PORT)
    sp = r1.get("spec") or {}
    check("1 sampled long request: speculative decode on the paged stores",
          r1.get("path") == "long-spec" and r1.get("decode") == "spec" and sp.get("k", 0) >= 2
          and a["usage"]["completion_tokens"] > 0,
          f"path {r1.get('path')}, decode {r1.get('decode')}, head {r1.get('head')}, spec {sp}, "
          f"{a['usage']['completion_tokens']} tokens, {r1.get('decode_tps')} tok/s")
    t2 = turn2(4200, 1300, reply=msg(a).get("content") or "")
    b_ram = post(PORT, t2, think=False, seed=21)      # before any other long request (they move RAM sessions out)
    r_ram = rec(PORT)
    g = post(PORT, user(4200), {"reuse": False, "store": False}, greedy=True)
    rg = rec(PORT)
    check("1 greedy long request: mlx-lm's decode (path long)", rg.get("path") == "long" and rg.get("decode") == "plain",
          f"path {rg.get('path')}, decode {rg.get('decode')}, head {rg.get('head')}")
    # 2 seeded, fresh twice
    f1 = post(PORT, user(4200), {"reuse": False, "store": False}, seed=11)
    rf1 = rec(PORT)
    f2 = post(PORT, user(4200), {"reuse": False, "store": False}, seed=11)
    rf2 = rec(PORT)
    check("2 seeded: the same request twice on fresh prefills -> same text, same head window",
          msg(f1) == msg(f2) and (rf1.get("spec") or {}).get("window_sum") == (rf2.get("spec") or {}).get("window_sum")
          and rf1.get("path") == "long-spec",
          f"window {(rf1.get('spec') or {}).get('window')} sum {(rf1.get('spec') or {}).get('window_sum')}")
    # 3 2-turn reuse (turn 1 = the session of request 1), RAM and SSD
    b_fresh = post(PORT, t2, {"reuse": False, "store": False}, think=False, seed=21)
    r_fresh = rec(PORT)
    b_disk = post(PORT, t2, {"evict": True}, think=False, seed=21)
    r_disk = rec(PORT)
    w = lambda r: (r.get("spec") or {}).get("window_sum")
    check("3 tool step resumed from turn 1's session (RAM) == fresh prefill (text, head window)",
          r_ram.get("reused", 0) > 0 and r_ram.get("from") == "ram" and msg(b_ram) == msg(b_fresh)
          and w(r_ram) == w(r_fresh) and r_ram.get("path") == "long-spec",
          f"resumed at {r_ram.get('reused')} of {r_ram.get('prompt')}; window {(r_ram.get('spec') or {}).get('window')} "
          f"sums {w(r_ram)} / {w(r_fresh)}")
    check("3 the same from the SSD copy", r_disk.get("from") == "disk" and r_disk.get("reused", 0) > 0
          and msg(b_disk) == msg(b_fresh) and w(r_disk) == w(r_fresh),
          f"from {r_disk.get('from')} at {r_disk.get('reused')}, window sum {w(r_disk)}")
    # 4 the head after long requests
    s1 = post(PORT, short, {"reuse": False, "store": False}, seed=3)
    r_s1 = rec(PORT)
    check("4 short sampled request after the long ones: speculative again, same text as before them",
          r_s1.get("path") == "spec-sampling" and msg(s1) == msg(s0),
          f"path {r_s1.get('path')} (before: {r_s0.get('path')})")
    # 5 cancel keeps the session; length; clamp
    post(PORT, user(5200), max_tokens=400, leave_after=4)
    r_c = rec(PORT)
    c2 = post(PORT, user(5200) + [{"role": "assistant", "content": "Partial."}, {"role": "user", "content": "Go on."}],
              think=False)
    r_c2 = rec(PORT)
    check("5 cancel mid-decode keeps the session: the next request resumes from it",
          r_c.get("path") == "long-spec" and r_c2.get("reused", 0) > 0 and c2["usage"]["completion_tokens"] > 0,
          f"cancelled after {r_c.get('tokens')} tokens; next resumed at {r_c2.get('reused')}")
    L1 = post(PORT, user(4300), {"reuse": False, "store": False}, max_tokens=9)
    check("5 max_tokens ends with length", L1["choices"][0]["finish_reason"] == "length"
          and L1["usage"]["completion_tokens"] == 9, f"{L1['choices'][0]['finish_reason']}, "
                                                       f"{L1['usage']['completion_tokens']} tokens")
    big = post(PORT, user(4300), {"reuse": False, "store": False}, max_tokens=10 ** 7, leave_after=6)
    r_big = rec(PORT)
    check("5 clamp: max_tokens lowered to what fits, decoded speculatively",
          big["_headers"].get("X-NX2-Max-Tokens") is not None and r_big.get("path") == "long-spec"
          and r_big.get("tokens", 0) > 0,
          f"X-NX2-Max-Tokens {big['_headers'].get('X-NX2-Max-Tokens')}, path {r_big.get('path')}, "
          f"{r_big.get('tokens')} tokens before the client left")
finally:
    os.killpg(proc.pid, signal.SIGTERM)
    proc.wait(timeout=120)

proc, PORT = start({"NX2_LONG_SPEC_MARGIN_GB": "1000"})
try:
    a = post(PORT, user(4200))
    r = rec(PORT)
    check("6 no room for the head after the prefill: mlx-lm's decode on the same stores",
          r.get("path") == "long" and r.get("decode") == "plain (no room for the head)"
          and a["usage"]["completion_tokens"] > 0, f"path {r.get('path')}, decode {r.get('decode')}")
finally:
    os.killpg(proc.pid, signal.SIGTERM)
    proc.wait(timeout=120)
shutil.rmtree(tmp, ignore_errors=True)
print("LONGSPEC TEST PASSED" if ok else "LONGSPEC TEST FAILED")
sys.exit(0 if ok else 1)

"""Server checks for the shutdown session save and quiet disconnects (toy package):

  python nibbler/serve/test_extras.py --toy-dir DIR          (make_toy_package.py DIR first)

  quiet       a client that leaves mid-stream leaves no traceback in the server log
  shutdown    SIGTERM writes the RAM sessions to the SSD (owner-only files); a new server continues the chat from
              them, with the same tokens as a fresh prefill
"""
import argparse, http.client, json, os, shutil, signal, subprocess, sys, tempfile, time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
ap = argparse.ArgumentParser()
ap.add_argument("--toy-dir", required=True)
ap.add_argument("--port", type=int, default=0, help="0: a free port")
A = ap.parse_args()
if not A.port:
    import socket
    with socket.socket() as _s:
        _s.bind(("127.0.0.1", 0))
        A.port = _s.getsockname()[1]
tmp = tempfile.mkdtemp(prefix="nx2-extras-")
SDIR = os.path.join(tmp, "sessions")
say = lambda *a: print(time.strftime("%H:%M:%S"), *a, flush=True)
results = {}
STEP = 64


def start(log_name="server.log"):
    env = dict(os.environ, NX2_SESSION_DIR=SDIR, NX2_DISK_GB="1", NX2_CACHE_GB="1",
               NX2_MTP=os.path.join(A.toy_dir, "mtp.safetensors"))
    cmd = [sys.executable, f"{HERE}/nx2_server.py", "--model", A.toy_dir,
           "--trust-remote-code", "--port", str(A.port), "--prefill-step-size", str(STEP), "--max-tokens", "24",
           "--temp", "0.7", "--top-p", "0.8", "--top-k", "20", "--log-level", "INFO"]
    log = open(os.path.join(tmp, log_name), "w")
    p = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT, env=env, start_new_session=True)
    t0 = time.time()
    while time.time() - t0 < 300:
        try:
            if get("/nx2/stats").get("pid") != p.pid:          # another server on this port
                sys.exit(f"port {A.port} is served by another process")
            chat([{"role": "user", "content": "hi"}], max_tokens=2)
            return p
        except Exception:
            if p.poll() is not None:
                sys.exit(f"server died, see {tmp}/{log_name}")
            time.sleep(0.5)
    sys.exit("server did not start")


def get(path):
    c = http.client.HTTPConnection("127.0.0.1", A.port, timeout=600)
    c.request("GET", path)
    r = c.getresponse()
    body = r.read()
    c.close()
    if r.status != 200:
        raise RuntimeError(f"GET {path}: {r.status}")
    return json.loads(body)


def chat(messages, max_tokens=24, tools=None, nx2=None, stream=False, leave_after=None):
    body = {"model": "default_model", "messages": messages, "max_tokens": max_tokens, "temperature": 0,
            "chat_template_kwargs": {"enable_thinking": False}}
    if tools:
        body["tools"] = tools
    if nx2 is not None:
        body["nx2"] = nx2
    if stream:
        body["stream"] = True
        body["stream_options"] = {"include_usage": True}
    c = http.client.HTTPConnection("127.0.0.1", A.port, timeout=600)
    c.request("POST", "/v1/chat/completions", json.dumps(body), {"Content-Type": "application/json"})
    r = c.getresponse()
    if not stream:
        out = json.loads(r.read())
        c.close()
        ch = out["choices"][0]
        return {"content": ch["message"].get("content"), "finish": ch["finish_reason"], "usage": out.get("usage"),
                "tool_calls": ch["message"].get("tool_calls")}
    content, finish, usage, n, calls = "", None, None, 0, []
    for line in r:
        line = line.decode().strip()
        if not line.startswith("data:"):
            continue
        if line == "data: [DONE]":
            break
        ev = json.loads(line[5:])
        if ev.get("usage") and not ev.get("choices"):
            usage = ev["usage"]
            continue
        ch = ev["choices"][0]
        content += (ch.get("delta") or {}).get("content") or ""
        calls += (ch.get("delta") or {}).get("tool_calls") or []
        finish = ch.get("finish_reason") or finish
        n += 1
        if leave_after is not None and n >= leave_after:
            r.close()
            c.close()
            return {"content": content, "left": True}
    c.close()
    return {"content": content, "finish": finish, "usage": usage, "tool_calls": calls}


def check(name, ok, info=""):
    results[name] = {"ok": bool(ok), "info": info}
    say(("PASS " if ok else "FAIL ") + name + (f"  {info}" if info else ""))


U = lambda text: [{"role": "user", "content": text}]

proc = start()
try:
    # ------------------------------------------------------------------ quiet disconnects
    left = chat(U("count to one hundred"), max_tokens=200, stream=True, leave_after=3)
    time.sleep(0.5)
    log = open(os.path.join(tmp, "server.log")).read()
    bad_tb = [m for m in ("BrokenPipe", "ConnectionReset", "Exception occurred during processing") if m in log]
    check("no traceback for a client that left", not bad_tb, str(bad_tb))
    # ------------------------------------------------------------------ shutdown save
    text = open(f"{ROOT}/nibbler/mtp/spec_engine.py").read()[:1500]
    cm = [{"role": "user", "content": "Code:\n" + text + "\nSummarise."}]
    a1 = chat(cm)
    st = get("/nx2/stats")["sessions"]
    os.killpg(proc.pid, signal.SIGTERM)
    proc.wait(timeout=60)
    files = [x for x in os.listdir(SDIR) if x.endswith(".json")]
    modes = {oct(os.stat(os.path.join(SDIR, x)).st_mode & 0o777) for x in os.listdir(SDIR)}
    dmode = oct(os.stat(SDIR).st_mode & 0o777)
    say(f"before SIGTERM: {st['ram_sessions']} RAM sessions; after: {len(files)} session files, exit {proc.returncode}; "
        f"file modes {sorted(modes)}, dir {dmode}")
    check("files written at SIGTERM are owner-only (0600, dir 0700)", modes == {"0o600"} and dmode == "0o700",
          f"{sorted(modes)}, dir {dmode}")
    proc = start(log_name="server2.log")
    cm2 = cm + [{"role": "assistant", "content": a1["content"]}, {"role": "user", "content": "And then?"}]
    g = chat(cm2)
    rec = get("/nx2/stats")["recent"][-1]
    g0 = chat(cm2, nx2={"reuse": False, "store": False})
    check("SIGTERM saves the RAM sessions; a new server continues from them (== fresh)",
          st["ram_sessions"] >= 1 and len(files) >= 1 and proc is not None and rec.get("from") == "disk"
          and rec.get("reused", 0) > 0 and g["content"] == g0["content"],
          f"resumed from {rec.get('from')} at token {rec.get('reused')}")
    os.killpg(proc.pid, signal.SIGTERM)
    proc.wait(timeout=60)
finally:
    try:
        os.killpg(proc.pid, signal.SIGTERM)
        proc.wait(timeout=60)
    except Exception:
        pass
bad = [k for k, v in results.items() if not v["ok"]]
say("ALL PASSED" if not bad else f"FAILED: {bad} (logs in {tmp})")
if not bad:
    shutil.rmtree(tmp)

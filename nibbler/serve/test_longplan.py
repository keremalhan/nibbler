"""The planner of the long path (toy scale):
 1. the plan table on the release weights' shapes (pure arithmetic): store width by prompt length for a 64- and a
    16,384-token reply, with the server's reserve;
 2. plan None -> HTTP 400 (OpenAI-style error): past 262,144 positions with the reply; past the memory budget (with
    the largest prompt that fits);
 3. plan boundary: a chat whose first turn plans 8/8-bit at 2,048-token chunks and whose second (longer) turn gets the
    next plan (the planner's ladder: another chunk size or narrower values) does not reuse the first store; that turn equals a
    fresh prefill with its plan, and the third turn reuses its store (== fresh);
 4. the MTP head's weights leave memory for long prompts and come back (from their SSD copy) for the next short
    request (identical to mlx-lm).
  python nibbler/serve/test_longplan.py --toy-dir DIR
"""
import re, argparse, http.client, importlib.util, json, os, shutil, signal, socket, subprocess, sys, tempfile, time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
ap = argparse.ArgumentParser()
ap.add_argument("--toy-dir", required=True)
A = ap.parse_args()
tmp = tempfile.mkdtemp(prefix="nx2-longplan-")
say = lambda *a: print(time.strftime("%H:%M:%S"), *a, flush=True)
results = {}
sys.path.append(f"{ROOT}/nibbler/longctx")
_s = importlib.util.spec_from_file_location("longctx_patch", f"{ROOT}/nibbler/longctx/patch.py")
lp = importlib.util.module_from_spec(_s)
_s.loader.exec_module(lp)
M = 32                                                   # reply tokens (max_tokens) in the server tests


def check(name, ok, info=""):
    results[name] = {"ok": bool(ok), "info": info}
    say(("PASS " if ok else "FAIL ") + name + (f"  {info}" if info else ""))


# ------------------------------------------------------------------ 1. plan table (release weights' shapes)
sys.path.insert(0, HERE)
reserve = 2 * (10 * 2 * (4096 + 2048) * 2 * 256 * 2 + 30 * (32 * 128 * 128 * 4 + 3 * 8192 * 2)) / 1e9
extra = max(0.40, reserve)                                 # the server's NX2_LONG_EXTRA_GB (fresh prefills)
say(f"1. reserve on v1 shapes (head freed, 2 snapshots): {reserve:.3f} GB; planned peak + {extra:.2f} GB <= 24.92 GB")
for mn in (64, 16384):
    spans, last, start = [], None, 0
    for n in range(0, 262145, 1024):
        pl = lp.plan_for_length(n, max_new=mn, budget_gb=24.92 - 0.006, extra_gb=extra)
        cur = None if pl is None else (f"{pl['k_bits']}/{pl['v_bits']}", pl["prefill_step"])
        if cur != last:
            if last is not None:
                spans.append(f"{last[0]} (chunk {last[1]}) up to {n - 1024:,}")
            last = cur
    if last is not None:
        spans.append(f"{last[0]} (chunk {last[1]}) up to 262,144")
    say(f"  reply {mn:5d}: " + "; ".join(spans) + ("; refused beyond" if last is None else ""))


# ------------------------------------------------------------------ server helpers
def start(env_extra, log):
    with socket.socket() as so:
        so.bind(("127.0.0.1", 0))
        port = so.getsockname()[1]
    env = dict(os.environ, NX2_SESSION_DIR=f"{tmp}/sessions", NX2_WEIGHTS_GB="20.73", NX2_CACHE_GB="2",
               NX2_DISK_GB="2", NX2_MTP=os.path.join(A.toy_dir, "mtp.safetensors"), NX2_LONG_EXACT="128",
               NX2_LONG_RESERVE_GB="0", NX2_LONG_HEADROOM="0", NX2_LONG_EXTRA_GB="0", NX2_LONG_EXTRA_CARRIED_GB="0",
               **env_extra)
    p = subprocess.Popen([sys.executable, f"{HERE}/nx2_server.py", "--model", A.toy_dir,
                          "--trust-remote-code", "--port", str(port), "--max-tokens", str(M), "--log-level", "INFO"],
                         stdout=open(f"{tmp}/{log}", "w"), stderr=subprocess.STDOUT, env=env, start_new_session=True)
    for _ in range(600):
        try:
            if get(port, "/nx2/stats").get("pid") == p.pid:
                return p, port
        except Exception:
            if p.poll() is not None:
                sys.exit(f"server died: {tmp}/{log}")
            time.sleep(0.5)
    sys.exit("server did not start")


def get(port, path):
    c = http.client.HTTPConnection("127.0.0.1", port, timeout=600)
    c.request("GET", path)
    r = json.loads(c.getresponse().read())
    c.close()
    return r


def chat(port, msgs, nx2=None, max_tokens=M):
    body = {"model": "default_model", "messages": msgs, "max_tokens": max_tokens, "temperature": 0,
            "chat_template_kwargs": {"enable_thinking": False}, "nx2": {"long": "force", **(nx2 or {})}}
    c = http.client.HTTPConnection("127.0.0.1", port, timeout=600)
    c.request("POST", "/v1/chat/completions", json.dumps(body), {"Content-Type": "application/json"})
    r = c.getresponse()
    out = json.loads(r.read())
    c.close()
    if r.status != 200:
        return {"status": r.status, "error": out.get("error")}
    return {"status": 200, "content": out["choices"][0]["message"]["content"]}


def stop(p):
    os.killpg(p.pid, signal.SIGTERM)
    p.wait(timeout=60)


src = ""
for comp in ("mtp", "serve"):
    d = f"{ROOT}/nibbler/{comp}"
    for f in sorted(os.listdir(d)):
        if f.endswith(".py") and not f.startswith("._"):
            src += f"\n# ===== {comp}/{f}\n" + open(os.path.join(d, f), errors="ignore").read()
m1 = [{"role": "system", "content": "You review code."},
      {"role": "user", "content": "Code:\n" + src[:12000] + "\nWhat does it do?"}]
LONG_Q = "Explain, in order, every function that touches the cache. " * 40     # turn 2 grows by ~500 tokens

def overflow(msg):
    """the wording OpenAI-compatible clients (pi, for example) recognise: Input length (N) exceeds model's maximum
    context length (M)., N > M"""
    m = re.match(r"Input length \((\d+)\) exceeds model's maximum context length \((\d+)\)\.", msg or "")
    return bool(m) and int(m.group(1)) > int(m.group(2))


try:
    # ------------------------------------------------------------------ 2. None -> 400
    p, port = start({"NX2_LONG_BUDGET_GB": "1.0"}, "s_tiny.log")
    r = chat(port, m1)
    check("memory budget exceeded -> HTTP 400 with the largest prompt that fits (overflow wording clients know)",
          r["status"] == 400 and r["error"]["code"] == "context_length_exceeded" and "at most" in r["error"]["message"]
          and overflow(r["error"]["message"]), str(r.get("error"))[:200])
    r = chat(port, m1, max_tokens=300000)
    check("past 262,144 positions with the reply -> HTTP 400 (overflow wording clients know, names long mode)",
          r["status"] == 400 and "262,144" in r["error"]["message"] and overflow(r["error"]["message"])
          and "long_mode" in r["error"]["message"], str(r.get("error"))[:200])
    r = chat(port, m1, max_tokens=300000, nx2={"long_mode": True})
    check("long mode past the memory plan -> HTTP 400 (overflow wording clients know)",
          r["status"] == 400 and r["error"]["code"] == "context_length_exceeded" and overflow(r["error"]["message"])
          and "in long mode" in r["error"]["message"], str(r.get("error"))[:200])
    stop(p)
    # ------------------------------------------------------------------ 3. phase 1: the turn lengths
    p, port = start({"NX2_LONG_BUDGET_GB": "1000"}, "s_phase1.log")
    a1 = chat(port, m1)
    n1 = get(port, "/nx2/stats")["recent"][-1]["prompt"]
    m2 = m1 + [{"role": "assistant", "content": a1["content"]}, {"role": "user", "content": LONG_Q}]
    a2 = chat(port, m2)
    n2 = get(port, "/nx2/stats")["recent"][-1]["prompt"]
    stop(p)
    # the server's ladder test (extras 0 here): NONKV + store at prompt + reply + the prefill transient at the
    # prompt, against the budget less 0.006 GB (the store's 512 positions of slack)
    need8 = lambda n: lp.NONKV_GB[2048] + lp.plan_kv_gb(n + M, 8, step=2048, prefill_tokens=n) + 0.006
    budget = (need8(n1) + need8(n2)) / 2
    say(f"3. turn lengths {n1} -> {n2} tokens; budget {budget:.5f} GB: turn 1 fits 8/8 at 2,048, turn 2 does not")
    # ------------------------------------------------------------------ 3. phase 2: across the width boundary
    p, port = start({"NX2_LONG_BUDGET_GB": f"{budget:.6f}"}, "s_phase2.log")
    b1 = chat(port, m1)
    r1 = get(port, "/nx2/stats")["recent"][-1]
    m2 = m1 + [{"role": "assistant", "content": b1["content"]}, {"role": "user", "content": LONG_Q}]
    b2 = chat(port, m2)
    r2 = get(port, "/nx2/stats")["recent"][-1]
    b2f = chat(port, m2, {"reuse": False, "store": False})
    plan = lambda r: (r.get("kind"), r.get("step"))
    check("turn 2 crosses a plan boundary: the first store is carried over (another chunk: as is; other widths: "
          "re-stored), not re-prefilled; it answers",
          plan(r1) == ("long:8/8", 2048) and plan(r2) != plan(r1) and r2.get("reused", 0) > 0
          and r2.get("carried_from") == r1.get("kind") and bool(b2["content"]),
          f"turn 1 {plan(r1)}, turn 2 {plan(r2)}, reused {r2.get('reused')}, carried from {r2.get('carried_from')}; "
          f"same text as a fresh prefill with the new plan: {b2['content'] == b2f['content']}")
    m3 = m2 + [{"role": "assistant", "content": b2["content"]}, {"role": "user", "content": "And the snapshots?"}]
    b3 = chat(port, m3)
    r3 = get(port, "/nx2/stats")["recent"][-1]
    b3f = chat(port, m3, {"reuse": False, "store": False})
    check("turn 3 reuses the turn-2 store (same plan); == fresh prefill",
          plan(r3) == plan(r2) and r3.get("reused", 0) > 0 and b3["content"] == b3f["content"],
          f"resumed at {r3.get('reused')} from {r3.get('from')}; sessions {get(port, '/nx2/stats')['sessions']['kinds']}")
    # ------------------------------------------------------------------ 4. head freed, then rebuilt
    st = get(port, "/nx2/stats")
    short = [{"role": "user", "content": "Say hello."}]
    body = {"model": "default_model", "messages": short, "max_tokens": 16, "temperature": 0,
            "chat_template_kwargs": {"enable_thinking": False}}
    outs = []
    for nx2 in ({}, {"spec": False, "fresh": True}):
        c = http.client.HTTPConnection("127.0.0.1", port, timeout=600)
        c.request("POST", "/v1/chat/completions", json.dumps({**body, "nx2": nx2}), {"Content-Type": "application/json"})
        outs.append(json.loads(c.getresponse().read())["choices"][0]["message"]["content"])
        c.close()
    st2 = get(port, "/nx2/stats")
    check("long prompts take the MTP head out of memory; the next short request brings it back (== mlx-lm)",
          st["head_resident"] is False and st2["head_resident"] is True and st2["recent"][-2]["path"] == "spec"
          and outs[0] == outs[1], f"head in memory after long turns: {st['head_resident']}, after the short one: "
                                  f"{st2['head_resident']}")
    stop(p)
finally:
    subprocess.run(["pkill", "-f", f"nx2_server.py --model {A.toy_dir}"], capture_output=True)
bad = [k for k, v in results.items() if not v["ok"]]
say("ALL PASSED" if not bad else f"FAILED: {bad} (logs in {tmp})")
if not bad:
    shutil.rmtree(tmp)

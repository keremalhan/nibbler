"""Thinking budget through the server (toy package): "nx2": {"thinking_budget": N} on thinking requests,
a coding agent's request shape (tools; enable_thinking + preserve_thinking; a thinking step at T 0.6 / 0.95 / 20; seeded).
The toy never closes thinking by itself, so a budget below max_tokens is always reached.
  1 short path, greedy: budget hit -> the reply equals mlx-lm's own path with the budget ("spec": false), the record
    says thinking_forced, usage reports it (thinking_forced, completion_tokens_details.reasoning_tokens = N)
  2 short path, sampled: budget hit -> reasoning then an answer; a second seeded run reproduces it; a budget past
    max_tokens (or none, or 0) -> the same reply as no budget, thinking_forced false
  3 streaming: the reasoning deltas end where the close was forced, the answer follows as content, the close tags
    never reach the content
  4 long path: sampled (speculative on the paged stores) and greedy (mlx-lm's decode) both close at the budget
  5 mlx-lm's own path (logprobs requested): the close is forced there too
  6 the session after a forced close: a greedy next turn resumed from it == the same turn on a fresh prefill
  7 a request without thinking ignores the budget
  python nibbler/serve/test_budget.py --toy-dir DIR
"""
import argparse, http.client, json, os, shutil, signal, socket, subprocess, sys, tempfile, time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
ap = argparse.ArgumentParser()
ap.add_argument("--toy-dir", required=True)
A = ap.parse_args()
tmp = tempfile.mkdtemp(prefix="nx2-budget-")
say = lambda *a: print(time.strftime("%H:%M:%S"), *a, flush=True)
ok = True
N, MAXT = 24, 64


def check(name, cond, info=""):
    global ok
    ok &= bool(cond)
    say(("PASS " if cond else "FAIL ") + name + (f"  {info}" if info else ""))


with socket.socket() as s_:
    s_.bind(("127.0.0.1", 0))
    PORT = s_.getsockname()[1]
env = dict(os.environ, NX2_SESSION_DIR=f"{tmp}/sessions", NX2_WEIGHTS_GB="20.73", NX2_CACHE_GB="6", NX2_DISK_GB="8",
           NX2_MTP=os.path.join(A.toy_dir, "mtp.safetensors"), NX2_LONG_EXACT="128", NX2_LONG_TOKENS="3000",
           NX2_LONG_REPLY_ALLOC="64", NX2_LONG_GROW="256")
proc = subprocess.Popen([sys.executable, f"{HERE}/nx2_server.py", "--model", A.toy_dir,
                         "--trust-remote-code", "--port", str(PORT), "--max-tokens", "32", "--prefill-step-size",
                         "1024", "--log-level", "INFO"], stdout=open(f"{tmp}/server.log", "w"),
                        stderr=subprocess.STDOUT, env=env, start_new_session=True)
TOOLS = [{"type": "function", "function": {"name": "read_file", "description": "Read a file of the workspace.",
                                           "parameters": {"type": "object", "properties": {"path": {"type": "string"}},
                                                          "required": ["path"]}}}]
SYSTEM = {"role": "system", "content": "You are a coding agent. Use the tools when they help."}


def get(path):
    c = http.client.HTTPConnection("127.0.0.1", PORT, timeout=600)
    c.request("GET", path)
    r = json.loads(c.getresponse().read())
    c.close()
    return r


def body(msgs, nx2=None, think=True, greedy=False, seed=7, max_tokens=MAXT, **kw):
    smp = dict(temperature=0.0) if greedy else (dict(temperature=0.6, top_p=0.95, top_k=20) if think else
                                                dict(temperature=0.7, top_p=0.8, top_k=20))
    return {"model": "default_model", "messages": [SYSTEM] + msgs, "max_tokens": max_tokens, "tools": TOOLS,
            "chat_template_kwargs": {"enable_thinking": think, "preserve_thinking": True}, "seed": seed, **smp,
            **({"nx2": nx2} if nx2 else {}), **kw}


def post(msgs, **kw):
    c = http.client.HTTPConnection("127.0.0.1", PORT, timeout=3600)
    c.request("POST", "/v1/chat/completions", json.dumps(body(msgs, **kw)), {"Content-Type": "application/json"})
    out = json.loads(c.getresponse().read())
    c.close()
    m = out["choices"][0]["message"]
    return {"content": m.get("content") or "", "reasoning": m.get("reasoning") or m.get("reasoning_content") or "",
            "tool_calls": m.get("tool_calls"), "usage": out.get("usage") or {}, "finish": out["choices"][0].get(
                "finish_reason")}


def stream(msgs, **kw):
    b = body(msgs, **kw)
    b["stream"] = True
    b["stream_options"] = {"include_usage": True}
    c = http.client.HTTPConnection("127.0.0.1", PORT, timeout=3600)
    c.request("POST", "/v1/chat/completions", json.dumps(b), {"Content-Type": "application/json"})
    r = c.getresponse()
    reasoning, content, order, usage = "", "", [], None
    for line in r:
        if not line.startswith(b"data:") or line.strip() == b"data: [DONE]":
            continue
        d = json.loads(line[5:])
        if d.get("usage"):
            usage = d["usage"]
        for ch in d.get("choices") or []:
            dl = ch.get("delta") or {}
            rs = dl.get("reasoning") or dl.get("reasoning_content")
            if rs:
                reasoning += rs
                order.append("r")
            if dl.get("content"):
                content += dl["content"]
                order.append("c")
    c.close()
    return reasoning, content, order, usage


def rec():
    return get("/nx2/stats")["recent"][-1]


from mlx_lm.tokenizer_utils import load as load_tok  # noqa: E402
from pathlib import Path  # noqa: E402
tok = load_tok(Path(A.toy_dir))
src = ""
for comp in ("mtp", "serve"):
    d = f"{ROOT}/nibbler/{comp}"
    for f in sorted(os.listdir(d)):
        if f.endswith(".py") and not f.startswith("._"):
            src += open(os.path.join(d, f), errors="ignore").read()
ids = tok.encode(src)
short = [{"role": "user", "content": "The test test_parse fails with KeyError 'id'. Fix it."}]
longm = [{"role": "user", "content": "Read this:\n" + tok.decode(ids[:4000]) + "\nWhat does it do?"}]

t0 = time.time()
while True:
    try:
        if get("/nx2/stats").get("pid") == proc.pid:
            break
    except Exception:
        if proc.poll() is not None or time.time() - t0 > 300:
            sys.exit(f"server did not start, see {tmp}/server.log")
        time.sleep(0.5)
try:
    # 1 greedy, short path vs mlx-lm's own path
    g = post(short, greedy=True, nx2={"thinking_budget": N, "reuse": False, "store": False})
    rg = rec()
    m = post(short, greedy=True, nx2={"thinking_budget": N, "spec": False, "fresh": True})
    rm = rec()
    check("1 short greedy: budget hit, == mlx-lm's own path with the budget; record and usage say forced",
          rg.get("path") == "spec" and rg.get("thinking_forced") is True and rg.get("thinking_tokens") == N
          and rm.get("path") == "mlx-lm" and rm.get("thinking_forced") is True
          and (g["reasoning"], g["content"]) == (m["reasoning"], m["content"])
          and g["usage"].get("thinking_forced") is True
          and (g["usage"].get("completion_tokens_details") or {}).get("reasoning_tokens") == N,
          f"usage {g['usage']}, reasoning {len(g['reasoning'])} chars, content {len(g['content'])} chars")
    # 2 sampled
    a = post(short, nx2={"thinking_budget": N, "reuse": False, "store": False})
    ra = rec()
    b = post(short, nx2={"thinking_budget": N, "reuse": False, "store": False})
    nb = [post(short, nx2={"reuse": False, "store": False, **x}) for x in ({}, {"thinking_budget": 0},
                                                                        {"thinking_budget": MAXT + 100})]
    rn = rec()
    check("2 short sampled: budget hit, reproducible; no budget / 0 / past max_tokens -> the same reply, not forced",
          ra.get("path") == "spec-sampling" and ra.get("thinking_forced") is True and a == b and bool(a["content"])
          and nb[0]["content"] == nb[1]["content"] == nb[2]["content"] and nb[0]["reasoning"] == nb[2]["reasoning"]
          and rn.get("thinking_forced") is False and nb[2]["usage"].get("thinking_forced") is False,
          f"forced reply: {len(a['reasoning'])} reasoning chars, {len(a['content'])} content chars; unforced finish "
          f"{nb[0]['finish']}")
    # 3 streaming
    rs, cs, order, us = stream(short, nx2={"thinking_budget": N, "reuse": False, "store": False})
    check("3 streaming: reasoning deltas, then the answer as content; the close tags are not in the content",
          rs == a["reasoning"] and cs == a["content"] and "r" in order and "c" in order
          and order.index("c") > max(i for i, x in enumerate(order) if x == "r") and "</think>" not in cs
          and (us or {}).get("thinking_forced") is True, f"usage {us}")
    # 4 long path
    ls = post(longm, nx2={"thinking_budget": N, "reuse": False, "store": False})
    rl = rec()
    lg = post(longm, greedy=True, nx2={"thinking_budget": N, "reuse": False, "store": False})
    rlg = rec()
    check("4 long path: speculative (sampled) and mlx-lm's decode (greedy) close at the budget, then answer",
          rl.get("path") == "long-spec" and rl.get("thinking_forced") is True and bool(ls["content"])
          and rlg.get("path") == "long" and rlg.get("thinking_forced") is True and bool(lg["content"]),
          f"{rl.get('path')} {rl.get('thinking_tokens')}, {rlg.get('path')} {rlg.get('thinking_tokens')}")
    # 5 mlx-lm's own path (logprobs)
    lp_ = post(short, nx2={"thinking_budget": N}, logprobs=True)
    rlp = rec()
    check("5 mlx-lm's own path (logprobs): the close is forced there too",
          rlp.get("path") == "mlx-lm" and rlp.get("thinking_forced") is True and bool(lp_["content"])
          and lp_["usage"].get("thinking_forced") is True, f"usage {lp_['usage']}")
    # 6 session after a forced close (greedy)
    mid = [{"role": "user", "content": "Read this:\n" + tok.decode(ids[:2300]) + "\nWhy does test_parse fail?"}]
    t1 = post(mid, greedy=True, nx2={"thinking_budget": N})     # ~2,400 tokens: grid snapshots (step 1024)
    nxt = mid + [{"role": "assistant", "content": t1["content"]}, {"role": "user", "content": "Now run the tests."}]
    r_res = post(nxt, greedy=True)
    rr = rec()
    r_fresh = post(nxt, greedy=True, nx2={"reuse": False, "store": False})
    check("6 greedy next turn resumed after a forced close == the same turn on a fresh prefill",
          (r_res["reasoning"], r_res["content"]) == (r_fresh["reasoning"], r_fresh["content"])
          and rr.get("reused", 0) > 0, f"resumed at {rr.get('reused')}")
    # 7 no thinking
    nt = post(short, think=False, nx2={"thinking_budget": N, "reuse": False, "store": False})
    rnt = rec()
    nt0 = post(short, think=False, nx2={"reuse": False, "store": False})
    check("7 a request without thinking ignores the budget", rnt.get("thinking_forced") is False and nt == nt0)
finally:
    os.killpg(proc.pid, signal.SIGTERM)
    proc.wait(timeout=120)
shutil.rmtree(tmp, ignore_errors=True)
print("BUDGET SERVER TEST PASSED" if ok else "BUDGET SERVER TEST FAILED")
sys.exit(0 if ok else 1)

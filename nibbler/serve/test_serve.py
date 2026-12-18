"""End-to-end test of the nibbler server through HTTP (starts the server as a subprocess).

  toy:        python nibbler/serve/test_serve.py --toy-dir DIR      (make_toy_package.py DIR first)
  real model: python nibbler/serve/test_serve.py --long

Checks:
  identity   greedy chat, 3 turns: speculative + cache reuse == speculative fresh prefill == mlx-lm generation
             (the same server with "nx2": {"spec": false}), content and finish_reason
  stream     SSE: deltas add up to the non-streamed answer, [DONE], usage chunk (prompt / completion / cached tokens)
  tools      a tool definition, the model's tool call (real model), then the tool result round trip; spec == mlx-lm
  queue      two requests at once: both complete, in arrival order; /v1/models answers during a generation
  cancel     a streaming client that disconnects stops its generation; a queued request whose client left is skipped
  ssd        RAM sessions moved to the SSD, the chat continues from the SSD copy; == fresh prefill
  sampling   temperature 0.7 / top-p 0.8 / top-k 20 requests take speculative sampling; a seed reproduces the answer
  agent      a coding agent's request shape: tools always present; thinking on at T=0.6 / top-p 0.95 /
             top-k 20 takes speculative sampling (native verify); its 1-token warm-up with "nx2": {"store": false}
             answers one token and leaves the session store as it was (also when it reused a stored session)
  longpath   (real model, --only longpath) a ~55K-token prompt takes the paged sparse cache path
  ttft       (--long) an ~8K-token conversation: turn-2 time to first token with and without reuse, identical tokens
"""
import argparse, http.client, json, os, signal, subprocess, sys, threading, time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
ap = argparse.ArgumentParser()
ap.add_argument("--model", default=os.environ.get("NIBBLER_QWEN", "mlx-community/Qwen3.6-35B-A3B-4bit-DWQ"))
ap.add_argument("--toy-dir", default="")
ap.add_argument("--port", type=int, default=8093)
ap.add_argument("--prefill-step", type=int, default=0, help="0: 64 for the toy, 2048 (mlx-lm default) otherwise")
ap.add_argument("--max-tokens", type=int, default=0)
ap.add_argument("--long", action="store_true")
ap.add_argument("--session-dir", default="")
ap.add_argument("--only", default="", help="comma list of: identity,stream,tools,queue,cancel,ssd,sampling,agent,ttft,"
                                           "longpath")
A = ap.parse_args()
toy = bool(A.toy_dir)
model = A.toy_dir or A.model
step = A.prefill_step or (64 if toy else 2048)
MAXT = A.max_tokens or (40 if toy else 160)
sdir = A.session_dir or os.path.join(os.environ.get("TMPDIR", "/tmp"), f"nx2-test-sessions-{os.getpid()}")
say = lambda *a: print(time.strftime("%H:%M:%S"), *a, flush=True)
results = {}
ONLY = set(A.only.split(",")) if A.only else None


def want(name):
    return ONLY is None or name in ONLY


def start_server():
    env = dict(os.environ, NX2_SESSION_DIR=sdir, NX2_DISK_GB="4", NX2_CACHE_GB="2")
    if toy:
        env["NX2_MTP"] = os.path.join(A.toy_dir, "mtp.safetensors")
        env["NX2_WEIGHTS_GB"] = "20.73"                 # plan the long path as if the real weights were loaded
    cmd = [sys.executable, f"{HERE}/nx2_server.py", "--model", model,
           "--trust-remote-code", "--port", str(A.port), "--prefill-step-size", str(step), "--max-tokens", str(MAXT),
           "--temp", "0.7", "--top-p", "0.8", "--top-k", "20", "--log-level", "INFO"]
    log = open(os.path.join(sdir + ".server.log"), "w")
    os.makedirs(sdir, exist_ok=True)
    p = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT, env=env, start_new_session=True)
    t0 = time.time()
    while time.time() - t0 < 600:
        try:
            if get("/nx2/stats").get("pid") != p.pid:          # another server on this port
                sys.exit(f"port {A.port} is served by another process")
            # the model loads with the first request: warm it (load + compile) once
            chat([{"role": "user", "content": "hi"}], max_tokens=4, temperature=0)
            say(f"server ready in {time.time() - t0:.0f} s (log {sdir}.server.log)")
            return p
        except Exception:
            if p.poll() is not None:
                sys.exit(f"server died, see {sdir}.server.log")
            time.sleep(1)
    sys.exit("server did not start")


def conn():
    return http.client.HTTPConnection("127.0.0.1", A.port, timeout=3600)


def get(path):
    c = conn()
    c.request("GET", path)
    r = c.getresponse()
    body = r.read()
    c.close()
    if r.status != 200:
        raise RuntimeError(f"GET {path}: {r.status}")
    return json.loads(body)


def chat(messages, max_tokens=None, temperature=0, tools=None, nx2=None, stream=False, **extra):
    body = {"model": "default_model", "messages": messages, "max_tokens": max_tokens or MAXT,
            "temperature": temperature, "chat_template_kwargs": {"enable_thinking": False}, **extra}
    if tools:
        body["tools"] = tools
    if nx2 is not None:
        body["nx2"] = nx2
    if stream:
        body["stream"] = True
        body["stream_options"] = {"include_usage": True}
    c = conn()
    t0 = time.perf_counter()
    c.request("POST", "/v1/chat/completions", json.dumps(body), {"Content-Type": "application/json"})
    r = c.getresponse()
    if not stream:
        out = json.loads(r.read())
        c.close()
        if r.status != 200:
            raise RuntimeError(f"chat: {r.status} {out}")
        msg = out["choices"][0]["message"]
        return {"content": msg.get("content"), "tool_calls": msg.get("tool_calls"),
                "finish": out["choices"][0]["finish_reason"], "usage": out.get("usage"),
                "seconds": time.perf_counter() - t0}
    content, tool_calls, finish, usage, t_first, done = "", [], None, None, None, False
    for line in r:
        line = line.decode().strip()
        if not line.startswith("data:"):
            continue
        if line == "data: [DONE]":
            done = True
            break
        ev = json.loads(line[5:])
        if ev.get("usage") and not ev.get("choices"):
            usage = ev["usage"]
            continue
        ch = ev["choices"][0]
        d = ch.get("delta", {})
        if d.get("content"):
            t_first = t_first or time.perf_counter()
            content += d["content"]
        if d.get("tool_calls"):
            t_first = t_first or time.perf_counter()
            tool_calls += d["tool_calls"]
        if ch.get("finish_reason"):
            finish = ch["finish_reason"]
        if ev.get("usage"):
            usage = ev["usage"]
    c.close()
    return {"content": content, "tool_calls": tool_calls or None, "finish": finish, "usage": usage, "done": done,
            "ttft": (t_first - t0) if t_first else None, "seconds": time.perf_counter() - t0}


def check(name, ok, info=""):
    results[name] = {"ok": bool(ok), "info": info}
    say(("PASS " if ok else "FAIL ") + name + (f"  {info}" if info else ""))


def stats():
    return get("/nx2/stats")


SYSTEM = {"role": "system", "content": "You are a concise assistant. Answer in a few sentences."}
proc = start_server()
try:
    # ------------------------------------------------------------------ identity, 3 turns
    if want('identity'):
        msgs = [SYSTEM, {"role": "user", "content": "Explain what a hash map is and give one use case."}]
        same_all = True
        for turn, follow in enumerate(["How does it handle collisions?", "Write a tiny Python example.", None]):
            spec = chat(msgs)
            rec = stats()["recent"][-1]
            fresh = chat(msgs, nx2={"reuse": False, "store": False})
            stock = chat(msgs, nx2={"spec": False, "fresh": True})
            same = (spec["content"], spec["finish"]) == (fresh["content"], fresh["finish"]) == (stock["content"],
                                                                                                   stock["finish"])
            same_all &= same
            say(f"turn {turn + 1}: prompt {rec.get('prompt')} tokens, reused {rec.get('reused')}, "
                f"{rec.get('tokens')} tokens, {rec.get('tokens_per_step')} tokens/step, finish {spec['finish']}, "
                f"identical {same}")
            if not same:
                say("  spec :", repr(spec["content"])[:160])
                say("  stock:", repr(stock["content"])[:160])
            if follow is None:
                break
            msgs = msgs + [{"role": "assistant", "content": spec["content"]}, {"role": "user", "content": follow}]
        check("identity (spec+reuse == spec fresh == mlx-lm, 3 turns)", same_all)
    # ------------------------------------------------------------------ streaming
    if want('stream'):
        msgs = msgs if want("identity") else [SYSTEM, {"role": "user", "content": "Explain what a hash map is."}]
        s1 = chat(msgs, stream=True)
        s0 = chat(msgs, nx2={"spec": False, "fresh": True})
        u = s1["usage"] or {}
        check("stream (deltas == non-streamed mlx-lm answer, [DONE], usage)",
              s1["done"] and s1["content"] == s0["content"] and u.get("prompt_tokens", 0) > 0
              and u.get("completion_tokens", 0) > 0, f"usage {u}")
    # ------------------------------------------------------------------ tools
    if want('tools'):
        tools = [{"type": "function", "function": {
            "name": "get_weather", "description": "Current weather for a city.",
            "parameters": {"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]}}}]
        tmsgs = [{"role": "system", "content": "Use the tools when they help."},
                 {"role": "user", "content": "What is the weather in Rome right now?"}]
        t_spec = chat(tmsgs, tools=tools)
        t_stock = chat(tmsgs, tools=tools, nx2={"spec": False, "fresh": True})

        def sig(r):                                       # mlx_lm.server gives every tool call a random id
            return (r["content"], [(c.get("type"), c["function"]["name"], c["function"]["arguments"])
                                   for c in (r["tool_calls"] or [])], r["finish"])
        same = sig(t_spec) == sig(t_stock)
        t_stream = chat(tmsgs, tools=tools, stream=True)        # pi streams: the same call through SSE deltas
        same_stream = sig(t_stream)[1:] == sig(t_spec)[1:]
        calls = t_spec["tool_calls"] or []
        info = f"finish {t_spec['finish']}, calls {[c['function']['name'] for c in calls]}"
        if calls:
            call = calls[0]
            tmsgs2 = tmsgs + [{"role": "assistant", "content": t_spec["content"] or "", "tool_calls": [call]},
                              {"role": "tool", "tool_call_id": call.get("id", "call_0"), "name": "get_weather",
                               "content": json.dumps({"city": "Rome", "temp_c": 19, "sky": "clear"})}]
        else:                                             # toy model: no call to parse, so feed a well-formed one
            call = {"id": "call_0", "type": "function", "function": {"name": "get_weather",
                                                                       "arguments": json.dumps({"city": "Rome"})}}
            tmsgs2 = tmsgs + [{"role": "assistant", "content": "", "tool_calls": [call]},
                              {"role": "tool", "tool_call_id": "call_0", "name": "get_weather",
                               "content": json.dumps({"city": "Rome", "temp_c": 19, "sky": "clear"})}]
        r_spec = chat(tmsgs2, tools=tools)
        r_stock = chat(tmsgs2, tools=tools, nx2={"spec": False, "fresh": True})
        same2 = (r_spec["content"], r_spec["finish"]) == (r_stock["content"], r_stock["finish"])
        ok = same and same2 and same_stream and (toy or (t_spec["finish"] == "tool_calls" and calls))
        check("tools (call parsed, result round trip, spec == mlx-lm)", ok,
              info + f"; call == mlx-lm {same}, streamed call == {same_stream}, answer after the result == mlx-lm "
              f"{same2}: "
              f"{repr((r_spec['content'] or '')[:100])}")
    # ------------------------------------------------------------------ queue + /v1/models during generation
    if want('queue'):
        order, lat = [], []

        def worker(i, n):
            chat([SYSTEM, {"role": "user", "content": f"Count from 1 to {n} in words."}], max_tokens=n)
            order.append(i)

        th = [threading.Thread(target=worker, args=(i, MAXT * 2)) for i in range(2)]
        th[0].start()
        time.sleep(0.3)
        th[1].start()
        time.sleep(0.5)
        for _ in range(3):
            t = time.perf_counter()
            get("/v1/models")
            lat.append(time.perf_counter() - t)
            time.sleep(0.2)
        for t in th:
            t.join()
        check("queue (both complete in arrival order; /v1/models answers during generation)",
              order == [0, 1] and max(lat) < 3.0, f"order {order}, /v1/models latency {[round(x, 3) for x in lat]} s")
    # ------------------------------------------------------------------ cancel
    if want('cancel'):
        seq_before = max([x["seq"] for x in stats()["recent"]] or [0])
        body = {"model": "default_model", "stream": True, "temperature": 0, "max_tokens": MAXT * 8,
                "messages": [SYSTEM, {"role": "user", "content": "Write a very long story about a lighthouse."}],
                "chat_template_kwargs": {"enable_thinking": False}}
        c = conn()
        c.request("POST", "/v1/chat/completions", json.dumps(body), {"Content-Type": "application/json"})
        r = c.getresponse()
        got = 0
        while got < 3:
            if r.fp.readline().startswith(b"data:"):
                got += 1
        r.close()
        c.close()                                         # the client walks away mid-stream
        c2 = conn()                                       # a second request that leaves while queued behind a third
        body2 = dict(body, max_tokens=MAXT * 8)
        c3_out = {}
        t3 = threading.Thread(target=lambda: c3_out.update(chat([SYSTEM, {"role": "user", "content": "Say ok."}],
                                                                max_tokens=8)))
        blocker = threading.Thread(target=lambda: chat([SYSTEM, {"role": "user", "content": "List twenty animals."}],
                                                       max_tokens=MAXT * 4))
        blocker.start()
        time.sleep(0.3)
        c2.request("POST", "/v1/chat/completions", json.dumps(body2), {"Content-Type": "application/json"})
        time.sleep(0.05)
        c2.sock.close()                                   # gone before its turn
        t3.start()
        blocker.join()
        t3.join()
        rec = [x for x in stats()["recent"] if x["seq"] > seq_before]
        spec_recs = [x for x in rec if x.get("path") == "spec"]
        first = spec_recs[0] if spec_recs else {}
        # spec_recs: the abandoned stream, the blocker, then the client that left while queued (skipped, so absent, or
        # stopped as soon as the watcher saw the close), then the last request
        left = spec_recs[2:-1]
        ok = (first.get("tokens", MAXT * 8) < MAXT * 8 and bool(c3_out) and len(spec_recs) in (3, 4)
              and all(x.get("tokens", 0) < MAXT * 8 for x in left))
        check("cancel (disconnect stops the running request; a request whose client left in the queue is dropped)", ok,
              f"abandoned stream stopped after {first.get('tokens')} of {MAXT * 8} tokens; queued-and-abandoned: "
              f"{'skipped' if not left else 'stopped after ' + str(left[0].get('tokens')) + ' tokens'}; requests run: "
              f"{[x.get('tokens') for x in spec_recs]}")
    # ------------------------------------------------------------------ SSD round trip
    if want('ssd'):
        # a first turn longer than two prefill chunks, so that it leaves a snapshot to resume from
        text = open(f"{ROOT}/nibbler/mtp/spec_engine.py").read()[: (1000 if toy else 12000)]
        cm = [SYSTEM, {"role": "user", "content": "Here is some code:\n" + text + "\nWhat does the first function do?"}]
        a = chat(cm)
        cm2 = cm + [{"role": "assistant", "content": a["content"]}, {"role": "user", "content": "Which is the longest?"}]
        b_disk = chat(cm2, nx2={"evict": True})
        rec = stats()["recent"][-1]
        b_fresh = chat(cm2, nx2={"reuse": False, "store": False})
        st = stats()["sessions"]
        check("ssd (continue a chat from the SSD copy == fresh prefill)",
              rec.get("from") == "disk" and rec.get("reused", 0) > 0 and b_disk["content"] == b_fresh["content"],
              f"resumed from {rec.get('from')} at token {rec.get('reused')}, store {st}")
    # ------------------------------------------------------------------ speculative sampling
    if want('sampling'):
        sm = [SYSTEM, {"role": "user", "content": "Write a short Python function that reverses a string."}]
        kw = dict(temperature=0.7, top_p=0.8, top_k=20)
        s1 = chat(sm, seed=7, **kw)
        r1 = stats()["recent"][-1]
        s2 = chat(sm, seed=7, stream=True, **kw)
        s3 = chat(sm, seed=8, **kw)
        s0 = chat(sm, seed=7, nx2={"spec": False}, **kw)
        r0 = stats()["recent"][-1]
        check("sampling (speculative path, seed reproduces the answer, streamed == not streamed)",
              r1.get("path") == "spec-sampling" and r0.get("path") == "mlx-lm" and s1["content"] == s2["content"]
              and bool(s1["content"]) and s1["finish"] in ("stop", "length"),
              f"tokens/step {r1.get('tokens_per_step')}, seed 8 differs: {s3['content'] != s1['content']}; "
              f"{repr(s1['content'][:60])}")
    # ------------------------------------------------------------------ a coding agent's request shape
    if want('agent'):
        atools = [{"type": "function", "function": {
            "name": "read_file", "description": "Read a file of the workspace.",
            "parameters": {"type": "object", "properties": {"path": {"type": "string"}}, "required": ["path"]}}}]
        asys = {"role": "system", "content": "You are a coding agent. Use the tools when they help."}
        think = dict(temperature=0.6, top_p=0.95, top_k=20, chat_template_kwargs={"enable_thinking": True})
        q = [asys, {"role": "user", "content": "What does a binary search do? One paragraph."}]
        s0 = stats()["sessions"]
        w = chat([asys, {"role": "user", "content": "hi"}], max_tokens=1, tools=atools, nx2={"store": False}, **think)
        rw = stats()["recent"][-1]
        s1 = stats()["sessions"]
        a1 = chat(q, max_tokens=MAXT, tools=atools, seed=3, **think)
        ra = stats()["recent"][-1]
        s2 = stats()["sessions"]
        w2 = chat(q, max_tokens=1, tools=atools, nx2={"store": False}, **think)      # reuses that chat's session
        rw2 = stats()["recent"][-1]
        s3 = stats()["sessions"]
        same = lambda x, y: (x["ram_sessions"], x["disk_sessions"]) == (y["ram_sessions"], y["disk_sessions"])
        check("agent (tools + thinking at T=0.6 / top-p 0.95 / top-k 20: speculative sampling, native verify; 1-token "
              "warm-up with store false answers one token, store unchanged, also after reusing a session)",
              ra.get("path") == "spec-sampling" and ra.get("verify") == "native" and a1["usage"]["completion_tokens"] > 0
              and rw.get("path") == "spec-sampling" and w["usage"]["completion_tokens"] == 1 and w["finish"] == "length"
              and same(s0, s1) and w2["usage"]["completion_tokens"] == 1 and rw2.get("reused", 0) > 0 and same(s2, s3),
              f"answer {ra.get('path')} {ra.get('verify')} k={ra.get('k')} tokens/step {ra.get('tokens_per_step')}, growths "
              f"{ra.get('kv_growths')}; warm-up {rw.get('path')} {w['usage']} {w['finish']} / {w2['usage']} {w2['finish']}, "
              f"sessions {s0['ram_sessions']}+{s0['disk_sessions']} -> {s1['ram_sessions']}+{s1['disk_sessions']}; second warm-up "
              f"reused {rw2.get('reused')} tokens; sessions {s1['ram_sessions']}+{s1['disk_sessions']} -> "
              f"{s3['ram_sessions']}+{s3['disk_sessions']}")
    # ------------------------------------------------------------------ long prompt -> the sparse cache
    if ONLY and "longpath" in ONLY and not toy:
        src = ""
        for comp in ("mtp", "serve", "fused_moe", "longctx"):         # this project's own sources (no venvs)
            d = f"{ROOT}/nibbler/{comp}"
            for f in sorted(os.listdir(d)):
                if f.endswith(".py") and not f.startswith("._"):
                    src += f"\n# ===== {comp}/{f}\n" + open(os.path.join(d, f), errors="ignore").read()
        lm = [{"role": "system", "content": "You review code."},
              {"role": "user", "content": "Here is a code base:\n" + src[:220000] +
               "\n\nWhich file defines the class SparsePolicy? Answer in one sentence."}]
        o = chat(lm, max_tokens=48, stream=True)
        r = stats()["recent"][-1]
        check("longpath (> NX2_LONG_TOKENS: the paged sparse cache)",
              r.get("path", "").startswith("long") and r.get("prompt", 0) > 49152 and bool(o["content"]) and o["done"],
              f"prompt {r.get('prompt')} tokens, TTFT {r.get('ttft_s')} s, decode {r.get('decode_tps')} tok/s, "
              f"KV {r.get('kv_gb')} GB, finish {o['finish']}: {o['content'][:100]!r}")
    # ------------------------------------------------------------------ TTFT on a long conversation
    if want('ttft'):
        if A.long:
            src = open(f"{ROOT}/nibbler/mtp/spec_engine.py").read() + open(f"{ROOT}/nibbler/mtp/qmv_rows.py").read()
            src = src + open(f"{ROOT}/nibbler/serve/nx2_server.py").read()
            lm = [{"role": "system", "content": "You review code."},
                  {"role": "user", "content": "Here is a code base:\n\n" + src[:30000] + "\n\nSummarise what it does."}]
            a1 = chat(lm, max_tokens=64)
            r1 = stats()["recent"][-1]
            lm2 = lm + [{"role": "assistant", "content": a1["content"]},
                        {"role": "user", "content": "Which function would you test first, and why?"}]
            w = chat(lm2, max_tokens=64, stream=True)                        # with reuse
            rw = stats()["recent"][-1]
            n = chat(lm2, max_tokens=64, stream=True, nx2={"reuse": False, "store": False})
            rn = stats()["recent"][-1]
            st_ = chat(lm2, max_tokens=64, nx2={"spec": False, "fresh": True})
            same = w["content"] == n["content"] == st_["content"]
            check("ttft (turn 2 of an ~8K-token chat: reuse vs fresh prefill, identical tokens)", same,
                  f"turn-1 prompt {r1.get('prompt')} tokens; turn 2 prompt {rw.get('prompt')} tokens: with reuse "
                  f"resumed at {rw.get('reused')} ({rw.get('from')}), TTFT server {rw.get('ttft_s')} s / client "
                  f"{w['ttft']:.3f} s; fresh prefill TTFT server {rn.get('ttft_s')} s / client {n['ttft']:.3f} s; "
                  f"decode {rw.get('decode_tps')} tok/s")
            # decode speed through the server, streamed, 256 tokens: speculative vs mlx-lm (+ the fused MoE) paths
            sp = [SYSTEM, {"role": "user", "content": "Write a Python function that merges overlapping intervals, with "
                                                      "a docstring and three tests."}]
            for rep in range(2):
                for path in ("spec", "mlx-lm", "spec T=0.7", "mlx-lm T=0.7"):
                    kw = dict(temperature=0.7, top_p=0.8, top_k=20, seed=11 + rep) if "T=" in path else {}
                    o = chat(sp, max_tokens=256, stream=True, nx2={"spec": path.startswith("spec"), "store": False},
                             **kw)
                    n_tok = (o["usage"] or {}).get("completion_tokens", 0)
                    rate = (n_tok - 1) / (o["seconds"] - o["ttft"]) if o["ttft"] and n_tok > 1 else None
                    results.setdefault("decode_tps", {}).setdefault(path, []).append(round(rate, 1) if rate else None)
            say(f"decode tok/s through the server (2 reps): {results['decode_tps']}")
            results["ttft_numbers"] = {"turn1_prompt": r1.get("prompt"), "turn2_prompt": rw.get("prompt"),
                                       "reused": rw.get("reused"), "ttft_reuse_server": rw.get("ttft_s"),
                                       "ttft_reuse_client": w["ttft"], "ttft_fresh_server": rn.get("ttft_s"),
                                       "ttft_fresh_client": n["ttft"]}
finally:
    os.killpg(proc.pid, signal.SIGTERM)
    proc.wait(timeout=60)
json.dump(results, open(f"{HERE}/results_serve{'_toy' if toy else ''}.json", "w"), indent=1)
bad = [k for k, v in results.items() if isinstance(v, dict) and "ok" in v and not v["ok"]]
say("ALL PASSED" if not bad else f"FAILED: {bad}")

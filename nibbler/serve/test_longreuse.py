"""Cross-turn reuse on the long path (the paged sparse cache): a chat continued from its stored long session gives the
same tokens as a fresh long-path prefill, from RAM and after an SSD round trip, greedy and seeded sampling.

  toy:        python nibbler/serve/test_longreuse.py --toy-dir DIR
        (prompts of ~3000 tokens forced onto the long path, exact window 128 tokens so that it shifts, step 64)
  real model: python nibbler/serve/test_longreuse.py --model M
        (a ~65K-token chat: turn-2 time to first token with and without reuse)
"""
import argparse, http.client, json, os, shutil, signal, socket, subprocess, sys, tempfile, time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
ap = argparse.ArgumentParser()
ap.add_argument("--toy-dir", default="")
ap.add_argument("--model", default=os.environ.get("NIBBLER_QWEN", "mlx-community/Qwen3.6-35B-A3B-4bit-DWQ"))
ap.add_argument("--chars", type=int, default=0, help="prompt size in characters (default: toy 12000, real 220000)")
A = ap.parse_args()
toy = bool(A.toy_dir)
with socket.socket() as _s:
    _s.bind(("127.0.0.1", 0))
    PORT = _s.getsockname()[1]
tmp = tempfile.mkdtemp(prefix="nx2-longreuse-")
say = lambda *a: print(time.strftime("%H:%M:%S"), *a, flush=True)
results = {}

env = dict(os.environ, NX2_SESSION_DIR=f"{tmp}/sessions", NX2_CACHE_GB="6", NX2_DISK_GB="8")
if toy:
    env["NX2_WEIGHTS_GB"] = "20.73"          # plan the long path as if the real weights were loaded
cmd = [sys.executable, f"{HERE}/nx2_server.py", "--model", A.toy_dir or A.model,
       "--trust-remote-code", "--port", str(PORT), "--max-tokens", "32", "--log-level", "INFO"]
if toy:
    env.update(NX2_MTP=os.path.join(A.toy_dir, "mtp.safetensors"), NX2_LONG_EXACT="128")
    cmd += ["--prefill-step-size", "64"]
p = subprocess.Popen(cmd, stdout=open(f"{tmp}/server.log", "w"), stderr=subprocess.STDOUT, env=env,
                     start_new_session=True)


def get(path):
    c = http.client.HTTPConnection("127.0.0.1", PORT, timeout=600)
    c.request("GET", path)
    r = json.loads(c.getresponse().read())
    c.close()
    return r


def chat(msgs, stream=True, **kw):
    body = {"model": "default_model", "messages": msgs, "max_tokens": 32, "temperature": 0,
            "chat_template_kwargs": {"enable_thinking": False}, "nx2": {"long": "force"} if toy else {}, **kw}
    if "nx2x" in body:
        body["nx2"] = {**body["nx2"], **body.pop("nx2x")}
    if stream:
        body["stream"] = True
    c = http.client.HTTPConnection("127.0.0.1", PORT, timeout=3600)
    t0 = time.perf_counter()
    c.request("POST", "/v1/chat/completions", json.dumps(body), {"Content-Type": "application/json"})
    r = c.getresponse()
    if not stream:
        out = json.loads(r.read())
        c.close()
        return {"content": out["choices"][0]["message"]["content"]}
    content, t_first = "", None
    for line in r:
        line = line.decode().strip()
        if line == "data: [DONE]":
            break
        if line.startswith("data:"):
            ch = (json.loads(line[5:]).get("choices") or [{}])[0]
            d = (ch.get("delta") or {}).get("content")
            if d:
                t_first = t_first or time.perf_counter()
                content += d
    c.close()
    return {"content": content, "ttft": (t_first - t0) if t_first else None}


def check(name, ok, info=""):
    results[name] = {"ok": bool(ok), "info": info}
    say(("PASS " if ok else "FAIL ") + name + (f"  {info}" if info else ""))


try:
    for _ in range(1200):
        try:
            if get("/nx2/stats").get("pid") == p.pid:
                break
        except Exception:
            if p.poll() is not None:
                sys.exit(f"server died, see {tmp}/server.log")
            time.sleep(0.5)
    src = ""
    for comp in ("mtp", "serve", "longctx"):
        d = f"{ROOT}/nibbler/{comp}"
        for f in sorted(os.listdir(d)):
            if f.endswith(".py") and not f.startswith("._"):
                src += f"\n# ===== {comp}/{f}\n" + open(os.path.join(d, f), errors="ignore").read()
    src = src[: A.chars or (12000 if toy else 220000)]
    m1 = [{"role": "system", "content": "You review code."},
          {"role": "user", "content": "Here is a code base:\n" + src + "\n\nWhich file defines SparsePolicy?"}]
    a1 = chat(m1)
    r1 = get("/nx2/stats")["recent"][-1]
    say(f"turn 1: path {r1.get('path')}, prompt {r1.get('prompt')} tokens, TTFT {a1['ttft']:.2f} s")
    m2 = m1 + [{"role": "assistant", "content": a1["content"]}, {"role": "user", "content": "Which class uses it?"}]
    b_reuse = chat(m2)
    r2 = get("/nx2/stats")["recent"][-1]
    b_fresh = chat(m2, nx2x={"reuse": False, "store": False})
    r2f = get("/nx2/stats")["recent"][-1]
    check("turn 2 reuses the long session (RAM) == fresh long-path prefill",
          r2.get("path", "").startswith("long") and r2.get("from") == "ram" and r2.get("reused", 0) > 0
          and b_reuse["content"] == b_fresh["content"],
          f"prompt {r2.get('prompt')} tokens, resumed at {r2.get('reused')}; TTFT with reuse {b_reuse['ttft']:.2f} s "
          f"(server {r2.get('ttft_s')}), fresh {b_fresh['ttft']:.2f} s (server {r2f.get('ttft_s')})")
    m3 = m2 + [{"role": "assistant", "content": b_reuse["content"]}, {"role": "user", "content": "And its test?"}]
    c_disk = chat(m3, nx2x={"evict": True})
    r3 = get("/nx2/stats")["recent"][-1]
    c_fresh = chat(m3, nx2x={"reuse": False, "store": False})
    check("turn 3 from the SSD copy == fresh long-path prefill",
          r3.get("from") == "disk" and r3.get("reused", 0) > 0 and c_disk["content"] == c_fresh["content"],
          f"resumed from {r3.get('from')} at {r3.get('reused')}; store {get('/nx2/stats')['sessions']}")
    m4 = m3 + [{"role": "assistant", "content": c_disk["content"]}, {"role": "user", "content": "Summarise."}]
    kw = dict(temperature=0.7, top_p=0.8, top_k=20, seed=5)
    d_reuse = chat(m4, **kw)
    r4 = get("/nx2/stats")["recent"][-1]
    d_fresh = chat(m4, nx2x={"reuse": False, "store": False}, **kw)
    check("turn 4, seeded sampling: reuse == fresh", r4.get("reused", 0) > 0 and d_reuse["content"] == d_fresh["content"],
          f"resumed at {r4.get('reused')}")
finally:
    os.killpg(p.pid, signal.SIGTERM)
    p.wait(timeout=120)
json.dump(results, open(f"{HERE}/results_longreuse{'_toy' if toy else ''}.json", "w"), indent=1)
bad = [k for k, v in results.items() if not v["ok"]]
say("ALL PASSED" if not bad else f"FAILED: {bad} (log {tmp}/server.log)")
if not bad:
    shutil.rmtree(tmp)

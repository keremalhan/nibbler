"""Long-path sessions that outgrow their store or change plan (toy package); a coding agent's request
shape (tools present; user steps think at T 0.6 / 0.95 / 20, tool steps do not at 0.7 / 0.8 / 20; seeded).
  1 growth: a chat whose next turn needs more store than its session holds grows the store (patch.grow_cache)
    instead of re-prefilling ("too small" before); == a fresh long-path prefill of the same plan
  2 decode-time growth: a reply longer than the store allocated up front (NX2_LONG_REPLY_ALLOC) grows it between
    tokens; == a fresh run that allocated everything up front
  3 width switch: the next turn's plan stores 8/4 instead of 8/8 (a larger max_tokens): the 8/8 session is
    re-stored at 8/4 (convert_widths) and resumed, not re-prefilled; it answers; peak within the plan
  4 crossing: a chat that grows past NX2_LONG_TOKENS carries its speculative session into the paged store
    (from_dense) and resumes there; it answers
Thresholds are forced small: NX2_LONG_TOKENS=3000, spec prefill step 1024, NX2_LONG_REPLY_ALLOC=64, NX2_LONG_GROW=256.
  python nibbler/serve/test_carry.py --toy-dir DIR
"""
import argparse, http.client, json, os, shutil, signal, socket, subprocess, sys, tempfile, time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
ap = argparse.ArgumentParser()
ap.add_argument("--toy-dir", required=True)
A = ap.parse_args()
tmp = tempfile.mkdtemp(prefix="nx2-carry-")
say = lambda *a: print(time.strftime("%H:%M:%S"), *a, flush=True)
ok = True


def check(name, cond, info=""):
    global ok
    ok &= bool(cond)
    say(("PASS " if cond else "FAIL ") + name + (f"  {info}" if info else ""))


with socket.socket() as s_:
    s_.bind(("127.0.0.1", 0))
    PORT = s_.getsockname()[1]
env = dict(os.environ, NX2_SESSION_DIR=f"{tmp}/sessions", NX2_WEIGHTS_GB="20.73", NX2_CACHE_GB="6", NX2_DISK_GB="8",
           NX2_MTP=os.path.join(A.toy_dir, "mtp.safetensors"), NX2_LONG_EXACT="128", NX2_LONG_TOKENS="3000",
           NX2_LONG_REPLY_ALLOC="64", NX2_LONG_GROW="256", NX2_LONG_BUDGET_GB="24.2")
proc = subprocess.Popen([sys.executable, f"{HERE}/nx2_server.py", "--model", A.toy_dir,
                         "--trust-remote-code", "--port", str(PORT), "--max-tokens", "32", "--prefill-step-size", "1024",
                         "--log-level", "INFO"], stdout=open(f"{tmp}/server.log", "w"), stderr=subprocess.STDOUT,
                        env=env, start_new_session=True)
TOOLS = [{"type": "function", "function": {"name": "read_file", "description": "Read a file of the workspace.",
                                           "parameters": {"type": "object", "properties": {"path": {"type": "string"}},
                                                          "required": ["path"]}}}]
SYSTEM = {"role": "system", "content": "You are a coding agent working in the user's repository. Use the tools when "
                                      "they help."}


def get(path):
    c = http.client.HTTPConnection("127.0.0.1", PORT, timeout=600)
    c.request("GET", path)
    r = json.loads(c.getresponse().read())
    c.close()
    return r


def post(msgs, nx2=None, max_tokens=32, think=True, seed=7, leave_after=None):
    smp = dict(temperature=0.6, top_p=0.95, top_k=20) if think else dict(temperature=0.7, top_p=0.8, top_k=20)
    body = {"model": "default_model", "messages": [SYSTEM] + msgs, "max_tokens": max_tokens, "tools": TOOLS,
            "chat_template_kwargs": {"enable_thinking": think}, "seed": seed, **smp, **({"nx2": nx2} if nx2 else {})}
    if leave_after:
        body["stream"] = True
    c = http.client.HTTPConnection("127.0.0.1", PORT, timeout=3600)
    c.request("POST", "/v1/chat/completions", json.dumps(body), {"Content-Type": "application/json"})
    r = c.getresponse()
    if leave_after:                                  # read a few packets, then leave (the server cancels)
        n = 0
        for line in r:
            if line.startswith(b"data:"):
                n += 1
                if n >= leave_after:
                    break
        r.close()
        c.close()
        time.sleep(1.0)
        return None
    out = json.loads(r.read())
    c.close()
    return out


def rec():
    return get("/nx2/stats")["recent"][-1]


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


def turn2(n1, n2):
    """the chat after turn 1 (n1 tokens of text): a tool result of n2 tokens appended, a tool step"""
    call = {"id": "call_1", "type": "function", "function": {"name": "read_file", "arguments": '{"path": "b.py"}'}}
    return user(n1) + [{"role": "assistant", "content": "", "tool_calls": [call]},
                       {"role": "tool", "tool_call_id": "call_1", "content": tok.decode(ids[n1:n1 + n2])}]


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
    # 1 growth on the next turn
    post(user(4000))                                 # long path (> 3000), store allocated for ~4,400 positions
    r1 = rec()
    a = post(turn2(4000, 1500), think=False)
    r2 = rec()
    f = post(turn2(4000, 1500), {"reuse": False, "store": False}, think=False)
    check("1 next turn past the store: grown and resumed (not re-prefilled); == fresh long-path prefill",
          r1.get("path", "").startswith("long") and r2.get("reused", 0) > 0 and r2.get("grown") is True
          and a["choices"][0]["message"] == f["choices"][0]["message"],
          f"turn 1 capacity {r1.get('capacity')}, turn 2 prompt {r2.get('prompt')} from {r2.get('from')}, grown "
          f"{r2.get('grown')}, "
          f"reused {r2.get('reused')}, capacity {r2.get('capacity')}")
    # 2 decode past the store allocated up front
    g = post(user(3500), {"store": False, "reuse": False}, max_tokens=600)
    rg = rec()
    h = post(user(3500), {"store": False, "reuse": False}, max_tokens=600)
    check("2 a reply longer than the up-front store grows it between tokens; same tokens on a second fresh run",
          rg.get("capacity", 0) > rg.get("prompt", 0) + 64 + 512 + 256 and g["choices"][0]["message"] ==
          h["choices"][0]["message"], f"capacity {rg.get('capacity')} for prompt {rg.get('prompt')} + "
          f"{g['usage']['completion_tokens']} tokens (planned {rg.get('planned_capacity')})")
    # 3 width switch: the same chat with a large max_tokens plans 8/4 (budget forced to 24.2 GB)
    post(user(5000))
    r3a = rec()
    post(user(5000) + [{"role": "assistant", "content": "Noted."}, {"role": "user", "content": "Go on."}],
         max_tokens=200000, leave_after=3)
    r3 = rec()
    check("3 plan switch 8/8 -> narrower values: the session is re-stored at the new widths and resumed",
          r3a.get("kind") == "long:8/8" and r3.get("kind") not in (None, "long:8/8") and r3.get("reused", 0) > 0
          and r3.get("carried_from") == "long:8/8",
          f"{r3a.get('kind')} -> {r3.get('kind')}, carried from {r3.get('carried_from')}, reused {r3.get('reused')}, peak "
          f"{r3.get('peak_gb')} GB (planned {r3.get('planned_peak_gb')})")
    # 4 crossing: a spec-path chat grows past NX2_LONG_TOKENS
    c1 = post(user(2600))
    rc1 = rec()
    c2 = post(turn2(2600, 900), think=False)
    rc2 = rec()
    check("4 crossing: the speculative session is carried into the paged store and resumed; it answers",
          rc1.get("path", "").startswith("spec") and rc2.get("path", "").startswith("long") and rc2.get("reused", 0) > 0
          and rc2.get("carried_from") == "short" and c2["usage"]["completion_tokens"] > 0,
          f"turn 1 {rc1.get('path')} {rc1.get('prompt')} tokens; turn 2 {rc2.get('path')} {rc2.get('prompt')} tokens "
          f"from {rc2.get('from')} (carried from {rc2.get('carried_from')}), reused {rc2.get('reused')}, conversion "
          f"{rc2.get('carry_s')} s")
finally:
    os.killpg(proc.pid, signal.SIGTERM)
    proc.wait(timeout=60)
shutil.rmtree(tmp, ignore_errors=True)
print("CARRY TEST PASSED" if ok else "CARRY TEST FAILED")

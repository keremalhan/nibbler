"""Privacy of the session store on disk (no model): owner-only modes, Time Machine exclusion, age limit.
 1. a new store creates PRIVATE_ROOT and the session dir 0700; every session file is 0600; no temporary files remain
 2. pre-existing directories and files with wider modes are narrowed at start; leftovers of interrupted writes go
 3. a session dir outside PRIVATE_ROOT is made 0700 (its parents are not touched)
 4. age limit at start, judged by last use with faked mtimes: the old session is deleted, a younger one is still reused;
    ttl 0 keeps everything
 5. age limit on every save, before every lookup (RAM and SSD) and by the periodic sweeper
The SIGTERM save (server) is checked by test_extras.py (files 0600, dir 0700, the chat continues from them).
  python nibbler/serve/test_privacy.py
"""
import os, shutil, subprocess, sys, tempfile, time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "mtp"))
import mlx.core as mx  # noqa: E402
import sessions as SS  # noqa: E402

H = 3600.0
tmp = tempfile.mkdtemp(prefix="nx2-privacy-")
ident = {"format": SS.FORMAT, "test": "privacy"}
logs = []
log = logs.append
ok = True
mode = lambda p: os.stat(p).st_mode & 0o777


def check(name, cond, info=""):
    global ok
    ok &= bool(cond)
    print(("PASS " if cond else "FAIL ") + name + (f"  {info}" if info else ""), flush=True)


def fake_session(tokens, step=16):
    """a session with the speculative decoder's structure (tiny arrays), snapshots every `step` tokens"""
    cap = len(tokens) + 32
    r = lambda *s: mx.random.normal(s).astype(mx.bfloat16)
    snaps = [{"pos": p, "h": r(1, 1, 16), "conv": [r(1, 3, 12) for _ in range(2)],
              "S": [mx.random.normal((1, 4, 8, 8)) for _ in range(2)]} for p in range(step, len(tokens), step)][-2:]
    return {"tokens": list(tokens), "snaps": snaps, "cap": cap, "step": step,
            "kv": [(r(1, 2, cap, 8), r(1, 2, cap, 8)) for _ in range(2)], "mkv": (r(1, 2, cap, 8), r(1, 2, cap, 8))}


def store(d, ttl_h=24.0, ram=0, sweep_s=0.0):
    return SS.SessionStore(ident, ram, d, 1 << 30, log=log, ttl_s=ttl_h * H, sweep_s=sweep_s)


A = list(range(100, 180))              # two chats
B = list(range(500, 580))
try:
    # ------------------------------------------------------------------ 1. new directories, new files
    SS.PRIVATE_ROOT = f"{tmp}/home/.cache/nibbler"
    d1 = f"{SS.PRIVATE_ROOT}/sessions"
    s1 = store(d1)
    s1.put(fake_session(A))
    s1.put(fake_session(B))                # RAM budget 0: both written to the SSD now
    files = sorted(os.listdir(d1))
    check("new store: PRIVATE_ROOT and the session dir 0700, every file 0600, no temporary files",
          mode(SS.PRIVATE_ROOT) == 0o700 and mode(d1) == 0o700 and len(files) == 6
          and all(mode(os.path.join(d1, f)) == 0o600 for f in files) and not any(".tmp" in f for f in files),
          f"root {oct(mode(SS.PRIVATE_ROOT))}, dir {oct(mode(d1))}, files {sorted({oct(mode(os.path.join(d1, f))) for f in files})}")
    if s1.tm_thread is not None:
        s1.tm_thread.join(30)
    try:
        r = subprocess.run(["tmutil", "isexcluded", SS.PRIVATE_ROOT], capture_output=True, text=True, timeout=30)
        tm = r.stdout.strip()
    except Exception as e:
        tm = f"tmutil unavailable ({e!r})"
    print(f"info Time Machine: {tm}")
    check("Time Machine exclusion applied to PRIVATE_ROOT (best effort)", "[Excluded]" in tm or "unavailable" in tm, tm)
    s1.close()
    # ------------------------------------------------------------------ 2. pre-existing wide modes, leftovers
    root2 = f"{tmp}/home2/.cache/nibbler"
    d2 = f"{root2}/sessions"
    os.makedirs(d2)
    os.chmod(root2, 0o755)
    os.chmod(d2, 0o777)
    for f in files:
        shutil.copy2(os.path.join(d1, f), os.path.join(d2, f))
        os.chmod(os.path.join(d2, f), 0o644)
    with open(os.path.join(d2, "0123456789abcdef.json.tmp"), "w") as f:
        f.write("{")
    os.chmod(os.path.join(d2, "0123456789abcdef.json.tmp"), 0o644)
    SS.PRIVATE_ROOT = root2
    s2 = store(d2)
    files2 = sorted(os.listdir(d2))
    check("pre-existing: dirs narrowed to 0700, files to 0600, interrupted-write leftovers deleted, sessions kept",
          mode(root2) == 0o700 and mode(d2) == 0o700 and all(mode(os.path.join(d2, f)) == 0o600 for f in files2)
          and not any(".tmp" in f for f in files2) and len(s2.disk) == 2,
          f"root {oct(mode(root2))}, dir {oct(mode(d2))}, {len(files2)} files, {len(s2.disk)} sessions")
    s2.close()
    # ------------------------------------------------------------------ 3. a session dir outside PRIVATE_ROOT
    d3 = f"{tmp}/custom/a/sessions"
    os.makedirs(f"{tmp}/custom/a")
    os.chmod(f"{tmp}/custom/a", 0o755)
    s3 = store(d3)
    s3.put(fake_session(A))
    check("custom session dir: 0700 itself, files 0600, its parent left as it was",
          mode(d3) == 0o700 and all(mode(os.path.join(d3, f)) == 0o600 for f in os.listdir(d3))
          and mode(f"{tmp}/custom/a") == 0o755, f"dir {oct(mode(d3))}, parent {oct(mode(f'{tmp}/custom/a'))}")
    s3.close()
    # ------------------------------------------------------------------ 4. age limit at start (faked mtimes)
    now = time.time()
    sid_a = next(d["id"] for d in s2.disk if d["tokens"][0] == A[0])
    sid_b = next(d["id"] for d in s2.disk if d["tokens"][0] == B[0])
    old = now - 25 * H
    for ext in (".safetensors", ".tokens.npy", ".json"):
        os.utime(os.path.join(d2, sid_a + ext), (old, old))
    s0 = store(d2, ttl_h=0)
    check("ttl 0: an old session is kept", len(s0.disk) == 2, f"{len(s0.disk)} sessions")
    s0.close()
    s4 = store(d2, ttl_h=24)
    gone = not any(f.startswith(sid_a) for f in os.listdir(d2))
    sess_b, reused_b, where_b = s4.take(B + [1, 2, 3], 16)
    sess_a, reused_a, _ = s4.take(A + [1, 2, 3], 16)
    check("age limit at start: the session last used 25 h ago is deleted (files too); the younger one is reused",
          gone and sess_a is None and sess_b is not None and reused_b > 0 and where_b == "disk"
          and s4.stats["expired"] == 1, f"expired {s4.stats['expired']}, reused {reused_b} tokens from {where_b}")
    s4.close()
    # ------------------------------------------------------------------ 5. on save, before a lookup, by the sweeper
    d5 = f"{tmp}/home/.cache/nibbler/s5"
    SS.PRIVATE_ROOT = f"{tmp}/home/.cache/nibbler"
    s5 = store(d5)
    s5.put(fake_session(A))
    sid_old = s5.disk[0]["id"]
    s5.disk[0]["used"] = now - 25 * H              # as if last used 25 h ago
    s5.put(fake_session(B))                         # a save
    check("age limit on every save: the expired session (and its files) is deleted when another is saved",
          len(s5.disk) == 1 and s5.disk[0]["tokens"][0] == B[0]
          and not any(f.startswith(sid_old) for f in os.listdir(d5)), f"{len(s5.disk)} sessions on the SSD")
    s5.disk[0]["used"] = now - 25 * H
    got = s5.take(B + [1, 2, 3], 16)[0]
    check("age limit before every lookup: an expired session is never reused", got is None and not s5.disk)
    s5.close()
    s6 = store(f"{tmp}/home/.cache/nibbler/s6", ram=1 << 30)
    s6.put(fake_session(A))                         # stays in RAM
    s6.ram[0]["used"] = now - 25 * H
    got = s6.take(A + [1, 2, 3], 16)[0]
    check("age limit in RAM: an expired RAM session is dropped, not reused", got is None and not s6.ram)
    s6.close()
    s7 = store(f"{tmp}/home/.cache/nibbler/s7", sweep_s=0.2)
    s7.put(fake_session(A))
    s7.put(fake_session(B))
    s7.disk[0]["used"] = now - 25 * H
    time.sleep(1.0)
    check("periodic sweep (every 0.2 s here, hourly in the server) deletes an expired session on its own",
          len(s7.disk) == 1 and s7.stats["expired"] == 1, f"{len(s7.disk)} left, expired {s7.stats['expired']}")
    s7.close()
finally:
    shutil.rmtree(tmp, ignore_errors=True)
print("PRIVACY TEST PASSED" if ok else "PRIVACY TEST FAILED")

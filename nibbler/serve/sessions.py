"""Chat caches of the speculative decoder, kept across requests: RAM first, then the SSD.

A stored session is the reusable part of one conversation's cache (spec_engine.compact_session): the prompt tokens up
to its last snapshot, the attention K/V and the MTP cache of those tokens, and the delta-rule snapshots (fp32 states
+ conv tails + the hidden state before each snapshot). Matching is by token prefix: a request can resume from the
largest snapshot position inside its common prefix with a stored session, so different chats that share the same
system prompt and tools also share that part.

  take(prompt_body)  -> the session with the largest usable snapshot (moved out of the store; loaded from SSD if needed)
  put(session)       -> stored as the most recent; RAM above the budget is moved to SSD (oldest first); the SSD
                        directory is capped too (oldest files deleted)

Files: <dir>/<id>.safetensors (all arrays) + <id>.tokens.npy + <id>.json (kind, positions, sizes, model identity). A
file is used only if its identity (model files' hashes, prefill step, MLX / mlx-lm versions, format) matches this server.

Privacy (chats can be confidential): the session directory, and ~/.cache/nibbler when it lies inside it, are owner
only (0700; wider modes are narrowed at start); every file is created owner read/write (0600) before any byte is
written (no group- or world-readable window), and leftovers of interrupted writes are deleted. The directory is kept
out of Time Machine (tmutil addexclusion, best effort, at every start). Age limit (ttl_s; the server's
NX2_SESSION_TTL_H, default 24 h, 0 = none): sessions not used for longer are deleted, RAM and SSD, at start, on every
save, before every lookup and hourly. Last use = the time the session was last returned to the store; the files'
mtimes are set to it, and the older of mtime and the recorded time counts.

Kinds: "short" (the speculative decoder's sessions, built in) and any kind registered with a codec (the server registers
"long": the paged sparse cache). A request only takes sessions of its own kind; RAM and SSD budgets are shared.
A codec has nbytes(sess), compact(sess) -> sess or None, arrays(sess) -> (dict of arrays, meta), restore(arrays, meta,
tokens) -> sess.
"""
import hashlib, json, os, subprocess, threading, time, uuid

import mlx.core as mx
import numpy as np

FORMAT = "nibbler-spec-session/2"        # 2: long sessions keyed by store width (long8/4/3)
PRIVATE_ROOT = os.path.expanduser("~/.cache/nibbler")    # made owner-only too when the session dir is inside it
DIR_MODE, FILE_MODE = 0o700, 0o600


def _private_dir(path: str) -> bool:
    """path as an owner-only directory (0700): created, or narrowed if its mode is wider. True if it was created."""
    created = not os.path.isdir(path)
    os.makedirs(path, mode=DIR_MODE, exist_ok=True)
    if os.stat(path).st_mode & 0o777 != DIR_MODE:
        os.chmod(path, DIR_MODE)
    return created


def _open_private(path: str):
    """path opened for writing (created or truncated) with mode 0600 set before any byte is written; never follows a
    symlink"""
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_TRUNC | getattr(os, "O_NOFOLLOW", 0), FILE_MODE)
    try:
        os.fchmod(fd, FILE_MODE)              # O_CREAT's mode only applies when the file is new
        return os.fdopen(fd, "wb")
    except BaseException:
        os.close(fd)
        raise


def _tm_exclude(path: str, log):
    """keep path out of Time Machine backups (best effort, macOS; a background thread, start does not wait)"""
    def run():
        try:
            r = subprocess.run(["tmutil", "addexclusion", path], capture_output=True, text=True, timeout=30)
            if r.returncode != 0:
                log(f"[sessions] tmutil addexclusion {path}: {r.stderr.strip() or r.returncode}")
        except Exception as e:
            log(f"[sessions] Time Machine exclusion not applied to {path}: {e!r}")
    t = threading.Thread(target=run, daemon=True, name="nx2-tm-exclude")
    t.start()
    return t


def model_identity(model_path: str, extra: dict) -> dict:
    out = {"format": FORMAT, "mlx": mx.__version__, **extra}
    try:
        import mlx_lm
        out["mlx_lm"] = mlx_lm.__version__
    except Exception:
        pass
    mp = os.path.realpath(os.path.expanduser(model_path))
    out["model"] = mp
    for f in ("config.json", "model.safetensors.index.json", "tokenizer.json"):
        fp = os.path.join(mp, f)
        if os.path.exists(fp):
            out[f] = hashlib.sha256(open(fp, "rb").read()).hexdigest()[:16]
    return out


def _nbytes(sess):
    from spec_engine import session_nbytes
    return session_nbytes(sess)


def usable(tokens, snap_pos, body) -> int:
    """largest snapshot position inside the common prefix of `tokens` and `body`"""
    a = np.asarray(tokens, dtype=np.int64)
    b = np.asarray(body, dtype=np.int64)
    n = min(len(a), len(b))
    diff = np.nonzero(a[:n] != b[:n])[0]
    c = int(diff[0]) if len(diff) else n
    best = 0
    for p in snap_pos:
        if p <= c and p > best:
            best = p
    return best


class ShortCodec:
    """the speculative decoder's sessions (spec_engine.compact_session)"""

    def nbytes(self, sess):
        return _nbytes(sess)

    def compact(self, sess):
        from spec_engine import compact_session
        return compact_session(sess)

    def arrays(self, sess):
        arrays = {}
        for j, (K, V) in enumerate(sess["kv"]):
            arrays[f"k{j}"], arrays[f"v{j}"] = K, V
        arrays["mk"], arrays["mv"] = sess["mkv"]
        pos = []
        for i, sp in enumerate(sess["snaps"]):
            pos.append(sp["pos"])
            if sp.get("h") is not None:                  # None: a reply snapshot (sampled requests)
                arrays[f"s{i}.h"] = sp["h"]
            for j, (c, S) in enumerate(zip(sp["conv"], sp["S"])):
                arrays[f"s{i}.c{j}"], arrays[f"s{i}.S{j}"] = c, S
        meta = {"pos": pos, "step": sess["step"], "n_kv": len(sess["kv"]),
                "n_gdn": len(sess["snaps"][0]["conv"]) if sess["snaps"] else 0, "taint": sess.get("taint")}
        return arrays, meta

    def restore(self, A, meta, tokens):
        from spec_engine import retained_snapshots
        kept = retained_snapshots([{"pos": p, "index": i} for i, p in enumerate(meta["pos"])], meta["step"],
                                  keep_grid=int(os.environ.get("NX2_SNAPSHOTS", "2")))
        indexes = {sp["index"] for sp in kept}
        # Old disk caches can contain dozens of exact snapshots. Drop their arrays before materialization/reuse.
        for key in list(A):
            if key.startswith("s") and "." in key and key[1:key.index(".")].isdigit():
                if int(key[1:key.index(".")]) not in indexes:
                    del A[key]
        kv = [(A[f"k{j}"], A[f"v{j}"]) for j in range(meta["n_kv"])]
        snaps = []
        for chosen in kept:
            i, p = chosen["index"], chosen["pos"]
            snaps.append({"pos": p, "h": A.get(f"s{i}.h"), "conv": [A[f"s{i}.c{j}"] for j in range(meta["n_gdn"])],
                          "S": [A[f"s{i}.S{j}"] for j in range(meta["n_gdn"])]})
        sess = {"tokens": tokens, "snaps": snaps, "cap": max(meta["pos"]), "step": meta["step"], "kv": kv,
                "mkv": (A["mk"], A["mv"]), "taint": meta.get("taint")}
        mx.eval(sess["kv"], sess["mkv"], [[a for a in (sp["h"],) if a is not None] + [sp["conv"], sp["S"]]
                                          for sp in snaps])
        return sess


class SessionStore:
    def __init__(self, identity: dict, ram_bytes: int, disk_dir: str, disk_bytes: int, log=print, codecs=None,
                 ttl_s: float = 0.0, sweep_s: float = 3600.0):
        """ttl_s > 0: sessions unused for longer are deleted (at start, on every save, before every lookup and every
        sweep_s seconds by a daemon thread); 0: kept until the RAM / SSD budgets push them out"""
        self.identity, self.ram_bytes, self.disk_bytes = identity, ram_bytes, disk_bytes
        self.codecs = {"short": ShortCodec(), **(codecs or {})}
        self.dir = os.path.abspath(os.path.expanduser(disk_dir))
        self.log = log
        self.ttl_s = float(ttl_s)
        self.ram = []            # [{"session", "kind", "nbytes", "used"}], most recent last
        self.disk = []           # [{"id", "kind", "tokens" (np), "pos", "nbytes", "used", "step"}]
        self.lock = threading.Lock()
        self.stats = {"saved": 0, "loaded": 0, "deleted": 0, "expired": 0, "load_s": 0.0, "save_s": 0.0}
        self._stop = threading.Event()
        self.tm_thread = None
        if self.disk_bytes > 0:
            self._prepare_dir()
            self._index_disk()
        self.expire()
        if self.ttl_s > 0 and sweep_s > 0:
            threading.Thread(target=self._sweep, args=(sweep_s,), daemon=True, name="nx2-session-ttl").start()

    def close(self):
        """stop the age-limit sweeper (tests)"""
        self._stop.set()

    def _sweep(self, every: float):
        while not self._stop.wait(every):
            try:
                self.expire()
            except Exception as e:
                self.log(f"[sessions] age-limit sweep failed: {e!r}")

    def _prepare_dir(self):
        """owner-only directories: PRIVATE_ROOT and every level down to the session dir when it is inside it, else
        the session dir; the outermost of them excluded from Time Machine"""
        root = os.path.abspath(PRIVATE_ROOT)
        if self.dir == root or self.dir.startswith(root + os.sep):
            chain, p = [root], root
            for part in os.path.relpath(self.dir, root).split(os.sep):
                if part != ".":
                    p = os.path.join(p, part)
                    chain.append(p)
        else:
            chain = [self.dir]
        for p in chain:
            _private_dir(p)
        self.tm_thread = _tm_exclude(chain[0], self.log)

    def expire(self, now: float = None) -> int:
        """delete the sessions (RAM and SSD) not used for ttl_s seconds; how many"""
        if self.ttl_s <= 0:
            return 0
        with self.lock:
            return self._expire_locked(now)

    def _expire_locked(self, now: float = None) -> int:
        if self.ttl_s <= 0:
            return 0
        old = (time.time() if now is None else now) - self.ttl_s
        n_ram = len(self.ram)
        self.ram = [e for e in self.ram if e["used"] >= old]
        n_ram -= len(self.ram)
        gone = [d for d in self.disk if d["used"] < old]
        self.disk = [d for d in self.disk if d["used"] >= old]
        for d in gone:
            self._delete(d["id"], count=False)
        n = n_ram + len(gone)
        if n:
            self.stats["expired"] += n
            self.log(f"[sessions] {n} sessions unused for over {self.ttl_s / 3600:g} h deleted "
                     f"({n_ram} in RAM, {len(gone)} on the SSD)")
        return n

    # ------------------------------------------------------------------ disk
    def _index_disk(self):
        for f in sorted(os.listdir(self.dir)):
            fp = os.path.join(self.dir, f)
            if ".tmp" in f:                              # an interrupted write: never used, removed
                try:
                    os.remove(fp)
                except OSError:
                    pass
                continue
            try:
                if os.path.isfile(fp) and not os.path.islink(fp) and os.stat(fp).st_mode & 0o077:
                    os.chmod(fp, FILE_MODE)              # files written before the store was owner-only
            except OSError:
                pass
        for f in sorted(os.listdir(self.dir)):
            if not f.endswith(".json"):
                continue
            sid = f[:-5]
            try:
                fp = os.path.join(self.dir, f)
                with open(fp) as fh:
                    meta = json.load(fh)
                if meta.get("identity") != self.identity or not os.path.exists(self._st(sid)):
                    self._delete(sid)
                    continue
                toks = np.load(self._tok(sid))
                kind = meta.get("kind", "short")
                if self.codec(kind) is None:
                    continue                                     # another server's kind: left alone
                used = min(float(meta.get("used", float("inf"))), os.path.getmtime(fp))   # the older one counts
                self.disk.append({"id": sid, "kind": kind, "tokens": toks, "pos": meta["pos"],
                                  "nbytes": meta["nbytes"], "used": used, "step": meta.get("step"),
                                  "taint": meta.get("taint")})
            except Exception as e:                       # unreadable leftovers are removed, never trusted
                self.log(f"[sessions] dropping {sid}: {e}")
                self._delete(sid)
        self.disk.sort(key=lambda d: d["used"])

    def _st(self, sid):
        return os.path.join(self.dir, sid + ".safetensors")

    def _tok(self, sid):
        return os.path.join(self.dir, sid + ".tokens.npy")

    def _delete(self, sid, count=True):
        for p in (self._st(sid), self._tok(sid), os.path.join(self.dir, sid + ".json")):
            try:
                os.remove(p)
            except OSError:
                pass
        if count:
            self.stats["deleted"] += 1

    def codec(self, kind: str):
        """the codec of a kind ("long:8/4" falls back to the codec registered for "long")"""
        return self.codecs.get(kind) or self.codecs.get(kind.split(":")[0])

    def save(self, sess, used: float, kind: str = "short") -> dict:
        t0 = time.perf_counter()
        sid = uuid.uuid4().hex[:16]
        arrays, meta = self.codec(kind).arrays(sess)
        tmp = self._st(sid) + ".tmp.safetensors"
        with _open_private(tmp) as f:                    # 0600 from the first byte
            mx.save_safetensors(f, arrays)
        os.replace(tmp, self._st(sid))
        toks = np.asarray(sess["tokens"], dtype=np.int32)
        with _open_private(self._tok(sid)) as f:
            np.save(f, toks)
        nbytes = os.path.getsize(self._st(sid)) + toks.nbytes
        meta = {**meta, "identity": self.identity, "kind": kind, "nbytes": nbytes, "used": used}
        jtmp, jpath = os.path.join(self.dir, sid + ".json.tmp"), os.path.join(self.dir, sid + ".json")
        with _open_private(jtmp) as f:
            f.write(json.dumps(meta).encode())
        os.replace(jtmp, jpath)
        for p in (self._st(sid), self._tok(sid), jpath):  # mtime = last use (the age limit; ls shows it)
            os.utime(p, (used, used))
        self.stats["saved"] += 1
        self.stats["save_s"] += time.perf_counter() - t0
        return {"id": sid, "kind": kind, "tokens": toks, "pos": meta["pos"], "nbytes": nbytes, "used": used,
                "step": meta.get("step"), "taint": meta.get("taint")}

    def load(self, entry) -> dict:
        t0 = time.perf_counter()
        sid = entry["id"]
        with open(os.path.join(self.dir, sid + ".json")) as fh:
            meta = json.load(fh)
        sess = self.codec(entry["kind"]).restore(mx.load(self._st(sid)), meta, [int(t) for t in entry["tokens"]])
        self.stats["loaded"] += 1
        self.stats["load_s"] += time.perf_counter() - t0
        return sess

    def _cap_disk(self):
        total = sum(d["nbytes"] for d in self.disk)
        while self.disk and total > self.disk_bytes:
            d = self.disk.pop(0)
            total -= d["nbytes"]
            self._delete(d["id"])

    # ------------------------------------------------------------------ API
    def take(self, body, step: int, kind: str = "short", exact_ok: bool = True, evict_others: bool = False):
        """move the best session of this kind for prompt body tokens out of the store (None if nothing reusable).
        exact_ok False (greedy requests): only grid snapshots at or below a session's taint point count.
        evict_others: move other RAM sessions out before a disk cache is restored (long-path memory admission)."""
        ok = lambda p, taint: exact_ok or (p % step == 0 and (taint is None or p <= taint))
        with self.lock:
            self._expire_locked()                        # an expired session is never reused
            best, where, s_best = None, None, 0
            for e in self.ram:
                if e["kind"] != kind or e["session"]["step"] != step:
                    continue
                t = e["session"].get("taint")
                s = usable(e["session"]["tokens"], [sp["pos"] for sp in e["session"]["snaps"] if ok(sp["pos"], t)],
                           body)
                if s > s_best:
                    best, where, s_best = e, "ram", s
            for d in self.disk:
                if d["kind"] != kind or d.get("step") not in (None, step):
                    continue
                s = usable(d["tokens"], [p for p in d["pos"] if ok(p, d.get("taint"))], body)
                if s > s_best:
                    best, where, s_best = d, "disk", s
            if best is None:
                return None, 0, None
            if where == "ram":
                self.ram.remove(best)
                return best["session"], s_best, "ram"
            self.disk.remove(best)
        if evict_others:
            self.evict_all()                 # free other chats before allocating the restored cache
        try:
            sess = self.load(best)
        except Exception as e:
            self.log(f"[sessions] could not load {best['id']}: {e}")
            sess = None
        self._delete(best["id"], count=False)      # it is in RAM now; put() decides where it goes next
        return sess, (s_best if sess else 0), "disk"

    def take_carry(self, body, grid: int, accept, pos_ok=None, evict_others: bool = False):
        """for carrying a chat over to another cache type or width (a plan change): the best session of any kind
        accept(kind) allows, resumable at a snapshot inside the common prefix with body tokens that is a chunk
        boundary of the new plan (pos_ok(pos); default: on `grid`, pos % grid == 0) -> (session, resume position,
        "ram" / "disk", kind), moved out of the store; (None, 0, None, None)"""
        ok = pos_ok or (lambda p: p % grid == 0)
        with self.lock:
            self._expire_locked()
            best, where, s_best = None, None, 0
            for e in self.ram:
                if not accept(e["kind"]):
                    continue
                s = usable(e["session"]["tokens"], [sp["pos"] for sp in e["session"]["snaps"] if ok(sp["pos"])], body)
                if s > s_best:
                    best, where, s_best = e, "ram", s
            for d in self.disk:
                if not accept(d["kind"]):
                    continue
                s = usable(d["tokens"], [p for p in d["pos"] if ok(p)], body)
                if s > s_best:
                    best, where, s_best = d, "disk", s
            if best is None:
                return None, 0, None, None
            if where == "ram":
                self.ram.remove(best)
                return best["session"], s_best, "ram", best["kind"]
            self.disk.remove(best)
        if evict_others:
            self.evict_all()                 # free other chats before allocating the restored cache
        try:
            sess = self.load(best)
        except Exception as e:
            self.log(f"[sessions] could not load {best['id']}: {e}")
            sess = None
        self._delete(best["id"], count=False)
        return sess, (s_best if sess else 0), "disk", best["kind"]

    def put(self, sess, kind: str = "short"):
        codec = self.codec(kind)
        sess = codec.compact(sess)
        if sess is None:
            return
        with self.lock:
            self.ram.append({"session": sess, "kind": kind, "nbytes": codec.nbytes(sess), "used": time.time()})
            self._enforce_ram()

    def evict_all(self):
        """move every RAM session to the SSD (tests: SSD round trip)"""
        with self.lock:
            saved_budget = self.ram_bytes
            self.ram_bytes = 0
            self._enforce_ram()
            self.ram_bytes = saved_budget

    def _enforce_ram(self):
        while self.ram and sum(e["nbytes"] for e in self.ram) > self.ram_bytes:
            e = self.ram.pop(0)
            if self.disk_bytes > 0 and e["nbytes"] <= self.disk_bytes:
                try:
                    self.disk.append(self.save(e["session"], e["used"], e["kind"]))
                    self._cap_disk()
                    self._expire_locked()
                except Exception as ex:
                    self.log(f"[sessions] save failed: {ex}")
        mx.clear_cache()

    def summary(self) -> dict:
        kinds = sorted({e["kind"] for e in self.ram} | {d["kind"] for d in self.disk})
        return {"ram_sessions": len(self.ram), "ram_snapshots": sum(len(e["session"].get("snaps", [])) for e in self.ram), "ram_bytes": sum(e["nbytes"] for e in self.ram),
                "disk_sessions": len(self.disk), "disk_bytes": sum(d["nbytes"] for d in self.disk),
                "kinds": {k: [sum(e["kind"] == k for e in self.ram), sum(d["kind"] == k for d in self.disk)]
                          for k in kinds}, **self.stats}

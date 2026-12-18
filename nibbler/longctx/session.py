"""Save / restore one chat's full model state on the SSD, to resume without re-prefill.

A session is a directory:
  session.json          format, per-layer layout, offsets, policy, caller metadata
  tokens.safetensors    token ids fed so far + logits of the last fed position (the next token is sampled as live)
  layer_XX.safetensors  Gated DeltaNet layer: conv state + recurrent state (exact arrays)
                        global layer: K and V of tokens [0, offset) as stored (bf16, or packed + scales + biases)
                        and the page summaries
Files are written and read one layer at a time, so the transient memory is one layer (<= 0.6 GB at 1M tokens, 4-bit).
The restored cache has capacity offset + reserve tokens."""
import json
import os
import shutil
import time

import mlx.core as mx
from mlx_lm.models.cache import ArraysCache

from paged_cache import PagedKVCache, SparsePolicy

FORMAT = "nibbler-longctx-session/1"


def manifest(model_path: str) -> dict:
    """identity of the model a session belongs to (06b: a weight change invalidates every stored chat): sha256 of
    config.json, the weight index and the tokenizer, plus the weight files' total size"""
    import hashlib
    out = {"model": os.path.realpath(model_path)}
    for f in ("config.json", "model.safetensors.index.json", "tokenizer.json"):
        fp = os.path.join(model_path, f)
        if os.path.exists(fp):
            out[f] = hashlib.sha256(open(fp, "rb").read()).hexdigest()[:16]
    out["weight_bytes"] = sum(os.path.getsize(os.path.join(model_path, f)) for f in os.listdir(model_path)
                              if f.endswith(".safetensors"))
    return out


def _contig(a):
    return mx.contiguous(a)


def save_state(path: str, cache, tokens, last_logits: mx.array, meta: dict = None, model_path: str = None) -> dict:
    t0 = time.perf_counter()
    tmp = path.rstrip("/") + ".tmp"
    if os.path.exists(tmp):
        shutil.rmtree(tmp)
    os.makedirs(tmp)
    info = {"format": FORMAT, "layers": [], "meta": meta or {}}
    if model_path:
        info["manifest"] = manifest(model_path)
    for i, c in enumerate(cache):
        arrays = {}
        if isinstance(c, ArraysCache):
            info["layers"].append({"type": "gdn", "n": len(c.cache)})
            for j, a in enumerate(c.cache):
                if a is not None:
                    arrays[f"s{j}"] = a
        elif isinstance(c, PagedKVCache):
            n = c.offset
            ex = getattr(c, "exact", 0)
            info["layers"].append({"type": "kv", "offset": n, "page": c.page, "bits": c.bits,
                                   "group_size": c.group_size, "H": c.H, "D": c.D,
                                   "dtype": str(c.dtype).split(".")[-1] if c.dtype is not None else None,
                                   "exact": ex, "exact_slack": getattr(c, "exact_slack", 0),
                                   "xbase": getattr(c, "xbase", 0), "yarn": getattr(c, "yarn", None)})
            if c.k is not None:
                if c.bits is None:
                    arrays["k"], arrays["v"] = _contig(c.k[..., :n, :]), _contig(c.v[..., :n, :])
                else:
                    for nm, t in (("k", c.k), ("v", c.v)):
                        for j, part in enumerate(("q", "s", "b")):
                            arrays[nm + part] = _contig(t[j][..., :n, :])
                arrays["summ"] = _contig(c.summ[:, :, : n // c.page, :])
                if ex and c.sk is not None:
                    arrays["sk"], arrays["sv"] = c.sk, c.sv
                if ex and c.xk is not None:
                    arrays["xk"] = _contig(c.xk[..., : n - c.xbase, :])
                    arrays["xv"] = _contig(c.xv[..., : n - c.xbase, :])
        else:
            raise TypeError(f"layer {i}: unsupported cache {type(c).__name__}")
        if arrays:
            mx.eval(list(arrays.values()))
            mx.save_safetensors(f"{tmp}/layer_{i:02d}.safetensors", arrays)
        del arrays
    tok = {"tokens": mx.array(list(tokens), dtype=mx.int32), "last_logits": last_logits.reshape(-1)}
    mx.eval(list(tok.values()))
    mx.save_safetensors(f"{tmp}/tokens.safetensors", tok)
    with open(f"{tmp}/session.json", "w") as f:
        json.dump(info, f)
    if os.path.exists(path):
        shutil.rmtree(path)
    os.replace(tmp, path)
    size = sum(os.path.getsize(os.path.join(path, f)) for f in os.listdir(path))
    return {"seconds": time.perf_counter() - t0, "bytes": size}


def load_state(path: str, policy: SparsePolicy = None, reserve: int = 4096, model_path: str = None):
    """-> (cache list, tokens, last_logits, meta, stats). The policy object is shared by all KV layers.
    model_path: refuse a session saved for another model (manifest mismatch)."""
    t0 = time.perf_counter()
    with open(f"{path}/session.json") as f:
        info = json.load(f)
    if info.get("format") != FORMAT:
        raise ValueError(f"not a {FORMAT} session: {path}")
    if model_path and "manifest" in info:
        now = manifest(model_path)
        diff = [k for k in info["manifest"] if k != "model" and info["manifest"][k] != now.get(k)]
        if diff:
            raise ValueError(f"session {path} was saved for another model ({', '.join(diff)} differ)")
    policy = policy or SparsePolicy()
    cache = []
    for i, L in enumerate(info["layers"]):
        fn = f"{path}/layer_{i:02d}.safetensors"
        arrays = mx.load(fn) if os.path.exists(fn) else {}
        if L["type"] == "gdn":
            c = ArraysCache(size=L["n"])
            for j in range(L["n"]):
                if f"s{j}" in arrays:
                    c.cache[j] = arrays[f"s{j}"]
            mx.eval([a for a in c.cache if a is not None])
            cache.append(c)
            continue
        n = L["offset"]
        kw = {"exact": L["exact"], "exact_slack": L["exact_slack"]} if L.get("exact") else {}
        c = PagedKVCache(policy, i, page=L["page"], bits=L["bits"], group_size=L["group_size"], capacity=n + reserve,
                         yarn=L.get("yarn"), **kw)
        if arrays:
            c.H, c.D, c.dtype = L["H"], L["D"], getattr(mx, L["dtype"])
            c._ensure(n + reserve)
            if c.bits is None:
                c.k[..., :n, :] = arrays["k"]
                c.v[..., :n, :] = arrays["v"]
            else:
                for nm, t in (("k", c.k), ("v", c.v)):
                    for j, part in enumerate(("q", "s", "b")):
                        t[j][..., :n, :] = arrays[nm + part]
            np_ = n // c.page
            if np_:
                c.summ[:, :, :np_, :] = arrays["summ"]
            if "sk" in arrays:
                c.sk, c.sv = arrays["sk"], arrays["sv"]
            if "xk" in arrays:
                XC = c.exact + c.exact_slack
                c.xbase = L["xbase"]
                c.xk = mx.zeros((1, c.H, XC, c.D), c.dtype); c.xv = mx.zeros((1, c.H, XC, c.D), c.dtype)
                c.xk[..., : n - c.xbase, :] = arrays["xk"]; c.xv[..., : n - c.xbase, :] = arrays["xv"]
            c.offset = n
            mx.eval(c.state)
        del arrays
        cache.append(c)
    tok = mx.load(f"{path}/tokens.safetensors")
    tokens = tok["tokens"].tolist()
    last_logits = tok["last_logits"].reshape(1, -1)          # (1, vocab), as the live session had it
    mx.eval(last_logits)
    return cache, tokens, last_logits, info.get("meta", {}), {"seconds": time.perf_counter() - t0}

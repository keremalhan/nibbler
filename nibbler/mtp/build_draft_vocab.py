"""Frequency-ranked draft vocabulary for the MTP head (FR-Spec idea): the draft head only scores the N most frequent
tokens, so its output layer reads N rows instead of 248,320. Lossless: a draft outside the set is just never proposed.

Counts the tokens of the --inputs texts (JSON lines: a "text" field, or "instruction" / "context" / "response"),
writes draft_vocab_<N>.npy (int32 ids) for N in --sizes and prints the token coverage of each size on the --held
texts. CPU only.

  python nibbler/mtp/build_draft_vocab.py --inputs code.jsonl:40 chat.jsonl --held held_code.jsonl held_chat.jsonl

(PATH:MB reads the first MB megabytes of PATH.) The shipped draft_vocab_32768.npy was built from 40 MB of source
files from recently created, permissively licensed public GitHub repositories, Qwen3.6's own answers to chat prompts,
and databricks-dolly-15k (CC BY-SA 3.0). It is a sorted list of token ids and holds no text.
"""
import argparse, json, os
from collections import Counter
import numpy as np
from transformers import AutoTokenizer

HERE = os.path.dirname(os.path.abspath(__file__))
ap = argparse.ArgumentParser()
ap.add_argument("--sizes", type=int, nargs="+", default=[8192, 16384, 32768, 65536])
ap.add_argument("--inputs", nargs="+", required=True, help="JSON-lines files, PATH or PATH:MB")
ap.add_argument("--held", nargs="*", default=[], help="held-out JSON-lines files for the coverage report")
ap.add_argument("--out-dir", default=HERE)
A = ap.parse_args()
tok = AutoTokenizer.from_pretrained(os.environ.get("NIBBLER_QWEN", "mlx-community/Qwen3.6-35B-A3B-4bit-DWQ"))
special = set(tok.all_special_ids) | {248044, 248045, 248046, 248068, 248069}   # im_start/end, think tags


def texts(path, max_bytes=None, skip=0):
    n = 0
    with open(path) as f:
        for i, line in enumerate(f):
            if i < skip:
                continue
            d = json.loads(line)
            t = d.get("text") or " ".join(str(d.get(k, "")) for k in ("instruction", "context", "response"))
            n += len(t)
            yield t
            if max_bytes and n > max_bytes:
                break


cnt = Counter()
for spec in A.inputs:
    path, _, mb = spec.partition(":")
    mb = float(mb) if mb else None
    batch = []
    for t in texts(path, int(mb * 1e6) if mb else None):
        batch.append(t)
        if len(batch) == 256:
            for ids in tok(batch, add_special_tokens=False)["input_ids"]:
                cnt.update(ids)
            batch = []
    for ids in tok(batch, add_special_tokens=False)["input_ids"] if batch else []:
        cnt.update(ids)
    print(path, "distinct so far", len(cnt), "tokens", sum(cnt.values()), flush=True)

ranked = [t for t, _ in cnt.most_common()]
held = Counter()
for path in A.held:
    h = Counter()
    for ids in tok(list(texts(path, int(4e6))), add_special_tokens=False)["input_ids"]:
        h.update(ids)
    held[path] = h
for n in A.sizes:
    keep = sorted(set(ranked[:n]) | special)
    np.save(f"{A.out_dir}/draft_vocab_{n}.npy", np.array(keep, dtype=np.int32))
    ks = set(keep)
    cov = {os.path.basename(p): round(sum(c for t, c in h.items() if t in ks) / sum(h.values()), 4)
           for p, h in held.items()}
    print(f"N={n}: {len(keep)} ids, held-out token coverage {cov}", flush=True)

"""Download Qwen3.6-35B-A3B's multi-token-prediction (MTP) layer from the official checkpoint.

MLX conversions (mlx-community/...) drop the MTP layer, so the speculative decoder takes it from Qwen's own
Hugging Face repository (Qwen/Qwen3.6-35B-A3B, Apache-2.0). Only the 19 "mtp." tensors are fetched, with HTTP range
requests on the two safetensors shards that hold them (about 1.7 GB, BF16), not the whole 70 GB checkpoint.

    python scripts/fetch_mtp_head.py                      # -> ~/.cache/nibbler/mtp/mtp.safetensors
    python scripts/fetch_mtp_head.py --out PATH --revision COMMIT

The server reads the file from NX2_MTP (default: the path above). HF_TOKEN is sent when set (not needed: the
repository is public). Standard library only. A failed run leaves no output file.
"""
import argparse
import json
import os
import struct
import sys
import urllib.request

REPO = "Qwen/Qwen3.6-35B-A3B"
ENDPOINT = os.environ.get("HF_ENDPOINT", "https://huggingface.co")
EXPECTED = 19                      # mtp.* tensors in the checkpoint


def url(revision: str, name: str) -> str:
    return f"{ENDPOINT}/{REPO}/resolve/{revision}/{name}"


def get(u: str, start: int = None, end: int = None) -> bytes:
    req = urllib.request.Request(u, headers={"User-Agent": "nibbler-fetch-mtp/0.1"})
    if os.environ.get("HF_TOKEN"):
        req.add_header("Authorization", f"Bearer {os.environ['HF_TOKEN']}")
    if start is not None:
        req.add_header("Range", f"bytes={start}-{end}")
    with urllib.request.urlopen(req, timeout=120) as r:
        if start is not None and r.status != 206:
            raise RuntimeError(f"the server ignored the byte range for {u} (HTTP {r.status})")
        return r.read()


def read_ranges(u: str, start: int, end: int, chunk: int = 64 << 20):
    """bytes [start, end) in chunks, with a progress line"""
    out = bytearray()
    pos = start
    while pos < end:
        stop = min(pos + chunk, end)
        out += get(u, pos, stop - 1)
        pos = stop
        if end - start > chunk:
            sys.stderr.write(f"\r  {len(out) / 1e9:.2f} / {(end - start) / 1e9:.2f} GB")
            sys.stderr.flush()
    if end - start > chunk:
        sys.stderr.write("\n")
    return bytes(out)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--out", default=os.path.expanduser("~/.cache/nibbler/mtp/mtp.safetensors"))
    ap.add_argument("--revision", default="main")
    a = ap.parse_args()

    index = json.loads(get(url(a.revision, "model.safetensors.index.json")))["weight_map"]
    wanted = {k: v for k, v in index.items() if k.startswith("mtp.")}
    if len(wanted) != EXPECTED:
        sys.exit(f"expected {EXPECTED} mtp tensors in the index, found {len(wanted)}")
    shards = sorted(set(wanted.values()))
    print(f"{REPO}@{a.revision}: {len(wanted)} mtp tensors in {', '.join(shards)}")

    tensors = {}                     # name -> (dtype, shape, bytes)
    for shard in shards:
        u = url(a.revision, shard)
        n = struct.unpack("<Q", get(u, 0, 7))[0]
        header = json.loads(get(u, 8, 8 + n - 1))
        base = 8 + n
        names = sorted((k for k in wanted if wanted[k] == shard), key=lambda k: header[k]["data_offsets"][0])
        size = sum(header[k]["data_offsets"][1] - header[k]["data_offsets"][0] for k in names)
        print(f"{shard}: {len(names)} tensors, {size / 1e9:.2f} GB")
        for k in names:                      # each tensor's own byte range (other tensors of the shard are skipped)
            s, e = header[k]["data_offsets"]
            tensors[k] = (header[k]["dtype"], header[k]["shape"], read_ranges(u, base + s, base + e))

    # write one safetensors file: header (8-byte length + JSON, padded to 8 bytes) + the tensors back to back
    meta, offset = {"__metadata__": {"format": "pt", "source": f"{REPO}@{a.revision}"}}, 0
    order = sorted(tensors)
    for k in order:
        dt, shape, data = tensors[k]
        meta[k] = {"dtype": dt, "shape": shape, "data_offsets": [offset, offset + len(data)]}
        offset += len(data)
    hb = json.dumps(meta, separators=(",", ":")).encode()
    hb += b" " * (-len(hb) % 8)
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    tmp = a.out + ".part"
    with open(tmp, "wb") as f:
        f.write(struct.pack("<Q", len(hb)))
        f.write(hb)
        for k in order:
            f.write(tensors[k][2])
    os.replace(tmp, a.out)
    print(f"wrote {a.out} ({os.path.getsize(a.out) / 1e9:.2f} GB, {len(order)} tensors)")


if __name__ == "__main__":
    main()

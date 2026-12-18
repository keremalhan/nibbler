"""patch.py on blocks at the real shapes: single-token decode through patched blocks against the original
Block.__call__ (nibbler/model.py) on an identical cache, bit for bit.

 1. a 2-block model with random weights (testlib.random_block): block 0 has a delta-rule mixer and the "ties" router
    (equal gates at the top-8 boundary on every input), block 1 a full-attention mixer (block index 3) and a plain
    router. A 6-token prefill (original path, T = 6), then --steps single-token steps: each step runs the reference
    (enable(False)) on one cache set and the fused path on another and compares every block's output. A counter on
    fused_block checks that the fused path ran for every patched block and step;
 2. unsupported blocks: a block whose shared-expert down projection uses group size 32 and a block whose norm eps
    is 1e-5 stay on the original path; patch_model logs exactly one line per call; a model without .layers is left
    as it is;
 3. unpatch_model restores Block.__call__ and drops the kernel inputs; a patched model that is deleted frees its
    weights (the patch keeps no references to them);
 4. --real PATH: the embedding and blocks 0 .. --layers - 1 of an MLX checkpoint (only those tensors are loaded): a
    prefill of the first 64 tokens of testlib.TEXT, then the remaining tokens one at a time (teacher forcing),
    reference and fused path compared at every block.

    python nibbler/fused_moe/test_patch.py [--steps 2000] [--real path/to/Qwen3.6-35B-A3B-4bit-DWQ] [--layers 3]"""
import argparse
import gc
import logging
import sys
import time
import types

import mlx.core as mx
import mlx.nn as nn

import patch as P
import testlib as T


class Counter:
    def __init__(self, f):
        self.f, self.n = f, 0

    def __call__(self, *a, **k):
        self.n += 1
        return self.f(*a, **k)


class Lines(logging.Handler):
    def __init__(self):
        super().__init__()
        self.lines = []

    def emit(self, record):
        self.lines.append((record.levelname, record.getMessage()))


def decode_compare(blocks, prefill, steps):
    """prefill (1, P, 2048) or token ids; steps: list of (1, 1, 2048) inputs or token ids (embedded by the caller).
    Returns (block calls compared, array_equal false, differing bits)."""
    ca, cb = T.make_caches(blocks), T.make_caches(blocks)
    for c in (ca, cb):
        x = prefill
        for b, cc in zip(blocks, c):
            x = b(x, mask=T.mask_for(b, x, cc), cache=cc)
        mx.eval(x)
    n = bad = bits = 0
    for s in steps:
        P.enable(False)
        ref, x = [], s
        for b, cc in zip(blocks, ca):
            x = b(x, mask=T.mask_for(b, x, cc), cache=cc)
            ref.append(x)
        P.enable(True)
        out, x = [], s
        for b, cc in zip(blocks, cb):
            x = b(x, mask=T.mask_for(b, x, cc), cache=cc)
            out.append(x)
        eq = [mx.array_equal(a, r) for a, r in zip(out, ref)]
        mx.eval(ref, out, eq)
        n += len(blocks)
        bad += sum(not bool(e.item()) for e in eq)
        bits += sum(T.bits_neq(a, r) for a, r in zip(out, ref))
    return n, bad, bits


def regroup(lin, group_size):
    """re-quantize a QuantizedLinear with another group size (a valid MLX layer the kernels do not support)"""
    f = mx.dequantize(lin.weight, lin.scales, lin.biases, group_size=lin.group_size, bits=lin.bits)
    q = nn.QuantizedLinear(f.shape[1], f.shape[0], bias=False, group_size=group_size, bits=lin.bits)
    q.weight, q.scales, q.biases = mx.quantize(f, group_size=group_size, bits=lin.bits)
    mx.eval(q.parameters())
    return q


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=2000, help="single-token steps of the random-weight model")
    ap.add_argument("--real", default=None, help="path of an MLX Qwen3.6-35B-A3B checkpoint (optional)")
    ap.add_argument("--layers", type=int, default=3, help="--real: blocks 0 .. N-1")
    A = ap.parse_args()
    t0 = time.time()
    ok = True
    lines = Lines()
    logging.getLogger("nibbler.fused_moe").addHandler(lines)
    logging.getLogger("nibbler.fused_moe").setLevel(logging.INFO)
    counter = Counter(P.fused_block)
    P.fused_block = counter

    # 1. decode through a patched 2-block model
    blocks = [T.random_block(0, router="ties", seed=400), T.random_block(3, router="plain", seed=401)]
    model = types.SimpleNamespace(layers=blocks)
    P.patch_model(model)
    mx.random.seed(7)
    scales = [0.1, 0.5, 1.0, 2.0, 8.0]
    prefill = (mx.random.normal((1, 6, 2048)) * 0.5).astype(mx.bfloat16)
    steps = [(mx.random.normal((1, 1, 2048)) * scales[i % 5]).astype(mx.bfloat16) for i in range(A.steps)]
    counter.n = 0
    n, bad, bits = decode_compare(blocks, prefill, steps)
    ran = counter.n
    ok &= bad == 0 and bits == 0 and ran == n
    print(f"1. random weights, 2 blocks (delta-rule + ties router, full attention + plain router), {A.steps} "
          f"single-token steps: {n} block outputs, array_equal false {bad}, differing bits {bits}; fused path ran "
          f"{ran} times (expected {n})", flush=True)

    # 2. unsupported blocks stay on the original path, one log line per patch_model call
    def patch_and_run(m, n_steps):
        lines.lines.clear()
        P.patch_model(m)
        msgs = list(lines.lines)
        counter.n = 0
        res = decode_compare(m.layers, prefill, steps[:n_steps]) if hasattr(m, "layers") else (0, 0, 0)
        return msgs, counter.n, res

    P.unpatch_model(model)
    blocks[0].mlp.shared_expert.down_proj = regroup(blocks[0].mlp.shared_expert.down_proj, 32)
    msgs_a, ran_a, (_, bad_a, bits_a) = patch_and_run(model, 20)            # block 0 unsupported, block 1 fused
    blocks[1].post_attention_layernorm.eps = 1e-5
    msgs_b, ran_b, (_, bad_b, bits_b) = patch_and_run(model, 20)            # both unsupported
    msgs_c, _, _ = patch_and_run(types.SimpleNamespace(), 0)                 # no .layers
    ok_a = len(msgs_a) == 1 and msgs_a[0][0] == "WARNING" and "1 of 2" in msgs_a[0][1] and ran_a == 20
    ok_b = len(msgs_b) == 1 and msgs_b[0][0] == "WARNING" and ran_b == 0
    ok_c = len(msgs_c) == 1 and msgs_c[0][0] == "WARNING"
    ok &= ok_a and ok_b and ok_c and bad_a == bits_a == bad_b == bits_b == 0
    print(f"2. unsupported blocks: block 0 with group size 32: fused path ran {ran_a} times in 20 steps (block 1 "
          f"only), outputs equal {bad_a == bits_a == 0}, log {msgs_a}; plus block 1 with eps 1e-5: fused path ran "
          f"{ran_b} times, outputs equal {bad_b == bits_b == 0}, log {msgs_b}; model without .layers: log {msgs_c}",
          flush=True)

    # 3. unpatch, memory
    P.unpatch_model(model)
    restored = all("_fused_moe_weights" not in b.mlp.__dict__ for b in blocks) and not P._STATE["classes"]
    del model, blocks, steps
    gc.collect()
    mx.clear_cache()
    base = mx.get_active_memory()
    blk = T.random_block(0, seed=402)
    m = types.SimpleNamespace(layers=[blk])
    P.patch_model(m)
    c = T.make_caches([blk])
    y = blk((mx.random.normal((1, 1, 2048)) * 0.5).astype(mx.bfloat16), cache=c[0])
    mx.eval(y)
    loaded = mx.get_active_memory()
    del m, blk, c, y
    gc.collect()
    mx.clear_cache()
    after = mx.get_active_memory()
    freed = after - base < 0.02e9
    ok &= restored and freed
    print(f"3. unpatch_model restored the class and dropped the kernel inputs: {restored}; memory before "
          f"{base / 1e9:.2f} GB, one patched block {loaded / 1e9:.2f} GB, after deleting it {after / 1e9:.2f} GB",
          flush=True)
    P.unpatch_model()

    if A.real:
        embed, rblocks, tok = T.load_real(A.real, A.layers)
        ids = T.real_token_ids(tok)
        rm = types.SimpleNamespace(layers=rblocks)
        P.patch_model(rm)
        counter.n = 0
        emb = embed(mx.array(ids)[None])
        mx.eval(emb)
        n, bad, bits = decode_compare(rblocks, emb[:, :64], [emb[:, t:t + 1] for t in range(64, len(ids))])
        ok &= bad == 0 and bits == 0 and counter.n == n
        print(f"4. real blocks 0..{A.layers - 1}: 64-token prefill, then {len(ids) - 64} single-token steps: {n} "
              f"block outputs, array_equal false {bad}, differing bits {bits}; fused path ran {counter.n} times "
              f"(peak memory {mx.get_peak_memory() / 1e9:.2f} GB)", flush=True)
        P.unpatch_model(rm)
    print(f"{'PASS' if ok else 'FAIL'} ({time.time() - t0:.0f} s)")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())

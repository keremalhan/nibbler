"""T = 1 exactness of fused_block against the reference feed-forward half of a Qwen3.6-35B-A3B block,
h + SparseMoE(post_attention_layernorm(h)) from nibbler/model.py, one hidden state (1, 1, 2048) at a time.

Random weights at the real shapes and quantization (testlib.random_block), three routers:
  plain   random rows
  ties    rows in groups of 3 identical rows: every input has equal gates at the top-8 boundary
  near    the same groups with one 8-bit code changed in 2 rows of each group: logits one quantization step apart
Inputs per block: random hidden states at scales 0.01 .. 32, the zero vector (all 256 gates equal), scale 1e-4
(near-uniform gates), and boundary inputs (testlib.boundary_inputs: the 8th and 9th logits equal before rounding).

--real PATH: the embedding and blocks 0 .. --layers - 1 of an MLX checkpoint (only those tensors are loaded); the
inputs are the post-mixer hidden states of every token of a text prefill (testlib.TEXT) through those blocks.

Pass = 0 inputs where mx.array_equal(fused, reference) is false, and 0 differing bits (sign of zero included).

    python nibbler/fused_moe/test_layers.py [--n 1000] [--real path/to/Qwen3.6-35B-A3B-4bit-DWQ] [--layers 3]"""
import argparse
import sys
import time

import mlx.core as mx

import testlib as T
from fused_moe import MoEWeights, check_norm, fused_block


def compare(blk, H, chunk=64):
    """(inputs, inputs with array_equal false, differing elements) over the rows of H (N, 2048), each as T = 1"""
    check_norm(blk.post_attention_layernorm)
    w, nw = MoEWeights(blk.mlp), blk.post_attention_layernorm.weight
    n_bad = n_bits = 0
    for s in range(0, H.shape[0], chunk):
        hs = [H[i].reshape(1, 1, 2048) for i in range(s, min(s + chunk, H.shape[0]))]
        outs = [(fused_block(w, h, nw), T.ffn_ref(blk, h)) for h in hs]
        eq = [mx.array_equal(a, b) for a, b in outs]
        mx.eval(outs, eq)
        n_bad += sum(not bool(e.item()) for e in eq)
        n_bits += sum(T.bits_neq(a, b) for a, b in outs)
    return H.shape[0], n_bad, n_bits


def random_inputs(blk, n):
    scales = [0.01, 0.1, 0.3, 1.0, 2.0, 4.0, 8.0, 32.0]
    n_bound = n // 4
    n_tiny = 19
    n_rand = n - n_bound - n_tiny - 1
    rand = [(mx.random.normal((1, 2048)) * scales[i % len(scales)]) for i in range(n_rand)]
    bound = T.boundary_inputs(blk, (mx.random.normal((n_bound, 2048)) *
                                    mx.array([scales[i % len(scales)] for i in range(n_bound)])[:, None]))
    parts = rand + [mx.zeros((1, 2048)), mx.random.normal((n_tiny, 2048)) * 1e-4]
    H = mx.concatenate([p.astype(mx.bfloat16) for p in parts] + [bound], axis=0)
    mx.eval(H)
    assert bool(mx.all(mx.isfinite(H)).item())
    return H


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=1000, help="inputs per random block")
    ap.add_argument("--real", default=None, help="path of an MLX Qwen3.6-35B-A3B checkpoint (optional)")
    ap.add_argument("--layers", type=int, default=3, help="--real: blocks 0 .. N-1")
    A = ap.parse_args()
    t0 = time.time()
    ok = True
    total = [0, 0, 0]
    for seed, (idx, router) in enumerate([(0, "plain"), (1, "ties"), (2, "near")]):
        blk = T.random_block(idx, router=router, seed=100 + seed)
        H = random_inputs(blk, A.n)
        ties = T.boundary_ties(blk, H)
        n, bad, bits = compare(blk, H)
        ok &= bad == 0 and bits == 0
        total = [a + b for a, b in zip(total, (n, bad, bits))]
        print(f"random block, router {router:5s}: {n} inputs ({ties[0]} with equal 8th/9th gates, {ties[1]} with "
              f"equal gates inside the top-8): array_equal false {bad}, differing bits {bits}", flush=True)
        del blk
        mx.clear_cache()
    print(f"random weights: {total[0]} T=1 inputs, array_equal false {total[1]}, differing bits {total[2]} "
          f"(peak memory {mx.get_peak_memory() / 1e9:.2f} GB)", flush=True)
    if A.real:
        embed, blocks, tok = T.load_real(A.real, A.layers)
        ids = T.real_token_ids(tok)
        hs, _ = T.real_hidden_states(embed, blocks, ids)
        for i, (blk, h) in enumerate(zip(blocks, hs)):
            H = h.reshape(-1, 2048)
            ties = T.boundary_ties(blk, H)
            n, bad, bits = compare(blk, H)
            ok &= bad == 0 and bits == 0
            print(f"real block {i}: {n} hidden states of a {len(ids)}-token text prefill ({ties[0]} with equal "
                  f"8th/9th gates, {ties[1]} with equal gates inside the top-8): array_equal false {bad}, "
                  f"differing bits {bits}", flush=True)
        print(f"real weights: peak memory {mx.get_peak_memory() / 1e9:.2f} GB")
    print(f"{'PASS' if ok else 'FAIL'} ({time.time() - t0:.0f} s)")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())

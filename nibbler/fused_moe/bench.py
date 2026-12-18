"""Per-block time of the feed-forward half (post-attention RMSNorm + MoE + residual add): the reference (MLX ops,
nibbler/model.py) against fused_block, at T = 1 and for R rows (default 4).

Random weights at the real shapes (testlib.random_block), 4 blocks with different weights chained: one timing
sample runs the chain --passes times and evaluates once; the cases are interleaved in 5 rounds; reported = median
over --samples samples / block calls.
Rows: "reference, batched" is SparseMoE on (1, R, 2048) with MLX's multi-row kernels (not bit-identical to T = 1
per row); "reference, per row" is R separate T = 1 calls (the per-row reference the fused path reproduces).

    python nibbler/fused_moe/bench.py [--rows 4] [--samples 30] [--passes 8]"""
import argparse
import statistics
import sys
import time

import mlx.core as mx

import testlib as T
from fused_moe import RowsBlock


def sample(step, h0, passes):
    h = h0
    t = time.perf_counter()
    for _ in range(passes):
        h = step(h)
    mx.eval(h)
    return time.perf_counter() - t


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rows", type=int, default=4)
    ap.add_argument("--samples", type=int, default=30)
    ap.add_argument("--passes", type=int, default=8)
    A = ap.parse_args()
    blocks = [T.random_block(i, seed=500 + i) for i in range(4)]
    fused = [RowsBlock(b) for b in blocks]
    nb = len(blocks)
    R = A.rows

    def ref_chain(h):
        for b in blocks:
            h = T.ffn_ref(b, h)
        return h

    def ref_rows_chain(h):
        for b in blocks:
            h = mx.concatenate([T.ffn_ref(b, h[:, r:r + 1]) for r in range(R)], axis=1)
        return h

    def fused_chain(h):
        for f in fused:
            h = f(h)
        return h

    mx.random.seed(0)
    h1 = (mx.random.normal((1, 1, 2048)) * 0.5).astype(mx.bfloat16)
    hR = (mx.random.normal((1, R, 2048)) * 0.5).astype(mx.bfloat16)
    mx.eval(h1, hR)
    cases = {"T1 ref": (ref_chain, h1), "T1 fused": (fused_chain, h1), "rows ref": (ref_chain, hR),
             "rows per-row ref": (ref_rows_chain, hR), "rows fused": (fused_chain, hR)}
    ts = {k: [] for k in cases}
    for k, (f, h) in cases.items():                    # warm-up (kernel compilation, buffers)
        for _ in range(3):
            sample(f, h, A.passes)
    rounds = 5                                         # interleaved, so that load from other jobs hits all cases
    for _ in range(rounds):
        for k, (f, h) in cases.items():
            ts[k] += [sample(f, h, A.passes) for _ in range(max(1, A.samples // rounds))]
    us = {k: statistics.median(v) / (A.passes * nb) * 1e6 for k, v in ts.items()}
    n = len(ts["T1 ref"])
    print(f"device {mx.device_info()['device_name']}, MLX {mx.__version__}; median of {n} samples x {A.passes} "
          f"passes x {nb} blocks (cases interleaved); microseconds per block")
    print(f"T = 1      reference {us['T1 ref']:7.1f}   fused {us['T1 fused']:7.1f}   "
          f"ratio {us['T1 ref'] / us['T1 fused']:.2f}")
    print(f"rows = {R}   reference, batched {us['rows ref']:7.1f}   reference, per row {us['rows per-row ref']:7.1f}   "
          f"fused {us['rows fused']:7.1f}   ratio vs batched {us['rows ref'] / us['rows fused']:.2f}, "
          f"vs per row {us['rows per-row ref'] / us['rows fused']:.2f}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

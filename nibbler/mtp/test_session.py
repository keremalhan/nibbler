"""Toy-shape test of cross-request cache reuse (tiny random model).

Turn 2 with reuse must equal (a) the same decoder after reset (full fresh prefill) and (b) mlx-lm's plain greedy
generate_step on the full turn-2 prompt with the same prefill_step_size. Cases: the new prompt extends turn 1's
prompt + answer; diverges inside the previous answer; diverges inside the previous prompt; repeats the prompt;
is shorter. A small prefill step (16) gives several snapshots on toy-length prompts.
  python nibbler/mtp/test_session.py
"""
import os, sys
import mlx.core as mx
from mlx_lm.generate import generate_step
from mlx_lm.sample_utils import make_sampler

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import toy_model  # noqa: E402
from spec_engine import SpecDecoder  # noqa: E402

model, head = toy_model()
V = model.language_model.args.vocab_size
greedy = make_sampler(temp=0.0)
STEP, N = 16, 40


def plain(prompt):
    return [t for t, _ in generate_step(mx.array(prompt), model, max_tokens=N, sampler=greedy, prefill_step_size=STEP)]


ok = True
for k in (1, 2):
    dec = SpecDecoder(model, head, k=k, compile=True)
    dec.prefill_step = STEP
    fresh = SpecDecoder(model, head, k=k, compile=True)
    fresh.prefill_step = STEP
    fresh.reuse = False
    p1 = [(13 * i * i + 7 * i + 3) % V for i in range(61)]
    a1, _ = dec.generate(p1, N)
    ok &= a1 == plain(p1)
    cases = {
        "extends prompt+answer": p1 + a1 + [5, 6, 7, 8, 9],
        "diverges in the answer": p1 + a1[:9] + [(a1[9] + 1) % V] + [11, 12],
        "diverges in the prompt": p1[:37] + [(p1[37] + 1) % V] + p1[38:] + [21, 22],
        "same prompt again": p1,
        "shorter prompt": p1[:29],
        "long extension": p1 + a1 + [(3 * i + 1) % V for i in range(70)],
    }
    for name, p2 in cases.items():
        out_reuse, _ = dec.generate(p2, N)
        reused = dec.last_reused
        out_fresh, _ = fresh.generate(p2, N)
        ref = plain(p2)
        same = out_reuse == ref and out_fresh == ref
        ok &= same
        print(f"k={k} {name:24s} prompt {len(p2):3d} tokens, reused {reused:3d}: reuse==plain {out_reuse == ref}, "
              f"fresh==plain {out_fresh == ref}")
print("SESSION TEST PASSED" if ok else "SESSION TEST FAILED")

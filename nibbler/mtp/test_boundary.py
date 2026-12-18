"""Toy-shape test: generation that crosses the fast-SDPA plan switches (1024 and 8192 keys) stays identical to plain
greedy decoding; negative control with the straddle handling disabled. Tiny random model.
  python nibbler/mtp/test_boundary.py
"""
import os, sys
import mlx.core as mx
from mlx_lm.generate import generate_step
from mlx_lm.sample_utils import make_sampler

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import spec_engine  # noqa: E402
from common import toy_model  # noqa: E402

model, head = toy_model()
V = model.language_model.args.vocab_size
greedy = make_sampler(temp=0.0)


class Oracle(spec_engine.SpecDecoder):
    """drafts = the true continuation except every 5th position (all acceptance lengths occur)"""
    def __init__(self, *a, seq=None, **kw):
        super().__init__(*a, **kw)
        self.seq = mx.array(seq + [0] * 64, dtype=mx.int32)

    def mtp_pass(self, hid, toks, pos, S, mkv):
        out, _, mkv = super().mtp_pass(hid, toks, pos, S, mkv)
        t = pos + mx.arange(toks.shape[0])
        best = self.seq[t + 2]
        return out, mx.where(t % 5 == 3, (best + 1) % V, best), mkv


ok = True
for P, N in ((1000, 60), (8170, 40)):
    prompt = [(7 * i * i + 3 * i + 1) % V for i in range(P)]
    ref = [t for t, _ in generate_step(mx.array(prompt), model, max_tokens=N, sampler=greedy)]
    for k in (1, 3):
        for switch in (spec_engine.SDPA_SWITCH, ()):
            saved = spec_engine.SDPA_SWITCH
            spec_engine.SDPA_SWITCH = switch
            dec = Oracle(model, head, k=k, seq=prompt + ref)
            out, acc = dec.generate(prompt, N)
            spec_engine.SDPA_SWITCH = saved
            same = out == ref
            first = next((i for i, (a, b) in enumerate(zip(out, ref)) if a != b), None)
            print(f"prompt {P} -> {P + N} tokens, k={k}, straddle handling {'ON ' if switch else 'OFF'}: identical={same} "
                  f"first_mismatch={first} exact_steps={dec.exact_steps} accepted/step={sum(acc) / len(acc):.2f}")
            if switch:
                ok &= same
print("BOUNDARY TEST PASSED" if ok else "BOUNDARY TEST FAILED")

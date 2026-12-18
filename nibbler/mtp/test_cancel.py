"""A request cancelled mid-prefill keeps its prefix (toy model): the decoder's session after the
exception holds the snapshots taken so far; the next request with the same prompt resumes from the last of them and its
tokens equal a fresh prefill's (and mlx-lm's greedy decoding).
  python nibbler/mtp/test_cancel.py
"""
import os, sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import mlx.core as mx  # noqa: E402
from mlx_lm.generate import generate_step  # noqa: E402
from mlx_lm.sample_utils import make_sampler  # noqa: E402

from common import toy_model  # noqa: E402
from spec_engine import SpecDecoder  # noqa: E402


class Stop(Exception):
    pass


model, head = toy_model()
V = model.language_model.args.vocab_size
P = [(37 * i * i + 11 * i + 5) % V for i in range(700)]
N = 40
ok = True
for k in (1, 2, 3):
    dec = SpecDecoder(model, head, k=k, compile=True)
    dec.prefill_step = 64
    ref = [t for t, _ in generate_step(mx.array(P), model, max_tokens=N, sampler=make_sampler(temp=0.0),
                                       prefill_step_size=64)]

    def cut(at, total):
        if at >= 400:
            raise Stop()
    try:
        dec.generate(P, N, progress=cut)
    except Stop:
        pass
    part = dec.session
    pos = sorted(sp["pos"] for sp in part["snaps"]) if part else []
    out, _ = dec.generate(P, N)
    resumed = dec.last_reused
    good = part is not None and pos and 400 <= max(pos) < len(P) and resumed == max(pos) and out == ref
    ok &= bool(good)
    print(f"k={k}: cancelled at 400 of {len(P)}: kept snapshots {pos}; next request resumed at {resumed}, "
          f"identical to plain greedy {out == ref}")
print("CANCEL TEST PASSED" if ok else "CANCEL TEST FAILED")

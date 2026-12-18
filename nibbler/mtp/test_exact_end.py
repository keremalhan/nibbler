"""Exact-end snapshots for sampled requests (toy model), prefill step 64 (the grid):
  1 a sampled turn leaves snapshots at its prompt's end and at its reply's end; the next turn, whose prompt repeats the
    reply token for token, resumes at the reply's end (only its new tokens are prefilled)
  2 a next turn whose re-rendered reply differs after a few tokens resumes at the previous prompt's end
  3 seeded sampled runs over the same history reproduce each other
  4 a greedy request on that chat resumes only at a grid snapshot at or below the taint point, and its tokens equal
    mlx-lm's plain greedy decoding (bit-identity kept)
  5 greedy requests never leave exact-end snapshots
  python nibbler/mtp/test_exact_end.py
"""
import os, sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import mlx.core as mx  # noqa: E402
from mlx_lm.generate import generate_step  # noqa: E402
from mlx_lm.sample_utils import make_sampler  # noqa: E402

from common import toy_model  # noqa: E402
from spec_engine import Sampling, SpecDecoder  # noqa: E402

model, head = toy_model()
V = model.language_model.args.vocab_size
smp = Sampling(0.7, top_p=0.9, top_k=20)
STEP = 64
ok = True


def check(name, cond, info=""):
    global ok
    ok &= bool(cond)
    print(("PASS " if cond else "FAIL ") + name + (f"  {info}" if info else ""), flush=True)


def decoder(k=2):
    d = SpecDecoder(model, head, k=k, compile=True)
    d.prefill_step, d.exact_end = STEP, True
    return d


P1 = [(37 * i * i + 11 * i + 5) % V for i in range(300)]
new = [(5 * i + 3) % V for i in range(40)]
for k in (2, 3):
    d = decoder(k)
    out1, _ = d.generate(P1, 30, sampling=smp, seed=1)
    pos = sorted(sp["pos"] for sp in d.session["snaps"])
    reply_end = len(P1) - 1 + len(out1)
    check(f"1 k={k}: snapshots at the prompt's end ({len(P1) - 1}) and the reply's end ({reply_end})",
          len(P1) - 1 in pos and reply_end in pos and d.session.get("taint") == ((len(P1) - 1) // STEP) * STEP,
          f"snapshots {pos}, taint {d.session.get('taint')}")
    P2 = P1 + out1 + new
    out2, _ = d.generate(P2, 30, sampling=smp, seed=2)
    check(f"1 k={k}: the next turn (reply repeated exactly) resumes at the reply's end", d.last_reused == reply_end,
          f"resumed at {d.last_reused} of {len(P2)}")
    # 3 reproducible: the same two turns on a second decoder
    e = decoder(k)
    o1, _ = e.generate(P1, 30, sampling=smp, seed=1)
    o2, _ = e.generate(P2, 30, sampling=smp, seed=2)
    check(f"3 k={k}: seeded sampled runs over the same history reproduce", o1 == out1 and o2 == out2)
    # 2 a re-rendered reply that differs after 5 tokens: back to the prompt's end
    f = decoder(k)
    f1, _ = f.generate(P1, 30, sampling=smp, seed=1)
    P2b = P1 + f1[:5] + [(f1[5] + 1) % V] + f1[6:] + new
    f.generate(P2b, 10, sampling=smp, seed=2)
    check(f"2 k={k}: a reply re-rendered differently resumes at the previous prompt's end", f.last_reused == len(P1) - 1,
          f"resumed at {f.last_reused}")
    # 4 greedy on that chat: grid snapshot <= taint, == plain greedy
    g = decoder(k)
    g.generate(P1, 30, sampling=smp, seed=1)
    taint = g.session.get("taint")
    ref = [t for t, _ in generate_step(mx.array(P2), model, max_tokens=30, sampler=make_sampler(temp=0.0),
                                       prefill_step_size=STEP)]
    og, _ = g.generate(P2, 30)
    check(f"4 k={k}: greedy resumes at a grid snapshot <= the taint point; == mlx-lm greedy",
          g.last_reused % STEP == 0 and g.last_reused <= taint and og == ref,
          f"resumed at {g.last_reused} (taint {taint}), identical {og == ref}")
    # 5 greedy requests leave grid snapshots only
    pos_g = sorted(sp["pos"] for sp in g.session["snaps"])
    check(f"5 k={k}: a greedy request leaves grid snapshots only, no taint", all(p % STEP == 0 for p in pos_g)
          and g.session.get("taint") is None, f"snapshots {pos_g}")
print("EXACT END TEST PASSED" if ok else "EXACT END TEST FAILED")

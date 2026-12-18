"""Thinking budget in the speculative decoders (toy model). The prompt is taken to end inside an open
thinking block; END is the closing token, CLOSE the forced close sequence (as "\\n</think>\\n\\n" tokenises).
  1 greedy, row-exact (k = 2 and 3): budget hit -> the tokens equal mlx-lm's greedy decoding with the budget's logits
    processor (ThinkBudget), i.e. the forced close goes through the model like generated tokens; tokens N..N+2 = CLOSE
  2 greedy: the model closes thinking before N -> bit-identical to no budget (and thinking_tokens = where it closed);
    a budget larger than the reply -> bit-identical too
  3 sampled, native verify (k = 3): budget hit -> the first N tokens equal the no-budget run's (same seed), CLOSE
    follows, a second run with the seed reproduces it; closed before N -> bit-identical to no budget
  4 paged stores (the long path), per-row calls, row-exact greedy: budget hit == plain long-path greedy decoding with
    the budget processor; not hit -> bit-identical to no budget; sampled: first N equal, CLOSE follows, reproducible
  5 the session after a forced close: a greedy next turn (prompt + reply + new tokens) resumed from it equals the
    same turn on a fresh prefill; a sampled turn keeps its reply-end snapshot after the forced close
  python nibbler/mtp/test_budget.py
"""
import importlib.util, os, sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
LONGCTX = os.path.join(os.path.dirname(HERE), "longctx")
if LONGCTX not in sys.path:
    sys.path.append(LONGCTX)
import mlx.core as mx  # noqa: E402
from mlx_lm.generate import generate_step  # noqa: E402
from mlx_lm.sample_utils import make_sampler  # noqa: E402

from common import toy_model  # noqa: E402
from spec_engine import Sampling, SpecDecoder, ThinkBudget  # noqa: E402

model, head = toy_model()
V = model.language_model.args.vocab_size
END, CLOSE = 7, [11, 7, 13]
N, NEW = 40, 120
smp = Sampling(0.7, top_p=0.9, top_k=20)
ok = True


def check(name, cond, info=""):
    global ok
    ok &= bool(cond)
    print(("PASS " if cond else "FAIL ") + name + (f"  {info}" if info else ""), flush=True)


P = [(37 * i * i + 11 * i + 5) % V for i in range(300)]
P = [t if t != END else 8 for t in P]


def mlx_greedy(prompt, n, procs=None, cache=None):
    return [int(t) for t, _ in generate_step(mx.array(prompt), model, max_tokens=n, prompt_cache=cache,
                                             sampler=lambda x: mx.argmax(x, axis=-1), logits_processors=procs)]


# ---------------------------------------------------------------- 1, 2 greedy row-exact
base = mlx_greedy(P, NEW)
assert END not in base[:N], "pick another END: the toy closes early"
for k in (2, 3):
    dec = SpecDecoder(model, head, k=k, compile=True)
    out, _ = dec.generate(P, NEW, think_budget=(N, END, CLOSE))
    ref = mlx_greedy(P, NEW, [ThinkBudget(N, END, CLOSE)])
    check(f"1 greedy k={k}: budget hit == mlx-lm greedy with the budget processor; the close at N",
          out == ref and out[N:N + 3] == CLOSE and dec.budget_hit and dec.thinking_tokens == N,
          f"first difference {next((i for i, (u, w) in enumerate(zip(out, ref)) if u != w), None)}, "
          f"tokens N..N+2 {out[N:N + 3]}")
    end2 = base[10]                         # the model "closes" at token 10 (a token it emits there)
    first = base.index(end2)
    out2, _ = dec.generate(P, NEW, think_budget=(N, end2, CLOSE))
    out3, _ = dec.generate(P, NEW, think_budget=(NEW + 50, END, CLOSE))
    nob, _ = dec.generate(P, NEW)
    check(f"2 greedy k={k}: closed before N, or a budget past the reply -> bit-identical to no budget",
          out2 == nob and out3 == nob and nob == base and not dec.budget_hit and dec.thinking_tokens is None,
          f"closed at {first}")

# ---------------------------------------------------------------- 3 sampled native
dec = SpecDecoder(model, head, k=3, compile=True, invariant=False)
nob, _ = dec.generate(P, NEW, sampling=smp, seed=3)
assert END not in nob[:N]
a1, _ = dec.generate(P, NEW, sampling=smp, seed=3, think_budget=(N, END, CLOSE))
hit = dec.budget_hit
a2, _ = dec.generate(P, NEW, sampling=smp, seed=3, think_budget=(N, END, CLOSE))
end2 = nob[12]
b1, _ = dec.generate(P, NEW, sampling=smp, seed=3, think_budget=(N, end2, CLOSE))
check("3 sampled k=3: budget hit -> first N as without it, the close follows, reproducible; closed before N -> "
      "identical", a1[:N] == nob[:N] and a1[N:N + 3] == CLOSE and a1 == a2 and hit and b1 == nob and len(a1) == NEW,
      f"tokens N..N+2 {a1[N:N + 3]}")

# ---------------------------------------------------------------- 4 paged stores
_spec = importlib.util.spec_from_file_location("longctx_patch", os.path.join(LONGCTX, "patch.py"))
lp = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(lp)
from paged_cache import SparsePolicy  # noqa: E402
lp.enable(model)
POL = dict(mode="sparse", top_k=2, budget_c=0.0, sink_pages=1, window_pages=2, agg="lse", rerank=0, kernel=True,
           share=False, remap=False, dense_below=0, short_rows=8)
P2 = [(13 * i * i + 7 * i + 1) % V for i in range(1100)]
P2 = [t if t != END else 8 for t in P2]
body = model.language_model.model


def new_cache():
    return lp.make_cache(model, SparsePolicy(**POL), bits=8, exact=128, capacity=len(P2) + NEW + 64)


def prefilled():
    c = new_cache()
    tail, at = [], 0
    while at < len(P2) - 1:
        n = min(256, len(P2) - 1 - at)
        h = body(mx.array(P2[at:at + n])[None], cache=c)
        mx.eval([x.state for x in c] + [h])
        tail.append(h)
        at += n
    return c, mx.concatenate(tail, axis=1)[:, -2048:]


def plain_paged(procs=None):
    c = new_cache()
    return [int(t) for t, _ in generate_step(mx.array(P2), model, max_tokens=NEW, prompt_cache=c, prefill_step_size=256,
                                             sampler=lambda x: mx.argmax(x, axis=-1), logits_processors=procs)]


pbase = plain_paged()
assert END not in pbase[:N]
dec = SpecDecoder(model, head, k=3, compile=True)
dec.paged_fused = False
c, h = prefilled()
out, _, _ = dec.generate_paged(P2, c, h, NEW, think_budget=(N, END, CLOSE))
ref = plain_paged([ThinkBudget(N, END, CLOSE)])
c, h = prefilled()
nob, _, _ = dec.generate_paged(P2, c, h, NEW, think_budget=(N, pbase[9], CLOSE))
check("4 paged, per-row, greedy: budget hit == plain long-path greedy with the budget processor; not hit == plain",
      out == ref and out[N:N + 3] == CLOSE and nob == pbase,
      f"first difference {next((i for i, (u, w) in enumerate(zip(out, ref)) if u != w), None)}")
dec = SpecDecoder(model, head, k=3, compile=True, invariant=False)
runs = []
for tb in (None, (N, END, CLOSE), (N, END, CLOSE)):
    c, h = prefilled()
    runs.append(dec.generate_paged(P2, c, h, NEW, sampling=smp, seed=4, think_budget=tb)[0])
check("4 paged, fused, sampled: budget hit -> first N as without it, the close follows, reproducible",
      runs[1][:N] == runs[0][:N] and runs[1][N:N + 3] == CLOSE and runs[1] == runs[2] and len(runs[1]) == NEW)

# ---------------------------------------------------------------- 5 the session after a forced close
dec = SpecDecoder(model, head, k=2, compile=True)
dec.prefill_step = 64
out, _ = dec.generate(P, NEW, think_budget=(N, END, CLOSE))
nxt = P + out + [(5 * i + 3) % V for i in range(30)]
o_res, _ = dec.generate(nxt, 20)
r_at = dec.last_reused
dec.session = None
o_fresh, _ = dec.generate(nxt, 20)
check("5 greedy: the next turn resumed after a forced close == the same turn on a fresh prefill",
      o_res == o_fresh and r_at > 0, f"resumed at {r_at}")
dec = SpecDecoder(model, head, k=3, compile=True, invariant=False)
dec.prefill_step, dec.exact_end = 64, True
out, _ = dec.generate(P, NEW, sampling=smp, seed=5, think_budget=(N, END, CLOSE))
pos = sorted(sp["pos"] for sp in dec.session["snaps"])
check("5 sampled: the reply-end snapshot after a forced close", len(P) - 1 + len(out) in pos and dec.budget_hit,
      f"snapshots {pos}, reply end {len(P) - 1 + len(out)}")
print("BUDGET TEST PASSED" if ok else "BUDGET TEST FAILED", flush=True)
sys.exit(0 if ok else 1)

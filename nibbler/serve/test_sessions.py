"""Toy-scale test of the session store: RAM budget -> SSD, SSD cap, identity check, and that a chat
continued from an SSD copy gives the same tokens as a fresh prefill (and as mlx-lm's greedy decoding).
  python nibbler/serve/test_sessions.py
"""
import os, shutil, sys, tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "mtp"))
sys.path.insert(0, HERE)
import mlx.core as mx  # noqa: E402
from mlx_lm.generate import generate_step  # noqa: E402
from mlx_lm.sample_utils import make_sampler  # noqa: E402

from common import toy_model  # noqa: E402
from sessions import SessionStore  # noqa: E402
from spec_engine import SpecDecoder, session_nbytes  # noqa: E402

model, head = toy_model()
V = model.language_model.args.vocab_size
STEP, N = 16, 24
greedy = make_sampler(temp=0.0)
dec = SpecDecoder(model, head, k=2, compile=True)
dec.prefill_step = STEP
d = tempfile.mkdtemp(prefix="nx2-store-")
ok = True


def plain(p):
    return [t for t, _ in generate_step(mx.array(p), model, max_tokens=N, sampler=greedy, prefill_step_size=STEP)]


def run(store, prompt):
    sess, s, where = store.take(prompt[:-1], STEP)
    dec.session = sess
    out, _ = dec.generate(prompt, N)
    store.put(dec.session)
    dec.session = None
    return out, s, where


chats = [[(31 * i + 7 * c) % V for i in range(70)] for c in range(3)]
one = None
store = SessionStore({"id": "toy"}, ram_bytes=1, disk_dir=d, disk_bytes=10**9, log=lambda *a: None)
answers = []
for c in chats:
    out, s, where = run(store, c)
    answers.append(out)
    one = one or store.summary()
sm = store.summary()
print("after 3 chats with a 1-byte RAM budget:", sm)
ok &= sm["ram_sessions"] == 0 and sm["disk_sessions"] == 3
# continue chat 1 (from SSD): identical to a fresh decoder and to mlx-lm
p2 = chats[1] + answers[1] + [5, 6, 7]
out, s, where = run(store, p2)
fresh = SpecDecoder(model, head, k=2, compile=True)
fresh.prefill_step = STEP
fresh.reuse = False
ref_fresh, _ = fresh.generate(p2, N)
ref_plain = plain(p2)
print(f"continued chat 1 from {where} at token {s}: == fresh {out == ref_fresh}, == mlx-lm {out == ref_plain}")
ok &= where == "disk" and s > 0 and out == ref_fresh == ref_plain
# a store with another identity ignores and removes the files
other = SessionStore({"id": "another model"}, ram_bytes=10**9, disk_dir=d, disk_bytes=10**9, log=lambda *a: None)
print("another identity sees:", other.summary())
ok &= other.summary()["disk_sessions"] == 0 and not os.listdir(d)
# SSD cap: keep only what fits
store2 = SessionStore({"id": "toy"}, ram_bytes=1, disk_dir=d, disk_bytes=1, log=lambda *a: None)
run(store2, chats[0])
print("1-byte SSD cap:", store2.summary())
ok &= store2.summary()["disk_sessions"] == 0
shutil.rmtree(d)
print("SESSION STORE TEST PASSED" if ok else "SESSION STORE TEST FAILED")

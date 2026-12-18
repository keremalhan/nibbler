"""Emitter: a </think> that closes nothing at a line start of the visible reply ends the turn (no model, no GPU).
  python nibbler/serve/test_stray_think.py
"""
import os
import queue
import sys
from types import SimpleNamespace

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "mtp"))
import nx2_server as N  # noqa: E402

EOS, OPEN, CLOSE, NL, NL2, A, B = 1, 2, 3, 4, 5, 6, 7
TEXT = {OPEN: "<think>", CLOSE: "</think>", NL: "\n", NL2: "\n\n", A: "a", B: "b."}
IDS = {v: k for k, v in TEXT.items()}


class Detok:
    def __init__(self):
        self.reset()

    def reset(self):
        self.last_segment = ""

    def add_token(self, t):
        self.last_segment = TEXT[t]

    def finalize(self):
        self.last_segment = ""


class Tok:
    eos_token_ids = [EOS]
    detokenizer = Detok()

    def encode(self, s, add_special_tokens=False):
        if s == "\n</think>\n\n":
            return [NL, CLOSE, NL2]
        return [IDS[s]]

    def decode(self, ids):
        return "".join(TEXT[i] for i in ids)


def run(tokens, thinking_open, max_tokens=64):
    q = queue.Queue()
    em = N.Emitter(q, Tok(), SimpleNamespace(advance=lambda t: False), max_tokens,
                   SimpleNamespace(_should_stop=False), None, thinking_open=thinking_open)
    stopped = em.feed(tokens)
    got = []
    while not q.empty():
        got.append(q.get())
    return stopped, "".join(r.text for r in got), got[-1].finish_reason if got else None


def check(name, ok):
    assert ok, name
    print("PASS", name)


CLOSED_REPLY = [A, NL, CLOSE, NL2, B, NL]         # thinking, the template's close, the reply

r = run(CLOSED_REPLY + [CLOSE, NL2, B, EOS], True)
check("the model's close after the reply ends the turn, with nothing after it", r == (True, "a\n</think>\n\nb.\n", "stop"))

r = run(CLOSED_REPLY + [EOS], True)
check("a reply that reaches EOS is unchanged", r == (True, "a\n</think>\n\nb.\n", "stop"))

r = run([A, NL, CLOSE, NL2, B, CLOSE, A, EOS], True)
check("a mid-line close (code, prose) stays text", r == (True, "a\n</think>\n\nb.</think>a", "stop"))

r = run([A, NL, CLOSE, NL2, B, NL, OPEN, NL, A, NL, CLOSE, NL2, B, EOS], True)
check("a reply's own <think>...</think> example stays text", r[0] and r[1].count("</think>") == 2 and r[1].endswith("b."))

r = run([B, NL, CLOSE, NL2, B, EOS], False)
check("with thinking off the first line-start close ends the turn", r == (True, "b.\n", "stop"))

r = run([A, NL, CLOSE, NL2, B, EOS], True)
check("the thinking block's own line-start close is never the stray one", r == (True, "a\n</think>\n\nb.", "stop"))

r = run([B, CLOSE, A, EOS], False)
check("no line start, no stop, with thinking off", r == (True, "b.</think>a", "stop"))

r = run([CLOSE, A, EOS], False)
check("the reply's first token has no line start before it", r == (True, "</think>a", "stop"))

print("all checks passed")

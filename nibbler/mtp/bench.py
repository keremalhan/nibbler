"""Acceptance test of the speculative decoder: 5 prompts x 256 tokens, lossless + speed vs plain greedy decoding.

Alternating rounds (plain, spec k=1, spec k=2, ... per prompt, repeated); close other GPU-heavy apps first.
Per run: tokens must equal plain greedy decoding (mlx-lm generate_step) exactly. The --native-too / --native-all-too
modes verify with MLX's own multi-row kernels; their tokens are compared and reported (runs_differing), not required.
Speed = decode tokens/s from the first emitted token to the 256th (prefill excluded; both paths pipelined).

  python nibbler/mtp/bench.py --k 1 2 3 --rounds 3
With --temp T (> 0): plain = mlx-lm's sampler (make_sampler(T, top_p, top_k)), spec = lossless speculative sampling
at the same setting; no token identity then (different random streams), speed only.
"""
import argparse, json, os, statistics, sys, time
import mlx.core as mx
import numpy as np
from mlx_lm import load
from mlx_lm.generate import generate_step, generation_stream
from mlx_lm.sample_utils import make_sampler

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from common import draft_vocab, load_all  # noqa: E402
from prompts import PROMPTS, encode  # noqa: E402
from spec_engine import SpecDecoder  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--model", default=os.environ.get("NIBBLER_QWEN", "mlx-community/Qwen3.6-35B-A3B-4bit-DWQ"))
ap.add_argument("--n", type=int, default=256)
ap.add_argument("--k", type=int, nargs="+", default=[1, 2, 3])
ap.add_argument("--compile", type=int, default=1, help="1: mx.compile'd layer pieces (default), 0: eager")
ap.add_argument("--eager-too", type=int, nargs="*", default=[], help="also time these k eagerly (mode kNe)")
ap.add_argument("--fused-moe", type=int, default=1, help="1: the k=N modes use the multi-row fused MoE (nibbler/fused_moe)")
ap.add_argument("--unfused-too", type=int, nargs="*", default=[],
                help="with --fused-moe 1: also time these k without it (mode k=Nu, compiled)")
ap.add_argument("--rounds", type=int, default=3)
ap.add_argument("--head-bits", type=int, default=4)
ap.add_argument("--vocab", type=int, default=32768, help="draft vocabulary size (0 = full)")
ap.add_argument("--mtp-hidden", default="post")
ap.add_argument("--chain-hidden", default="post")
ap.add_argument("--out", default="bench_results.json")
ap.add_argument("--temp", type=float, default=0.0, help="> 0: sampling (plain: mlx-lm's sampler; spec: speculative)")
ap.add_argument("--top-p", type=float, default=0.0)
ap.add_argument("--top-k", type=int, default=0)
ap.add_argument("--sampled-drafts-too", type=int, nargs="*", default=[],
                help="with --temp: also time these k with drafts sampled from the head (mode k=Ns)")
ap.add_argument("--native-too", type=int, nargs="*", default=[],
                help="also time these k with MLX's own multi-row kernels in the verify pass + RowsBlock MoE (k=Nn; "
                     "not row-exact: no token identity under greedy)")
ap.add_argument("--native-all-too", type=int, nargs="*", default=[],
                help="also time these k with MLX's own kernels everywhere incl. the MoE (k=Nc)")
ap.add_argument("--prompts", default="", help="JSONL file of {\"name\", \"text\"} prompts (default: the 5 built-in prompts); "
                                            "scripts/fetch_eval_prompts.py writes one from public datasets")
ap.add_argument("--toy", action="store_true", help="tiny random model")
A = ap.parse_args()
say = lambda *a: print(time.strftime("%H:%M:%S"), *a, flush=True)

model, tok, head, V = load_all(A.toy, A.head_bits, A.model)
draft_ids = draft_vocab(A.vocab, V)
greedy = make_sampler(temp=A.temp, top_p=A.top_p, top_k=A.top_k)          # temp 0: greedy
from spec_engine import Sampling  # noqa: E402
SMP = Sampling(A.temp, top_p=A.top_p, top_k=A.top_k) if A.temp > 0 else None
RUN = [0]
if A.prompts:
    PROMPTS = [(r["name"], r["text"]) for r in map(json.loads, open(A.prompts)) if r.get("text")]
prompts = [(name, encode(tok, text, V)) for name, text in PROMPTS]


def run_plain(ids):
    toks, t_first = [], None
    for i, (t, _) in enumerate(generate_step(mx.array(ids), model, max_tokens=A.n, sampler=greedy)):
        if i == 0:
            t_first = time.perf_counter()
        toks.append(t)
    t_end = time.perf_counter()
    mx.synchronize(generation_stream)      # let the one step plain decoding runs ahead finish before the next run
    return toks, (A.n - 1) / (t_end - t_first), None


DECS = {}


def run_spec(ids, k, compiled=None, fused=None, sdraft=False, inv=True):
    compiled = bool(A.compile) if compiled is None else compiled
    fused = bool(A.fused_moe) if fused is None else fused
    key = (k, compiled, fused, inv)
    if key not in DECS:                    # one decoder per mode: compiled graphs are traced once
        DECS[key] = SpecDecoder(model, head, k=k, draft_ids=draft_ids, mtp_hidden=A.mtp_hidden,
                                chain_hidden=A.chain_hidden, compile=compiled, fused_moe=fused, invariant=inv)
        if fused and DECS[key].RB is None and not A.toy:      # the kernels fell back: a timing would mislabel itself
            sys.exit("--fused-moe 1 asked for, but the multi-row fused MoE kernels did not load (see the warning above)")
    dec = DECS[key]
    first = {}

    def cb(t):
        if "t" not in first:
            first["t"], first["n"] = time.perf_counter(), len(t)
    RUN[0] += 1
    out, acc = dec.generate(ids, A.n, on_token=cb, sampling=SMP, seed=RUN[0], sampled_drafts=sdraft)
    t_end = time.perf_counter()
    mx.synchronize()
    return out, (A.n - first["n"]) / (t_end - first["t"]), acc


MODES = ([(f"k={k}", k, bool(A.compile), bool(A.fused_moe), False, True) for k in A.k]
         + [(f"k={k}e", k, False, bool(A.fused_moe), False, True) for k in A.eager_too]
         + [(f"k={k}u", k, True, False, False, True) for k in (A.unfused_too if A.fused_moe else [])]
         + [(f"k={k}s", k, bool(A.compile), bool(A.fused_moe), True, True) for k in (A.sampled_drafts_too if SMP else [])]
         + [(f"k={k}n", k, True, True, False, False) for k in A.native_too]
         + [(f"k={k}c", k, True, False, False, False) for k in A.native_all_too])
# warm-up (kernel compilation, graph tracing, buffer cache)
run_plain(prompts[0][1][:40])
for _, k, c, fu, sd, inv in MODES:
    run_spec(prompts[0][1][:40], k, c, fu, sd, inv)

rows = []
ref = {}
for r in range(A.rounds):
    for name, ids in prompts:
        toks, tps, _ = run_plain(ids)
        if name in ref and ref[name] != toks and SMP is None:
            say(f"WARNING: plain decoding not reproducible on {name}")
        ref.setdefault(name, toks)
        rows.append({"round": r, "prompt": name, "mode": "plain", "tps": tps, "identical": True})
        for mode, k, c, fu, sd, inv in MODES:
            out, tps, acc = run_spec(ids, k, c, fu, sd, inv)
            same = out == ref[name] if SMP is None else True      # native modes (n, c) are compared too: reported, not required
            first = None if same else next(i for i, (a, b) in enumerate(zip(out, ref[name])) if a != b)
            rows.append({"round": r, "prompt": name, "mode": mode, "tps": tps, "identical": same,
                         "first_mismatch": first, "steps": len(acc), "accepted": sum(acc),
                         "accept_rate": sum(acc) / (len(acc) * k), "tokens_per_step": (sum(acc) + len(acc)) / len(acc)})
        say(f"round {r} {name}: " + " | ".join(f"{x['mode']} {x['tps']:.1f} tok/s"
                                               + ("" if x['mode'] == 'plain' else
                                                  f" acc {x['accept_rate']:.2f} len {x['tokens_per_step']:.2f}"
                                                  f"{'' if x['identical'] else ' MISMATCH@' + str(x['first_mismatch'])}")
                                               for x in rows if x["round"] == r and x["prompt"] == name))

summary = {}
for mode in ["plain"] + [m[0] for m in MODES]:
    xs = [x for x in rows if x["mode"] == mode]
    s = {"tps_mean": statistics.mean(x["tps"] for x in xs), "all_identical": all(x["identical"] for x in xs),
         "runs_differing": sum(not x["identical"] for x in xs)}
    if mode != "plain":
        s["accept_rate"] = sum(x["accepted"] for x in xs) / sum(x["steps"] * int(mode[2:].rstrip("eusnc")) for x in xs)
        s["ms_per_step"] = statistics.mean(1e3 * x["tokens_per_step"] / x["tps"] for x in xs)
        s["tokens_per_step"] = sum(x["accepted"] + x["steps"] for x in xs) / sum(x["steps"] for x in xs)
        # paired speed-up per (round, prompt)
        sp = [x["tps"] / next(p["tps"] for p in rows if p["mode"] == "plain" and p["round"] == x["round"]
                              and p["prompt"] == x["prompt"]) for x in xs]
        s["speedup_mean"] = statistics.mean(sp)
        s["speedup_min"], s["speedup_max"] = min(sp), max(sp)
    summary[mode] = {k: round(v, 4) if isinstance(v, float) else v for k, v in s.items()}
    say(mode, json.dumps(summary[mode]))
per_prompt = {}
for name, _ in prompts:
    per_prompt[name] = {mode: round(statistics.mean(x["tps"] for x in rows if x["prompt"] == name and x["mode"] == mode), 2)
                        for mode in ["plain"] + [m[0] for m in MODES]}
say("per prompt tok/s:", json.dumps(per_prompt))
json.dump({"args": vars(A), "summary": summary, "per_prompt": per_prompt, "rows": rows}, open(A.out, "w"), indent=1)
say("done")

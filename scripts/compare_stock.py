"""Plain greedy decoding with mlx-lm's own model class vs this repository's model graph (nibbler/model.py).

Checks that both return the same tokens and times both (decode tokens/s, prefill excluded). Also records where
mlx-lm's answer ends (its first end-of-turn token), so that differences can be counted within the visible answer.
The mlx-lm row of the README's speed table comes from this script.

  python scripts/compare_stock.py --out results/stock_vs_graph.json
  python scripts/compare_stock.py --prompts eval_prompts.jsonl --rounds 1 --out results/stock_vs_graph_100.json
"""
import argparse, gc, json, os, sys, time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "nibbler", "mtp"))
import mlx.core as mx  # noqa: E402
from mlx_lm import load as mlx_lm_load  # noqa: E402
from mlx_lm.generate import generate_step, generation_stream  # noqa: E402
from mlx_lm.sample_utils import make_sampler  # noqa: E402
from prompts import PROMPTS, encode  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--model", default=os.environ.get("NIBBLER_QWEN", "mlx-community/Qwen3.6-35B-A3B-4bit-DWQ"))
ap.add_argument("--n", type=int, default=256)
ap.add_argument("--rounds", type=int, default=2)
ap.add_argument("--prompts", default="", help="JSONL file of {\"name\", \"text\"} prompts (default: the 5 built-in)")
ap.add_argument("--out", default="stock_vs_graph.json")
A = ap.parse_args()
if A.prompts:
    PROMPTS = [(r["name"], r["text"]) for r in map(json.loads, open(A.prompts)) if r.get("text")]
greedy = make_sampler(temp=0.0)


def run(model, ids):
    toks, t_first = [], None
    for i, (t, _) in enumerate(generate_step(mx.array(ids), model, max_tokens=A.n, sampler=greedy)):
        if i == 0:
            t_first = time.perf_counter()
        toks.append(int(t))
    t_end = time.perf_counter()
    mx.synchronize(generation_stream)
    return toks, (A.n - 1) / (t_end - t_first)


def nibbler_load(path):
    from nibbler.load import load
    return load(path)


res, eos_ids = {}, set()
for name, loader in (("mlx_lm", mlx_lm_load), ("nibbler_graph", nibbler_load)):
    model, tok = loader(A.model)
    eos_ids |= set(tok.eos_token_ids)
    prompts = [(n, encode(tok, t)) for n, t in PROMPTS]
    run(model, prompts[0][1][:32])                       # warm-up
    out = {}
    for _ in range(A.rounds):
        for n, ids in prompts:
            toks, tps = run(model, ids)
            out.setdefault(n, {"tokens": toks, "tps": []})["tps"].append(round(tps, 2))
            if out[n]["tokens"] != toks:
                print(f"WARNING: {name} not reproducible on {n}", flush=True)
    res[name] = out
    print(name, {n: v["tps"] for n, v in out.items()}, flush=True)
    del model
    gc.collect()
    mx.clear_cache()

same = {n: res["mlx_lm"][n]["tokens"] == res["nibbler_graph"][n]["tokens"] for n, _ in PROMPTS}
mean = {k: round(sum(sum(v["tps"]) / len(v["tps"]) for v in res[k].values()) / len(res[k]), 2) for k in res}
print("same tokens per prompt:", same)
print("decode tok/s, mean over prompts:", mean)
end = {}
for n, _ in PROMPTS:
    toks = res["mlx_lm"][n]["tokens"]
    end[n] = next((i for i, t in enumerate(toks) if t in eos_ids), None)   # None: no end-of-turn within n tokens
print("answers ending within", A.n, "tokens:", sum(e is not None for e in end.values()), "of", len(end))
json.dump({"n": A.n, "rounds": A.rounds, "same_tokens": same, "answer_end": end, "tps_mean": mean,
           "tps": {k: {n: v["tps"] for n, v in res[k].items()} for k in res}}, open(A.out, "w"), indent=1)
print("PASSED" if all(same.values()) else "FAILED")

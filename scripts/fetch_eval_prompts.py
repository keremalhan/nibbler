"""Write a fixed set of public prompts for nibbler/mtp/bench.py --prompts.

  python scripts/fetch_eval_prompts.py --out eval_prompts.jsonl

The set is the first 50 HumanEval problems (openai/openai_humaneval, MIT licence) and the first 50
databricks-dolly-15k instructions without a context passage (databricks/databricks-dolly-15k, CC BY-SA 3.0),
read through the Hugging Face datasets-server API. Standard library only.
"""
import argparse, json, urllib.parse, urllib.request

API = "https://datasets-server.huggingface.co/rows"


def rows(dataset, config, split, offset, length):
    q = urllib.parse.urlencode({"dataset": dataset, "config": config, "split": split,
                                "offset": offset, "length": length})
    with urllib.request.urlopen(f"{API}?{q}", timeout=60) as r:
        return [x["row"] for x in json.load(r)["rows"]]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="eval_prompts.jsonl")
    ap.add_argument("--code", type=int, default=50)
    ap.add_argument("--chat", type=int, default=50)
    A = ap.parse_args()
    out = []
    for r in rows("openai/openai_humaneval", "openai_humaneval", "test", 0, A.code):
        out.append({"name": r["task_id"].replace("/", "_"),
                    "text": "Complete the following Python function.\n\n```python\n" + r["prompt"] + "```"})
    offset, n = 0, 0
    while n < A.chat:
        batch = rows("databricks/databricks-dolly-15k", "default", "train", offset, 100)
        for i, r in enumerate(batch):
            if n < A.chat and not r["context"].strip() and len(r["instruction"]) >= 20:
                out.append({"name": f"dolly_{offset + i}", "text": r["instruction"].strip()})
                n += 1
        offset += len(batch)
    with open(A.out, "w") as f:
        for r in out:
            f.write(json.dumps(r) + "\n")
    print(f"wrote {len(out)} prompts to {A.out}")


if __name__ == "__main__":
    main()

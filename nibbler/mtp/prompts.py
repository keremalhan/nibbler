"""The 5 fixed test prompts (3 code, 2 chat), chat template with thinking off, as token ids."""

PROMPTS = [
    ("code_py", "Write a Python function `parse_duration(s: str) -> int` that parses durations like '1h30m', '45s', "
                "'2d4h' into seconds. Validate the input, raise ValueError with a helpful message on bad input, and "
                "add pytest unit tests covering edge cases."),
    ("code_ts", "Implement an LRU cache class in TypeScript with get, put and delete in O(1), a configurable capacity "
                "and an optional TTL per entry. Explain the design briefly after the code."),
    ("code_rs", "Write a Rust command-line program that reads a CSV file given as the first argument and prints, for "
                "every numeric column, the count, mean, min, max and standard deviation. Handle missing values."),
    ("chat_bloom", "Explain how a Bloom filter works, how to choose its size and number of hash functions, and give a "
                   "concrete example of when you would use one instead of a hash set."),
    ("chat_tcp", "What are the practical differences between TCP and UDP? Give examples of applications that use each "
                 "and explain why they made that choice."),
]


def encode(tok, text: str, vocab_size: int = 0):
    msgs = [{"role": "user", "content": text}]
    s = tok.apply_chat_template(msgs, add_generation_prompt=True, tokenize=False, enable_thinking=False)
    ids = tok._tokenizer(s, add_special_tokens=False)["input_ids"]
    return [i % vocab_size for i in ids] if vocab_size and vocab_size < 200000 else ids

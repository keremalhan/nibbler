<div align="center">

# nibbler

**Lossless speculative decoding for Qwen3.6-35B-A3B on Apple silicon**

[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)
![Platform](https://img.shields.io/badge/platform-macOS%20%7C%20Apple%20silicon-lightgrey)
![Python](https://img.shields.io/badge/python-3.12-blue)
[![MLX](https://img.shields.io/badge/MLX-0.32.4-orange)](https://github.com/ml-explore/mlx)
[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25417408.svg)](https://doi.org/10.5281/zenodo.25417408)

| [Paper](https://doi.org/10.5281/zenodo.25417526) | [Quick start](#quick-start) | [Benchmarks](#benchmarks) | [How it works](#how-it-works) | [Findings](docs/FINDINGS.md) |

</div>

---

## Introduction

nibbler is an OpenAI-compatible inference server for [Qwen3.6-35B-A3B](https://huggingface.co/Qwen/Qwen3.6-35B-A3B) on Apple silicon, built on [mlx-lm](https://github.com/ml-explore/mlx-lm). Qwen3.6 ships with a multi-token-prediction (MTP) layer that MLX conversions leave out; nibbler uses it as a draft head for speculative decoding.

- **Up to 2.0x faster greedy decoding than mlx-lm** on an M5 Max: 211 vs 105 tokens per second with three drafts, 195 with the default two ([Benchmarks](#benchmarks)).
- **Lossless.** The MTP layer proposes the next 2-3 tokens and one forward pass of the main model checks them. Every row of that pass uses the same arithmetic as one-token decoding, so greedy output is token-for-token identical to mlx-lm's: checked on 105 prompts. With MLX's own multi-row kernels in that pass, 48 of 100 answers change ([Benchmarks](#exactness-on-100-public-prompts)).
- **Fused MoE kernels.** Metal kernels for the 256-expert layers, bit-identical to the reference graph, for single-token decoding and for the 2-8 rows of a verify pass.
- **Cross-turn cache.** A continued chat reuses its earlier state instead of re-reading the conversation. The cache is kept in RAM, then on disk; files are owner-only, excluded from Time Machine, and deleted after 24 hours unused.
- **Long context.** Prompts over about 94K tokens use a paged, sparse KV cache planned to fit the Mac's memory, up to the model's 262,144 positions. Long mode with YaRN goes further (about 440K tokens on a 36 GB Mac). This path is approximate, and its figures come from a modified build of the model (see [Limitations](#limitations)).
- **Agent guards.** The turn ends at a stray `</think>` written after the answer, and thinking traces that start repeating themselves are closed.

The raw result files behind every measurement in this README are in [results/](results). A short report on the exact verify pass is on Zenodo: [doi:10.5281/zenodo.25417526](https://doi.org/10.5281/zenodo.25417526).

The runtime was developed alongside Nibbler X, a modified Qwen3.6 that is not released. [docs/FINDINGS.md](docs/FINDINGS.md) reports what that project measured: batch-size effects on greedy benchmarks, the causes of tool-call loops in agent use, and which training approaches did and did not work.

## Contents

- [Installation](#installation)
- [Quick start](#quick-start)
- [Configuration](#configuration)
- [Benchmarks](#benchmarks)
- [Exactness](#exactness)
- [How it works](#how-it-works)
- [Testing](#testing)
- [Limitations](#limitations)
- [Acknowledgements](#acknowledgements)
- [Citation](#citation)
- [License](#license)

## Installation

**Requirements**

- A Mac with Apple silicon. Development machine: M5 Max, 36 GB, macOS 27. The weights take about 21 GB of GPU memory; smaller Macs are untested.
- Python 3.12 with `mlx==0.32.4` and `mlx-lm==0.32.2`. These versions are pinned because the kernels' bit-exactness depends on MLX's own kernels.
- About 23 GB of downloads: the 4-bit DWQ weights (20.7 GB) and the MTP layer (1.7 GB).

```sh
git clone https://github.com/keremalhan/nibbler && cd nibbler
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

**MTP layer**

```sh
python scripts/fetch_mtp_head.py    # -> ~/.cache/nibbler/mtp/mtp.safetensors
```

The script fetches only the 19 MTP tensors from the official [Qwen/Qwen3.6-35B-A3B](https://huggingface.co/Qwen/Qwen3.6-35B-A3B) checkpoint (Apache-2.0), using HTTP range requests rather than downloading all 70 GB. The main weights come from [mlx-community/Qwen3.6-35B-A3B-4bit-DWQ](https://huggingface.co/mlx-community/Qwen3.6-35B-A3B-4bit-DWQ) on first start.

## Quick start

**Start the server**

```sh
python -m nibbler.serve --model mlx-community/Qwen3.6-35B-A3B-4bit-DWQ --port 8090
```

Every `mlx_lm.server` flag works as in mlx-lm. The MTP layer is quantized to 4 bits at load (about 0.55 GB).

**Send a request**

```sh
curl http://127.0.0.1:8090/v1/chat/completions -H 'Content-Type: application/json' -d '{
  "model": "default_model",
  "messages": [{"role": "user", "content": "Explain unified memory in two sentences."}],
  "max_tokens": 200,
  "temperature": 0
}'
```

Or with the OpenAI Python client:

```python
from openai import OpenAI

client = OpenAI(base_url="http://127.0.0.1:8090/v1", api_key="unused")
reply = client.chat.completions.create(
    model="default_model",
    messages=[{"role": "user", "content": "Write a Python function that merges two sorted lists."}],
    temperature=0.6, top_p=0.95, max_tokens=1024,
)
print(reply.choices[0].message.content)
```

The HTTP API is mlx-lm's (`/v1/chat/completions`, `/v1/models`), with streaming, tool calls in Qwen's format, and usage counts that report cached prompt tokens.

## Configuration

Settings are environment variables. The full list is in the header of [nibbler/serve/nx2_server.py](nibbler/serve/nx2_server.py).

| Variable | Default | Effect |
|---|---|---|
| `NX2_SPEC` | `1` | `0` serves with plain mlx-lm generation only |
| `NX2_K` | `2` | tokens drafted per step |
| `NX2_CACHE_GB` / `NX2_DISK_GB` | `4` / `16` | RAM and disk budget for cached chats |
| `NX2_SESSION_TTL_H` | `24` | hours before an unused cached chat is deleted (`0`: never) |
| `NX2_LONG_TOKENS` | `94208` | prompt length above which the long-context path is used |
| `NX2_LONG_BUDGET_GB` | working set − 5.23 GB | memory the long-context planner may use |
| `NX2_NATIVE_SAMPLING` | `1` | `0` verifies sampled requests row-exactly, like greedy (slower) |
| `NX2_MTP` | `~/.cache/nibbler/mtp/mtp.safetensors` | path of the MTP layer |

Per-request options go in an `nx2` object in the request body:

| Field | Effect |
|---|---|
| `"spec": false` | plain mlx-lm generation for this request |
| `"store": false` | do not cache this chat |
| `"thinking_budget": N` | close the thinking block after N tokens |
| `"long_mode": true` | allow prompts past 262,144 positions (YaRN) |

## Benchmarks

Greedy decoding, 5 fixed prompts (3 code, 2 chat), 256 tokens each, 3 rounds. M5 Max (36 GB), macOS 27, MLX 0.32.4, mlx-community/Qwen3.6-35B-A3B-4bit-DWQ, measured 2026-12-19.

| decode tok/s | code | chat | all | speed-up |
|---|---|---|---|---|
| mlx-lm | 104.9 | 104.3 | 104.6 | 1.00x |
| nibbler, k=1 | 180.3 | 168.3 | 175.5 | 1.68x |
| nibbler, k=2 | 207.6 | 176.7 | 195.3 | 1.87x |
| nibbler, k=3 | 230.4 | 182.9 | 211.4 | 2.02x |

- **Tokens:** every speculative run returned exactly mlx-lm's tokens.
- **Acceptance:** the MTP draft was accepted at a rate of 0.86, 0.77 and 0.69 for k = 1, 2 and 3, giving 1.86, 2.54 and 3.08 tokens per step.
- **Default draft length:** the server uses `NX2_K=2` for greedy requests; set `NX2_K=3` to use three drafts.

To reproduce, close other GPU-heavy apps and run:

```sh
python nibbler/mtp/bench.py --model mlx-community/Qwen3.6-35B-A3B-4bit-DWQ --k 1 2 3 --rounds 3
```

The benchmark alternates plain decoding with the speculative decoder in each round. It reports tokens per second and checks that every speculative run returned exactly the plain run's tokens. Its plain baseline runs on `nibbler/model.py`. In this measurement that gave the same tokens as mlx-lm's own `qwen3_5_moe` class, at 103.3 tok/s against mlx-lm's 104.6. The fused MoE kernels are on, and the run stops if they fail to load.

### Exactness on 100 public prompts

The first 50 HumanEval problems and 50 databricks-dolly-15k instructions, 256 tokens each, three drafts. The verify pass runs three ways:

- as in nibbler (row-exact);
- with MLX's multi-row kernels for the quantized products outside the expert layers;
- with MLX's own kernels throughout.

An answer counts as changed when its first difference from plain decoding comes at or before the answer's end-of-turn token.

| verify pass | answers changed | HumanEval | Dolly | ms per step, k = 3 |
|---|---|---|---|---|
| nibbler (row-exact) | 0 / 100 | 0 / 50 | 0 / 50 | 15.27 |
| MLX multi-row products | 49 / 100 | 2 / 50 | 47 / 50 | 14.23 |
| MLX kernels throughout | 48 / 100 | 2 / 50 | 46 / 50 | 16.19 |

- **Unchanged answers:** the row-exact pass changed no token at any of the 256 positions.
- **Same as mlx-lm:** plain decoding with nibbler's model graph returned the same tokens as mlx-lm's own model class on all 100 prompts.
- **Step times:** from the 5 benchmark prompts over 3 rounds, because the 100-prompt run ran with memory nearly full. Row-exact products cost 7.3% per step against MLX's multi-row products. With the fused expert kernels, the row-exact step is 5.7% shorter than MLX's own.

```sh
python scripts/fetch_eval_prompts.py --out eval_prompts.jsonl
python nibbler/mtp/bench.py --k 3 --native-too 3 --native-all-too 3 --rounds 1 \
    --prompts eval_prompts.jsonl --out results/bench_divergence.json
python scripts/compare_stock.py --prompts eval_prompts.jsonl --rounds 1 --out results/stock_vs_graph_100.json
python nibbler/mtp/bench.py --k 2 3 --native-too 2 3 --native-all-too 2 3 --rounds 3 --out results/bench_verify_modes.json
python scripts/make_figure.py      # answers changed by token position, as an SVG
```


## Exactness

| Request | Guarantee |
|---|---|
| Greedy (`temperature: 0`) | Tokens identical to mlx-lm's `generate_step` on the same weights (checked on the full model; see [Benchmarks](#benchmarks)). |
| Sampled, `NX2_NATIVE_SAMPLING=0` | Speculative sampling whose output distribution is exactly mlx-lm's sampler distribution. |
| Sampled, default | Speculative sampling, exact to the verify pass's distribution. That pass uses MLX's multi-row kernels, which can differ from one-token decoding in bf16 rounding. |
| Long-context path | Approximate: quantized keys and values, sparse page selection. |

For sampled requests, a seed reproduces the answer, but the random stream differs from mlx-lm's, so the text differs from mlx-lm's for the same seed. The model graph in `nibbler/model.py` gives logits identical to mlx-lm's `qwen3_5_moe` (`tests/test_model_parity.py`).

## How it works

Each decoding step makes one forward pass of the main model over the pending token and k drafts, then one MTP pass. Three details keep it exact:

- 2-8-row quantized matmuls use the same arithmetic as MLX's one-row kernel (`qmv_rows.py`).
- The Gated DeltaNet state is committed only for accepted tokens (`gdn_replay.py`).
- Steps where MLX's attention kernel would change its reduction plan run row by row.

Acceptance and cache updates stay on the GPU as lazy arrays, so the CPU never waits on a step.

| Path | Contents |
|---|---|
| `nibbler/model.py`, `load.py` | Qwen3.6-35B-A3B text graph and loader; vision and MTP weights are dropped at load |
| `nibbler/mtp/` | speculative decoder (`spec_engine.py`), MTP head, row-exact quantized matmuls, deferred DeltaNet commit, draft vocabulary (the head scores the 32,768 most frequent tokens, 13% of the vocabulary) |
| `nibbler/fused_moe/` | Metal kernels: RMSNorm, router, top-8 experts, shared expert and residual add in three dispatches |
| `nibbler/longctx/` | paged KV cache: 8/4/3-bit pages, page selection, exact sink and recent window, YaRN, memory planner |
| `nibbler/serve/` | HTTP server, session store, request handling |
| `scripts/fetch_mtp_head.py` | MTP layer download |
| `docs/FINDINGS.md` | measurements from the Nibbler X project |

## Testing

```sh
python tests/run_toy_tests.py              # all 49 tests, 10-20 minutes
python tests/run_toy_tests.py --only serve # a subset
```

The tests run on small random models with the checkpoint's architecture and quantization, so they need neither the 20 GB weights nor large memory. They cover:

- exactness for greedy and sampled decoding at draft lengths 1-4;
- the kernels;
- session reuse from RAM and disk;
- the HTTP server end to end;
- the long-context path.

Tokenizer files (a few MB) are fetched from Hugging Face; set `NIBBLER_QWEN` to a local checkpoint directory to skip the download. The fused-kernel tests also accept `--real PATH` to check layers of a downloaded checkpoint.

## Limitations

- **What has been verified:**
  - all 49 toy tests;
  - the fused kernels against the reference on three layers of the real checkpoint;
  - the benchmark above;
  - the server test (`nibbler/serve/test_serve.py`) on the full model: identity across turns, streaming, tool calls, queueing, cancellation, disk cache and sampling.
- **One machine.** The memory planner's figures were measured on an M5 Max with 36 GB. On other Macs, set `NX2_LONG_BUDGET_GB` if long prompts fail.
- **One checkpoint.** Only the 4-bit DWQ conversion has been tested. The kernels assume this model's shapes and quantization, and fall back to the reference path, with a warning, for layers they do not support.
- **Long context is approximate, and measured on a modified build.** The long-context figures (the 94,208-token switch point, about 440K tokens on 36 GB, the retrieval results) were measured in 2026-11 on a fine-tuned build of the same architecture, not on the stock checkpoint. On that build, with 512K positions, distinct facts were retrieved at every position tested; look-alike items past about 235K were mostly confused.
- **One request at a time.** Requests queue in arrival order.
- **Text only.**

## Acknowledgements

nibbler builds on [MLX](https://github.com/ml-explore/mlx) and [mlx-lm](https://github.com/ml-explore/mlx-lm) by Apple, and on Qwen3.6 and its MTP layer by the [Qwen team](https://huggingface.co/Qwen). The techniques it implements come from:

- Y. Leviathan, M. Kalman, Y. Matias. *Fast Inference from Transformers via Speculative Decoding.* [arXiv:2211.17192](https://arxiv.org/abs/2211.17192)
- C. Chen, S. Borgeaud, G. Irving, J.-B. Lespiau, et al. *Accelerating Large Language Model Decoding with Speculative Sampling.* [arXiv:2302.01318](https://arxiv.org/abs/2302.01318)
- W. Zhao, T. Pan, X. Han, Y. Zhang, et al. *FR-Spec: Accelerating Large-Vocabulary Language Models via Frequency-Ranked Speculative Sampling.* [arXiv:2502.14856](https://arxiv.org/abs/2502.14856)
- S. Yang, J. Kautz, A. Hatamizadeh. *Gated Delta Networks: Improving Mamba2 with Delta Rule.* [arXiv:2412.06464](https://arxiv.org/abs/2412.06464)
- B. Peng, J. Quesnelle, H. Fan, E. Shippole. *YaRN: Efficient Context Window Extension of Large Language Models.* [arXiv:2309.00071](https://arxiv.org/abs/2309.00071)

Related projects: [MTPLX](https://github.com/youssofal/MTPLX) runs the MTP layers of the Qwen3.5, 3.6 and 3.8 families on Apple silicon, and [mlx-lm pull request 990](https://github.com/ml-explore/mlx-lm/pull/990) adds MTP speculative decoding to mlx-lm.

## Citation

```bibtex
@misc{alhan2026tokenidentical,
  author    = {Alhan, Basri Kerem},
  title     = {Token-identical speculative decoding for a hybrid mixture-of-experts model on {Apple} silicon},
  year      = {2026},
  publisher = {Zenodo},
  doi       = {10.5281/zenodo.25417526},
  note      = {Preprint}
}

@software{alhan2026nibbler,
  author    = {Alhan, Basri Kerem},
  title     = {nibbler: lossless speculative decoding for {Qwen3.6-35B-A3B} on {Apple} silicon},
  year      = {2026},
  publisher = {Zenodo},
  doi       = {10.5281/zenodo.25417408},
  url       = {https://github.com/keremalhan/nibbler}
}
```

## License

MIT; see [LICENSE](LICENSE). [NOTICE](NOTICE) lists third-party material: mlx-lm (MIT), Qwen3.6 (Apache-2.0; weights not included) and the sources of the draft vocabulary.

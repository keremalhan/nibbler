# Findings from building Nibbler X on a MacBook Pro

Measurements from 2026-10-31 to 2026-12-06. Three findings:

1. Greedy benchmark scores on this setup change with batch size.
2. In agent use, the model wrote the repeated tool calls; the harness and the inference engine did not create or replay them. Two weight changes raised the loop rate, and the harness's sampling settings raised copying.
3. Negative and positive results from building the model.

These are notes from a private project. The weights, training code, evaluation data and raw run outputs are not published, so the numbers in this document cannot be reproduced from this repository. They are not part of the README's measurements.

## What was built

Nibbler X is Qwen3.6-35B-A3B (Apache-2.0) with one added MoE expert in each of its 40 layers ("group B": about 126M parameters, SwiGLU 2048 → 512 → 2048, a constant weight and no router). Qwen's weights stayed frozen. Group B was trained with plain next-token loss, in one pass, (starting from the earlier branch described in 3.1) on public code from 5,826 repositories created between 2025-07 and 2026-10 (MIT, Apache, BSD or ISC; not forks; at least 5 stars). The build called **v1** below saw 48M tokens from one half of that corpus. DeepSeek V4 Flash (0731) was the reference model and the distillation teacher.

Hardware: one MacBook Pro M5 Max, 32-core GPU, 36 GB unified memory (28.1 GB GPU working set), 460 GB/s. Evaluation on the Mac used 4-bit MLX weights; MH, and G and PH when marked GPU, were scored on GPU in bf16. Training ran on rented H200 GPUs in bf16; the runs in section 3 cost $30.84 and $35.58. The weights are not published.

| term | meaning |
|---|---|
| stock | Qwen3.6-35B-A3B in MLX (mlx-community 4-bit DWQ); in section 2 run as v1 with group B's weight set to 0 |
| official | Qwen's official weights as GGUF (Q4_K_M, Q5_K_M) in llama.cpp |
| v1 | stock + group B |
| ft-2 | a small LoRA fine-tune on chat behaviour (ft-2) |
| release | v1 + ft-2, the build used day to day |
| B | a private held-out set of 8 code files from the author's own repositories (about 29 KB); differences under about 1% are noise |
| MH | 122 public held-out files from 41 repositories; scored on GPU in bf16 unless marked Mac |
| G, PH | general technical text; older public text (2022 GitHub code, web text, reasoning prompts) |

Code scores are bits per byte (lower is better), attributed per character so tokenizers do not matter.

## What is in this repository

This repository holds a Metal-first MLX runtime for stock Qwen3.6-35B-A3B, documented in [README.md](../README.md), and this document. Weights and the private evaluation data are not included.

## 1. Greedy benchmark scores change with batch size

Batched greedy generation pads prompts, and padding changes the numerics. Stock Qwen, same prompts and scorers, batch 16 vs batch 12:

| benchmark | items | answers changed | score 16 → 12 | right only at 16 / at 12 | McNemar p |
|---|---|---|---|---|---|
| HumanEval+ | 164 | 40 (24%) | 90.9 → 90.9 | 1 / 1 | 1.0 |
| MBPP+ | 378 | 98 (26%) | 75.1 → 75.4 | 4 / 5 | 1.0 |
| GSM8K subset | 200 | 132 (66%) | 93.5 → 93.0 | 6 / 5 | 1.0 |
| MMLU-Pro subset | 280 | 3 (1%) | 57.1 → 57.1 | 0 / 0 | 1.0 |
| IFEval, 121 prompts | 121 | 104 (86%) | 88.4 → 82.6 | 9 / 2 | 0.065 |
| IFEval, 394 prompts | 394 | 335 (85%) | 83.5 → 82.2 | 17 / 12 | 0.46 |

MMLU-Pro answers were cut at 8 tokens (mostly one letter), so few changed. At batch 20 the same model scored 81.8 vs 88.4 on IFEval-121, with 8 items right only at batch 16 and 0 only at batch 20: McNemar p 0.0078. A one-run paired test finds the model different from itself. Over batch sizes 8 to 20, stock Qwen ranged 81.8-88.4 on IFEval-121 and 90.2-91.5 on HumanEval+.

The same noise moves model comparisons. v1 minus Qwen on IFEval-121, each pair at one batch size:

| batch | 8 | 12 | 16 | 20 | 4 replicates pooled |
|---|---|---|---|---|---|
| v1 − Qwen | −4.1 | −1.7 | −11.6 | −3.3 | −5.2 [−10.3, −0.4] |
| p | 0.33 (McNemar) | 0.81 (McNemar) | 0.0013 (McNemar) | 0.50 (McNemar) | 0.056 (sign-flip) |

**What the project did.** From 2026-11-01 every model ran at 2-4 batch sizes (decode replicates). Each item's value is its pass rate over replicates. Gaps get a two-sided sign-flip permutation test on per-item differences (20,000 permutations) and a paired bootstrap 95% interval over items (10,000 resamples). A gap counts only if p < 0.05 and the interval excludes 0. Overlapping prompt sets at one batch size (113-120 of 121 identical answers) are not counted as replicates. Generated MMLU-Pro was replaced by letter-probability scoring on 1,400 questions. Under this protocol, v1 vs Qwen: IFEval-394 × 2 −2.0 [−5.0, +0.9], p 0.20; HumanEval+ × 4 −1.1 [−3.7, +1.7], p 0.51; MBPP+ × 2 +1.1, p 0.41; GSM8K × 2 −2.0, p 0.17; MMLU-Pro 61.1 vs 60.0.

Limits: 4-bit MLX on one Mac only; padding was not isolated from other batch effects.

## 2. Tool-call loops in agent use

The release served a pi-based terminal coding agent (pi 1.4.0 plus an extension). In real sessions it sometimes re-sent its previous tool call many times. A pre-registered study (a dated local file written before the first run, with 16 dated amendments; several followed partial results, and the file marks post-hoc readings as such) asked: harness, inference engine, or weights?

A **loop run** has ≥ 4 consecutive identical tool calls (**exact**), ≥ 4 steps whose calls nearly equal the previous one (difflib ≥ 0.85) with identical results (**no-progress**), or **runaway** reasoning (≥ 4,094 reasoning tokens, degenerate reasoning, or a reply cut off while thinking). **Passed** = the task's checker passed. Loop guards were off unless stated. Unlabelled p-values: exact tests on run counts (stratified by task cell on the loop-prone cells, one-sided Fisher on the certification set) and sign tests over points or states.

### 2.1 Harness and engine

- Wire capture: prompts the agent built = prompts the model saw (132/132); replies returned unchanged; 0 duplicated calls; every executed call was generated.
- Decode state: 272,852 sampled tokens (prompts up to 167,546 tokens) re-scored on a fresh prefill: 0 outside the sampler's top-k / top-p set (support only, not frequencies).
- Speculative (MTP) vs plain decoding: runaway 18/28 vs 18/28 samples at 7 frozen states (p 1.0); copy rate 69% vs 69% at 26 real loop points (sign p 0.75).

Fresh episodes on 5 loop-prone task cells, 15 runs per arm, the agent's sampling:

| weights, harness, engine | exact | no-progress | runaway | passed |
|---|---|---|---|---|
| release, agent, MLX | 3 | 5 | 4 | 6 |
| release, agent, MLX, no thinking budget | 2 (1 legitimate polling) | 1 | 2 | 9 |
| release, stock pi 1.4.0, MLX, no budget | 1 | 1 | 1 | 11 |
| stock, agent, MLX, no budget | 1 | 1 | 1 | 10 |
| official Q5_K_M, agent, llama.cpp | 1 | 0 | 1 | 12 |
| official Q5_K_M, stock pi, llama.cpp | 0 | 0 | 1 | 13 |

Agent vs stock pi and MLX vs llama.cpp: stratified exact p = 1.0 for every count. Loops occurred without the extension (stock pi: one call 266 times in a row), without MLX (official weights: one exact loop beginning 4 steps after a context compaction, and one runaway), and with official weights, stock pi and llama.cpp together (one runaway, no stuck loop). At n = 15 these tests cannot exclude a 2-3x effect.

Runaway reasoning is in Qwen itself. At 6 frozen states selected by release runaways, official Q5_K_M on llama.cpp degenerated in 8 of 24 samples, stock MLX in 2 of 24 (p 0.034), the release in 15 of 24. At a state stock reached on its own: stock 4 of 4, release 3 of 4.

The harness contributed through sampling. It sent thinking steps at T 0.6, no presence penalty, and non-thinking steps at T 0.7 / top-p 0.8 / top-k 20 with presence 0, where the model card's non-thinking preset uses 1.5. At 26 real loop points from the author's sessions (4 samples each), the card's sampling lowered the share of samples re-sending the previous call from 69% to 56% (release) and 38% to 24% (stock), sign p 0.0195 each. The repeated calls are still the model's.

### 2.2 Which weights

Certification: 27 held-out synthetic tasks (mostly dead-end and blocked-environment tasks, 2 long-context, 3 ordinary coding tasks) × 6 seeds = 162 runs per arm; same runtime and agent, guards off. Card thinking preset: thinking steps at the model card's T 1.0 / top-p 0.95 / top-k 20 / presence 1.5; non-thinking steps unchanged.

| weights | sampling | loop runs | passed |
|---|---|---|---|
| stock | card thinking preset | 0 | 134 |
| stock + ft-2 | card thinking preset | 0 | 132 |
| v1 (stock + group B) | card thinking preset | 0 | 118 |
| group B at half strength + ft-2 | card thinking preset | 0 | 118 |
| release (group B + ft-2) | card thinking preset | 5 | 115 |
| release | the agent's original presets | 5 | 121 |

One-sided Fisher exact tests: release vs stock, loop runs p 0.030, passed p 0.0087; v1 vs stock, passed p 0.022; release vs v1, loop runs p 0.030, passed p 0.40. The 10 release loop runs fall on 5 task cells, 5 of them on one.

- **Group B costs held-out passes** (118 vs 134), also at half strength.
- **Held-out loops appeared only with group B and ft-2 together.** On the loop-prone cells under card sampling (30 runs each): group B alone 2 loop runs, release 2, stock 0. Under the agent's presets, stock had 3.
- **Group B raised copying at the real loop points.** Share of samples re-sending the previous call: stock 38%, stock + ft-2 48%, v1 63%, release 69%. Teacher-forced log probability of the copied call (median over points): group B alone +0.58 nat over stock (higher at 25/26), ft-2 alone +0.29 (20/26), both +0.92 (26/26). The release's own loops selected these points, so these are upper estimates. On 300 unselected states written by stock Qwen, the release scored the copied call +1.23 nat higher (236 states higher, sign p 2.6e-24), given reasoning already copied.
- **ft-2 raised runaway reasoning.** At 9 frozen states (36 samples each; 8 selected by release runaways): stock 9, v1 13, stock + ft-2 20, release 22. Adding ft-2 to stock raised it at 6 states and lowered it at none (sign p 0.031).
- **No group B strength reached stock's copy rate while keeping the code gain.** With ft-2 and card sampling, strength 0 / 0.5 / 0.75 / 1 gave copy shares of 40 / 48 / 57 / 57% (stock 29%; measured on the speculative decode path, where 2.1's 24% was plain decoding) and kept −3.4 / 85.7 / 97.2 / 99.6% of group B's gain on B.

No build with group B met the pre-registered agent bar.

### 2.3 End of turn

**Stray `</think>`.** At a reply's end the model sometimes wrote a line-start `</think>` instead of `<|im_end|>`, then wrote the answer again with probability near 1; stock weights continue the same way once that text exists. Doubled replies in the history made later replies double. Runtime guard: a line-start `</think>` that closes no open thinking block ends the turn. Replaying 30 saved chat generations with the same seeds: repeated answers 8 → 0, token-cap hits 1 → 0, tokens 47,961 → 34,747, the rest byte-identical. A second guard closes thinking when ≥ 90% of the last 1,024 tokens end a 16-token sequence already in the trace. Both guards are in this repository's runtime.

**Weaker end of turn in the weights.** P(`<|im_end|>`) at 12 natural reply ends in 3 of the author's chat sessions: Qwen 0.968, v1 0.578, release 0.896. One measurement, n = 12, no test. Earlier figures (0.75, 0.91) came from a probe that added a blank line before each reply. Untested hypothesis: the code corpus never has `<|im_end|>` as a target.

### 2.4 What did not help

- **Card thinking preset, held-out tasks:** 5 loop runs with it vs 5 without (one-sided p 0.63), 115 vs 121 passed, 31 vs 14 s of agent time per run. On the loop-prone cells it cut loop runs 8 → 2 of 30 (p 0.040), but those cells informed the choice; with stock + ft-2 weights it gave 7 → 3 (p 0.149).
- **Think-loop guard on:** shorter runaways, same loop counts (15 runs: exact 4 vs 3, no-progress 5 vs 5).
- **No thinking budget:** loops remained (table in 2.1).
- **Group B retrained on Qwen's own chat answers plus code:** B 0.4544; first seed 18 of 27 passed with 1 runaway (stock 23); stopped.
- **Group B retrained adding 1,777 of Qwen's own agent steps** (one H200 run, about $3.5): 0 loop runs, B 0.4536, but 62 of 81 passed against a pre-set bar of 65 (stock 67), at 1.7x stock's agent time.
- **A LoRA on "move on" examples:** round 1 lowered the copy share at the 26 points from 63% to 53% (matched seeds, sign p 0.046); round 2, with 3.4x the data, from 68% to 57% (mean of two seed sets), not measurably better than round 1.
- **Refitting only the `<|im_end|>` output row:** on 86 held-out chat replies, raising P(end) from 0.852 to 0.955 cut replies reaching their natural end from 0.922 to 0.778.
- **Presence penalty over the current reply:** it does not reach a call copied from the previous step (one loop under presence 1.5: the same call in 34 of 41 steps).

### 2.5 Lessons

- **Test the weights first.** One swap, stock vs modified weights under the same agent, runtime and sampling, separated the causes, locally and without GPU spend. In this project two repair LoRAs had already been trained before that swap was run.
- **When fine-tuning a model that will act as an agent, run an agent evaluation per change.** Group B showed no paired drop with p < 0.05 on the benchmarks of section 1 yet cost 16 of 162 held-out agent passes (p 0.022) and raised copying. ft-2 kept passes near stock (132) and raised runaway reasoning.
- **Measure with guards off.** With guards on, the release had 0 loop runs in 81 held-out runs under either preset.
- **Check the harness's sampling against the model card**: 13-14 points of copying at the real loop points.

## 3. Results from building the model

### 3.1 Plain next-token training beat distillation from DeepSeek V4 Flash

8 new experts in each of the 40 layers, same 15.96M tokens of modern code (8,010 documents, 357 repositories), constant learning rate. Every arm started from the same earlier branch, which had been initialised from translated DeepSeek experts and trained on about 2.5M tokens with cross-entropy plus top-20 distillation; this limits the comparison. Teacher: DeepSeek's top-20 log probabilities. Vocabularies differ (129,280 vs 248,320), so each DeepSeek candidate was mapped to its first Qwen sub-token.

- MH (GPU): distillation 0.22-0.55% worse in 11 of 11 same-seed milestone pairs (plain seed range 0.15-0.21%).
- Mac (4-bit), 3 seeds: distillation worse on MH code by 0.17 / 0.23 / 0.37% and on B by 0.30 / 0.74 / 0.01%.

At 4M tokens on MH (GPU); plain = 3 seeds, spread 0.17%:

| channel | vs plain |
|---|---|
| top-20 distillation, weight 1 | +0.55% |
| top-20 distillation, weight 0.1, 2 seeds | +0.06% / −0.14% |
| train only on tokens where the teacher beats the student (Rho-1 style) | +2.27% |
| whole-span likelihood matching (ALM style) | +0.68% |

Hypothesis: first-sub-token mapping supervises only the first Qwen sub-token, where DeepSeek's alternatives collapse (`useState` and `useEffect` both map to `use`). The span-level method avoids this and was still behind (+0.68%, one seed), so the collapse is not the whole reason.

### 3.2 Expert transplant and representation mapping failed

- Linear CKA, best Qwen layer per DeepSeek layer: 0.66-0.85; debiased with the top 3 principal components removed: 0.50-0.67.
- Ridge map from Qwen's state to DeepSeek's FFN input, held-out R²: 0.09-0.38 (15 layer pairs). DeepSeek's router on the mapped state: top-6 recall 0.41-0.60 (chance 0.023).
- DeepSeek experts on mapped Qwen states vs their own: output cosine 0.24-0.51 (shuffled 0.04-0.09).
- An adapter trained so 16 DeepSeek experts reproduce their outputs (about 17K aligned positions): train cosine 0.81-0.82, held-out 0.47 and 0.31 (0.48 and 0.37 before training).
- New experts started from translated DeepSeek experts vs copies of Qwen's: 0.7283 vs 0.7300 bits/byte after the same training (0.2%; the full private held-out set, 14 documents of code and text).
- DeepSeek's advantage is spread like ordinary routing: 50/80/90% of advantage-weighted routing need 32/86/123 of 256 experts per layer (plain routing 30/91/132).
- DeepSeek's hyper-connections (mHC) in Qwen's top layers: 0.7584 vs 0.7572 bits/byte for a control adapter without them (14 documents); decode 89.2 vs 98.8 tok/s.

### 3.3 One expert in each of 40 layers vs concentrated capacity

4M tokens, same data:

| new capacity | parameters | MH vs Qwen (GPU) | B vs Qwen |
|---|---|---|---|
| 8 experts in each of the top 4 layers | 100M | −3.1% | −3.1% |
| 1 expert in each of 40 layers | 126M | −6.8% | −8.2% |

Spread over 40 layers did 2.2x better at similar size. Against 8 experts per layer (1B): equal on MH at 4M (0.2783 vs 0.2786-0.2789), worse on B (+0.27 / +0.47%) and PH (+1.9%). On the full corpus at 8M: MH 0.27568 (1 expert) vs 0.27626 (8 experts), single seeds, within 2x the seed spread; 8 experts kept PH (GPU) 1.1-1.8% better at every milestone. v1 uses 1 expert per layer and decodes at 97.2-97.4% of Qwen's speed without MTP; one 1,024-wide expert would add about 8.4% to bytes read per token.

### 3.4 What group B bought and what it cost

| bits/byte | Qwen | v1 | DeepSeek |
|---|---|---|---|
| B | 0.5170 | 0.4546 (−12.1%) | 0.4237 |
| MH (GPU) | 0.2987 | 0.2694 (−9.8%) | |
| G (GPU) | 0.9510 | 0.8514 (−10.5%) | |

v1 closes 67% of DeepSeek's lead on B; PH (GPU) stayed at 0.359-0.360. Benchmarks: no paired difference with p < 0.05 (section 1). Agent tasks: 118 vs 134 held-out passes (p 0.022) and 63% vs 38% copying at the real loop points (section 2).

### 3.5 Undertrained, or a limit of the recipe?

Two 48M-token runs on disjoint corpus halves (v1a = v1, v1b). Per doubling of tokens, v1a's MH fell 0.68 / 0.65 / 1.01 / 1.36% (the last step includes the learning-rate decay); B went 0.4715 (4M) → 0.4546 (48M). Per identifier class on B (bits per identifier; classes by document frequency in the 112,238-document corpus):

| identifier class | count | Qwen | v1a 4M → 48M | DeepSeek | lead closed | trend |
|---|---|---|---|---|---|---|
| in ≥ 20 public files | 1,096 | 4.035 | 3.641 → 3.469 | 3.265 | 74% | still falling |
| in 1-19 public files | 117 | 6.941 | 6.567 → 6.507 | 5.392 | 28% | flat |
| in no public file | 204 | 13.162 | 12.546 → 12.451 | 11.408 | 41% | flat after 4M |
| repeated within the file | 1,484 | 1.013 | 0.921 → 0.885 | 0.768 | 52% | falling slowly |

Public API knowledge is data-limited: still falling at 48M, from half the corpus. Project-specific names are a limit of the recipe: public code does not contain them, and attention stays frozen. One run per half; B has 8 files.

### 3.6 Averaging two half-trained models

v1a 0.4546, v1b 0.4588, element-wise average 0.4562: between the two. Averaging two runs on disjoint halves from one start did not combine what they learned. The halves differ by 0.9% on B and 0.15% on MH (0.26937 vs 0.26977).

### 3.7 Other approaches ruled out

- A second pass over a small corpus memorised it (training loss −15%, the new experts' strength ×4, gradient norm ×4); held-out PH and G got worse.
- New experts without a gate (zero-start output, strength 1) drifted under Adam: PH (GPU) 0.3603-0.3629 vs 0.3522 gated.
- Mac LoRA at learning rate 1e-4, top 4 layers: every held-out set worse (the 14-document private set +0.7 to +3.9%, G +1.4 to +4.0%, PH +0.6 to +2.9%).
- Pre-2023 public code: DeepSeek's lead there is mostly memorised files (PH code 0.185 vs Qwen 0.247); training on it moved code about 1%. On modern code DeepSeek leads by 15.0% (10 files).
- Pruning Qwen's experts: an expert's output predicted from the other 255 has per-layer median R² 0.00-0.07 over 5 sampled layers (maximum 0.45); removing the 25% least-used experts without retraining raised MH 7.9% and G 11.1%, removing 50% about 28%.
- A longer-memory architecture: DeepSeek's advantage on repeated identifiers is flat with distance (23-25% at every distance up to 3,000 characters).

## Limitations

- One machine (M5 Max, 36 GB); 4-bit MLX for everything except MH; no BF16 CUDA reference for the loop study.
- B is private and small (8 files, about 29 KB): differences under about 1% are noise, and it cannot be released.
- Single runs: v1a and v1b, the 8M capacity comparison, the Rho-1 and ALM arms, the 12M distillation comparison, the end-of-turn measure (n = 12), and the group B retrain with agent steps.
- Loop-study arms have 15 or 30 runs; the certification has 162 per arm, with 5 loop runs per release arm, 5 of the 10 on one cell.
- Agent tasks are synthetic. The 26 real loop points come from the author's sessions and were selected by the release's own loops.
- The pre-registration is a local file, not registered with a third party.
- Not tested: other harnesses than pi, other base models, other hardware.
- Several figures come from run summaries, not from kept raw output files: the stray `</think>` replay counts, the end-of-turn values, the GPU MH scores, most loop-study counts outside the certification arms, speeds, GPU costs and the LoRA figures.

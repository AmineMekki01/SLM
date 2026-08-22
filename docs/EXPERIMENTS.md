# Experiment registry

Results are appended only after commands, code revision, configuration, hardware, seed, token count, runtime, and raw metrics are saved. Failed and negative experiments remain in the record.

## Success criteria

The project is technically viable when:

1. A tiny model overfits one batch without NaNs.
2. The full configuration is below 50,000,000 trainable parameters.
3. A standard fixed-depth baseline trains reproducibly.
4. Recurrent depth improves at least one target metric under a fair comparison.
5. Multi-hypothesis prediction does not collapse and improves routing or model quality.
6. Adaptive routing improves the measured compute-quality frontier.

## Planned experiments

| ID | Question | Control | Variant | Status |
|---|---|---|---|---|
| E000 | Does the implementation learn at all? | Initial loss | Tiny model overfits one batch | Passed |
| E001 | Does recurrent depth help? | Nine unique-block path | Shared core with fixed 2–4 passes | Initial 1M-token screen negative |
| E002 | Does recurrence merely add FLOPs? | FLOP-matched unique-depth model | Recurrent model | Recurrence wins at matched FLOPs (E011 continued) |
| E003 | Does deterministic future prediction collapse? | Causal LM only | One future predictor | Initial 1M-token signal positive |
| E004 | Do multiple hypotheses avoid collapse? | One predictor | Four hard-assigned predictors | Staging prevents regression; no quality gain yet |
| E005 | Does future movement predict useful extra compute? | Token entropy/router baseline | Convergence routing | Initial convergence signal negative |
| E006 | Does adaptive depth improve the frontier? | Best fixed depth | Adaptive depth | Planned |
| E007 | Does QK normalization help at this scale? | No QK norm | QK norm | Planned |
| E008 | Does per-head gating help? | No gate | Per-head gate | Planned |
| E009 | What vocabulary size is best? | 8,192 | 4,096 and 16,384 | Deferred until backbone works |
| E010 | Does the STEM mixture improve tutoring data without excessive general loss? | General proxy corpus | Licensed STEM mixture | Initial tradeoff measured |

## Required metrics

- training and validation cross-entropy
- GSM8K, OpenBookQA, and ARC-Challenge accuracy — the primary targets now that the goal is a STEM tutor, not a competition submission
- HellaSwag, ARC-Easy, PIQA, and WinoGrande accuracy — general-competence sanity checks, to catch STEM specialization destroying broad language ability
- WikiText perplexity/bits-per-byte — optional general-literacy check only, no longer tied to any required eval domain
- average recurrent passes
- training and inference FLOPs estimate
- wall-clock training time
- peak accelerator memory
- prefill and decode tokens per second
- future-head utilization distribution
- future-head assignment entropy
- hidden-state effective rank
- candidate cosine similarity
- routing calibration: predicted need versus actual next-loop loss reduction

## Results

### E000 — one-block overfit

- Date: 2026-08-22
- Model: tiny MUSE configuration, one recurrent pass
- Parameters: under 1M; smoke model only
- Data: one 16-token block repeatedly sampled from `tests/fixtures/smoke_corpus.txt`
- Optimizer steps: 100
- Batch size: 8 identical sampled blocks
- Tokens processed: 12,800
- Device runtime: 3.42 seconds as reported by the training loop
- Initial causal loss: 5.768699
- Final causal loss: 0.004467
- Loss reduction: 5.764232
- Final gradient norm before clipping: 0.012194
- Result: passed; the causal path can memorize a batch and checkpoint successfully

The earlier whole-fixture smoke run ended at loss 1.9725 after 100 steps. It proved end-to-end learning but did not satisfy E000's one-batch definition, so it is not used as the E000 result.

### E001/E003/E004 — initial 1M-token proxy screen

Common setup:

- Date: 2026-08-22
- Model: 11.4M proxy, 4,096-token vocabulary, 320 hidden size
- Corpus: contamination-filtered FineWeb-Edu proxy split
- Training: 1,000 steps, batch 8, sequence length 128, 1,024,000 tokens
- Device: Apple MPS, FP32
- Validation: 145,923 next-token predictions from the fixed held-out split

| Variant | Params | Loops | Validation CE | Perplexity | Validation tokens/s |
|---|---:|---:|---:|---:|---:|
| Causal baseline | 11,403,136 | 1 | 5.093776 | 163.004 | 54,740 |
| Recurrent only | 11,403,136 | 2 | 5.096509 | 163.450 | 40,311 |
| Deterministic future | 11,340,736 | 2 | **5.087047** | **161.911** | 45,926 |
| Four futures, original weights | 11,403,136 | 2 | 5.260577 | 192.593 | 43,622 |

Interpretation:

- A second recurrent pass did not improve language modeling at equal token count and reduced throughput. E001 is not supported by this short run.
- Deterministic future prediction produced a small positive signal, but the parameter count differs slightly and the result requires a longer replicated run.
- Four hypotheses did not collapse: utilization was `[0.309, 0.229, 0.318, 0.144]`. However, the original auxiliary weights substantially damaged causal quality.
- The next E004 run delays auxiliary training until 20% of the run, warms it over another 20%, and reduces match/router/balance/diversity weights to `0.03/0.01/0.001/0.001`.
- No benchmark or superiority claim is justified from this screen.

### E004b — staged low-weight multi-future objective

- Same 1,024,000-token setup as the initial screen
- Auxiliary start: step 200
- Auxiliary warmup: steps 200–399
- Final match/router/balance/diversity weights: `0.03/0.01/0.001/0.001`
- Validation CE: 5.096470
- Perplexity: 163.444
- Hypothesis utilization: `[0.318, 0.145, 0.318, 0.219]`
- Result: staging removed the severe language-model regression and retained non-collapsed heads, but did not beat recurrence-only or the one-loop baseline

### E005 — routing-signal calibration

- Checkpoint: E004b
- Samples: 101,600 token transitions and 800 final-token examples
- Mean second-loop token-loss improvement: 0.02578 nats
- Fraction of tokens improved by the second loop: 54.81%

| Signal | Correlation with next-loop benefit | High-quartile benefit | Low-quartile benefit |
|---|---:|---:|---:|
| Future convergence (current router) | 0.0128 | 0.0272 | 0.0204 |
| Future candidate movement | 0.0081 | 0.0279 | 0.0287 |
| Future candidate spread | 0.0187 | 0.0333 | 0.0195 |
| Future-mode entropy | 0.0132 | 0.0311 | 0.0203 |
| Token entropy | -0.0303 | 0.0168 | 0.0314 |
| Output-logit JS movement | **0.1464** | **0.0652** | **0.0040** |

Result: recurrence has useful average computation, but the implemented future-convergence signal does not reliably identify it. Output-distribution movement is materially more predictive and is the next routing candidate. Adaptive-routing claims remain unsupported.

Note (2026-08-22): a `draft_js` signal (Jensen-Shannon movement of the low-rank draft head's output distribution between recurrent exits — the signal `forward_adaptive` actually gates on) was added to `routing_eval.py` but was registered without being computed, so `evaluate_routing` crashed on an empty tensor concat before producing any result. Fixed alongside a floating-point clamp in `routing.jensen_shannon_divergence` (could return values a hair below zero, e.g. `-4.9e-10`, which broke the `mean >= 0` invariant on the near-identical-distribution case).

### E005b — draft_js measured

The E005 checkpoint predates the draft head (it has no `draft_head.*` weights), so `draft_js` could not be evaluated against it. Retrained an equivalent proxy model with the current architecture and the `multi_future` ablation preset (adds `--draft-weight 0.05`), otherwise identical to E004b's config (1,024,000 tokens, 1,000 steps, loops=2, staged auxiliary start/warmup at step 200/200).

- Checkpoint: proxy, 1,024,000 tokens, draft head included (draft loss 6.12 at step 1000, not yet converged)
- Samples: 101,600 token transitions and 800 final-token examples
- Mean second-loop token-loss improvement: 0.02277 nats
- Fraction of tokens improved by the second loop: 54.62%

| Signal | Correlation with next-loop benefit | High-quartile benefit | Low-quartile benefit |
|---|---:|---:|---:|
| Future convergence | 0.0044 | 0.0247 | 0.0233 |
| Future candidate movement | 0.0047 | 0.0242 | 0.0239 |
| Future candidate spread | 0.0168 | 0.0314 | 0.0178 |
| Future-mode entropy | 0.0205 | 0.0298 | 0.0162 |
| Future-mode JS | 0.0027 | 0.0246 | 0.0236 |
| Token entropy | -0.0131 | 0.0164 | 0.0241 |
| **Draft-head JS movement (`draft_js`, current `forward_adaptive` gate)** | 0.0251 | 0.0319 | 0.0156 |
| Output-logit JS movement | **0.1227** | **0.0524** | **0.0070** |

Result: `draft_js` is not a good router. Its correlation (0.025) is close to the noise floor and its quartile separation (2.0x) is far weaker than `logit_js`'s (7.5x) — the signal `forward_adaptive` actually uses is a poor cheap proxy for the signal that is actually predictive. `logit_js` requires the full output distribution at every loop, which is exactly the cost adaptive routing is meant to avoid paying unconditionally, so it cannot be substituted in directly without undermining the point of routing. `forward_adaptive`'s fixed `threshold=0.01` (versus this run's `draft_js` mean of 0.020) has no calibration basis. Do not tune this threshold further; either find a cheaper signal that tracks `logit_js` better, or drop adaptive routing from quality claims until one is found.

### E005c — restricted-vocabulary logit movement and a linear probe

Two additions to `routing_eval.py`, tested on the same E005b checkpoint/data:

1. `topk_logit_js`: instead of a separately trained low-rank draft head, gather the top-32 rows (of 4,096) of the **tied** `lm_head` weight — chosen once per sequence from loop 1's draft prediction — and project the hidden state through just those rows at each loop. No new parameters; reuses weights the model already has.
2. `probe`: a linear regression (`torch.linalg.lstsq`, 80/20 train/held-out split, standardized features) fit on all eight signals plus `topk_logit_js`, to test whether combining weak/complementary signals beats any single one.

| Signal | Correlation | High-quartile benefit | Low-quartile benefit |
|---|---:|---:|---:|
| `topk_logit_js` (post-exit hidden state) | 0.1062 | 0.0496 | 0.0067 |
| `logit_js` (full vocab, for reference) | 0.1227 | 0.0524 | 0.0070 |
| Linear probe, all 9 signals (held-out) | **0.1308** | — | — |

Result: restricting to 32 of 4,096 vocab rows (0.8%) via the tied embedding recovers 86% of full-vocab `logit_js`'s correlation and nearly identical quartile separation, at a fraction of the compute and with zero extra parameters — a clear win over the trained `draft_js` bottleneck (0.025 correlation) for *offline measurement*. The fitted probe reaches 0.131, only marginally above `logit_js` alone (0.123): the probe's largest weight by far is on `logit_js` (0.0215; every other weight is under 0.006), meaning the other seven signals carry little information `logit_js` doesn't already have. Combining signals does not rescue the weak ones.

### E005d — the cheap proxy does not survive removing the exit blocks

`topk_logit_js` in E005c was computed from `output.hidden_states`, i.e. **after** the 3 exit blocks and final norm — the same transformation `lm_head` is trained to expect. But `forward_adaptive` only has the **pre-exit** recurrent hidden state cheaply available at each loop; running the exit blocks at every loop just to check whether to loop again would roughly double each loop's cost, defeating the purpose of routing. Added `topk_logit_js_pre_exit`, identical computation but reading `output.recurrent_hidden_states[-1]` (the state before exit blocks, newly exposed on `MUSEOutput`) instead.

| Signal | Correlation | High-quartile benefit | Low-quartile benefit |
|---|---:|---:|---:|
| `topk_logit_js` (post-exit) | 0.1062 | 0.0496 | 0.0067 |
| `topk_logit_js_pre_exit` (actually cheap) | **-0.0185** | 0.0190 | 0.0291 |
| Linear probe, all 10 signals (held-out) | 0.1308 | — | — |
| Linear probe, 7 genuinely cheap signals only (held-out) | **0.0371** | — | — |

("Cheap" = computable from what `forward_adaptive` already has per loop with no extra passes: `candidate_movement`, `candidate_spread`, `draft_js`, `future_convergence`, `future_mode_entropy`, `future_mode_js`, `topk_logit_js_pre_exit`. Excluded as not-cheap: `logit_js`, `topk_logit_js`, `token_entropy` — all three require the post-exit, full-vocab output.)

Result: the tied-embedding trick does not transfer to the pre-exit hidden state — the exit blocks are doing real representational work, not refinement, and skipping them turns the signal into noise (even slightly negative). Combining all seven genuinely cheap signals via the same linear probe only reaches 0.037 — better than any one of them alone (best individual cheap signal, `draft_js`, is 0.025) but far below what `logit_js` gets. This rules out "just combine what's already cheap" as a path to a good router: the ceiling for hand-picked or linearly-combined formulas on the current pre-exit representation is low, full stop. The bottleneck is not the choice of formula, it is that nothing during training shapes the pre-exit hidden state to carry "is more computation worth it" information. The indicated next step (already anticipated in `docs/ARCHITECTURE.md`) is a small value-of-computation head trained end-to-end against the measured benefit label, not another hand-crafted or linearly-combined signal.

### E005e — a trained value-of-computation head

Added `ValueHead` (a single `d_model -> 1` linear layer on the pre-exit recurrent hidden state, genuinely cheap: one extra loop's worth of a linear projection, no exit blocks). Trained end-to-end with an MSE regression loss against the real measured benefit (`previous_nll - nll`), computed during training only (one extra forward pass at `loops - 1`, discarded at inference). `forward_adaptive` now gates directly on this predicted value against `threshold`, replacing the `draft_js`/JS-divergence indirection entirely; `draft_head` is no longer involved in routing and keeps its original role (its own `draft_loss`, presumably a future speculative-decoding head).

Trained on the same proxy recipe as E004b/E005b (1,024,000 tokens, 1,000 steps, loops=2), with `--value-weight 0.1` added, staged from step 200 like the other auxiliary losses.

- `value_loss` (MSE, nats²) at step 1000: 0.0368
- `value_head` signal (E005-style eval): correlation 0.027, high/low quartile benefit 0.0222 / 0.0080 (2.8x separation)
- Same-run reference: `logit_js` 0.062, `topk_logit_js` 0.072, `draft_js` -0.001, `future_convergence` -0.007

Result: the mechanism works end-to-end (trains, doesn't crash, produces a signal correlated with real benefit using only cheap pre-exit computation) but is not yet better than `logit_js`/`topk_logit_js` in this single, short, single-seed run. The auxiliary loss was only active for the last ~800 of 1,000 steps, and the correlation numbers for every signal moved noticeably between this run and E005b/E005c/E005d on the *same recipe* (e.g. `logit_js` measured 0.06-0.15 across otherwise-identical training runs) — proxy scale (1M tokens, 1,000 steps) is too noisy for a single run to be conclusive about the value head specifically. Do not treat 0.027 as a ceiling; rerun with more steps/tokens before concluding the value head is worse than `logit_js`.

### E010 — initial STEM mixture screen

Common training setup matches the 1,024,000-token one-loop causal baseline. The STEM corpus combines FineWeb-Edu, FineMath-4+, GSM8K-train, OpenBookQA-train, and MUSE Solver v1 using the unchanged proxy tokenizer.

| Training corpus | Evaluation corpus | Validation CE | Perplexity |
|---|---|---:|---:|
| General | STEM held-out | 5.238440 | 188.376 |
| STEM mixture | STEM held-out | **4.856233** | **128.539** |
| General | General held-out | **5.093776** | **163.004** |
| STEM mixture | General held-out | 5.216966 | 184.374 |

Result: the STEM mixture strongly improves its target domain but causes an unacceptable general-domain regression at equal total tokens. The next data experiment must reduce STEM concentration or increase total training tokens rather than replacing general exposure.

### E011 — first full-scale (46.3M) baseline/recurrent/value-router screen

The first comparison ever run at full model scale (all prior E001-E010 results are on the 11.4M proxy model). Model config: full architecture (d_model 672, 9 unique + 3 recurrent blocks) with `vocab_size=4096` overridden to match the currently-ingested tokenizer (the 8,192-vocab target is still blocked on E009). 46,252,145 trainable parameters.

- Date: 2026-08-22
- Data: combined FineWeb-Edu proxy + STEM mixture, concatenated (`data/combined/prepared/train.bin`), 35,102,059 tokens available; each variant trained for 3,000 steps / 3,072,000 tokens (one seed, ~8.7% of one epoch — not a full epoch)
- Sequence length: 128, batch size: 8, precision: float32, device: Apple M5 Pro (MPS)
- Wall time: `baseline-loop1` 338s, `recurrent-loop2` 425s, `value-router` 578s
- Evaluation: held-out validation on the original FineWeb-Edu-proxy validation split (147,086 tokens, unchanged across all three for a like-for-like comparison), via `muse-validate`

| Variant | Loops | Cross-entropy | Perplexity | vs baseline |
|---|---:|---:|---:|---:|
| `baseline-loop1` | 1 | 4.4435 | 85.07 | — |
| `recurrent-loop2` | 2 | 4.4321 | 84.11 | -1.1% |
| `value-router` (+multi-future+draft+value, staged) | 2 | 4.4308 | 84.00 | -1.2% |

Result: recurrence produces a real, if modest, held-out win at full scale (-1.1% perplexity) — this **reverses** the negative E001 proxy-scale screen (11.4M model, 1M tokens), which found no benefit. Adding the staged auxiliary losses (multi-future + draft + value head) on top adds a further small improvement rather than the regression seen in early unstaged proxy runs. `mean_convergence_score` stayed near-zero for all three (0, 0.0052, 0.0031), consistent with the E005 series — the routing signal is not where this win comes from.

This is not yet a supported architectural claim on its own: single seed, no significance testing, and `recurrent-loop2` does strictly more compute per token than `baseline-loop1`, so this result alone cannot separate "recurrence is architecturally special" from "more FLOPs of any kind helps here." E002 (below) closes that gap.

### E002 — FLOP-matched unique-depth control

Same question as the table above: is `recurrent-loop2`'s win just extra FLOPs, or does weight-sharing itself matter? Built a control with the identical per-token compute (3 entry + 6 recurrent-position + 3 exit = 12 block-passes, matching `recurrent-loop2`'s 3 entry + 3 recurrent x2 loops + 3 exit = 12) but with **no weight sharing** — 6 independently-initialized recurrent-position blocks run once each (`n_recurrent_layers=6`, `loops=1`) instead of 3 blocks reused twice. This necessarily has more parameters than the recurrent model (nothing is shared), which is expected and is the whole point: recurrence's value proposition is fewer parameters at matched compute, not fewer FLOPs.

Same recipe as E011 (3,000 steps, 3,072,000 tokens, combined data, no auxiliary losses, same held-out validation split):

| Variant | Params | Loops | Block-passes/token | Cross-entropy | Perplexity |
|---|---:|---:|---:|---:|---:|
| `baseline-loop1` | 46,252,145 | 1 | 9 | 4.4435 | 85.07 |
| `flop-matched-unique-depth` | 60,505,601 | 1 | 12 | 4.4477 | 85.43 |
| `recurrent-loop2` | 46,252,145 | 2 | 12 | 4.4321 | **84.11** |

Result: at **matched compute** (12 block-passes/token), the recurrent model beats the unique-depth control by -1.55% perplexity (85.43 -> 84.11) — despite the control having 31% more parameters. The unique-depth control is even slightly worse than the 9-block-pass `baseline-loop1`, suggesting the extra fresh unique depth was hard to optimize well in only 3,000 steps, single seed. E002's question is answered in favor of recurrence: this is not just "more FLOPs helps" — weight-sharing itself is doing something a same-compute, more-parameter, non-shared alternative doesn't get for free. This is now the strongest evidence in the project for the core architectural bet, and the first result to make it out of "planned" using real full-scale numbers. Still single-seed; a second seed would strengthen the claim further, but this is no longer an unsupported architectural hunch.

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
| E002 | Does recurrence merely add FLOPs? | FLOP-matched unique-depth model | Recurrent model | Planned |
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
- WikiText word perplexity, byte perplexity, and bits per byte until organizers clarify the official metric
- HellaSwag, ARC-Easy, PIQA, and WinoGrande accuracy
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

Note (2026-08-22): a `draft_js` signal (Jensen-Shannon movement of the low-rank draft head's output distribution between recurrent exits — the signal `forward_adaptive` actually gates on) was added to `routing_eval.py` but was registered without being computed, so `evaluate_routing` crashed on an empty tensor concat before producing any result. Fixed alongside a floating-point clamp in `routing.jensen_shannon_divergence` (could return values a hair below zero, e.g. `-4.9e-10`, which broke the `mean >= 0` invariant on the near-identical-distribution case). `draft_js` has no measured correlation yet — E005 needs a rerun to add it to the table above before the `forward_adaptive` threshold can be considered calibrated rather than guessed.

### E010 — initial STEM mixture screen

Common training setup matches the 1,024,000-token one-loop causal baseline. The STEM corpus combines FineWeb-Edu, FineMath-4+, GSM8K-train, OpenBookQA-train, and MUSE Solver v1 using the unchanged proxy tokenizer.

| Training corpus | Evaluation corpus | Validation CE | Perplexity |
|---|---|---:|---:|
| General | STEM held-out | 5.238440 | 188.376 |
| STEM mixture | STEM held-out | **4.856233** | **128.539** |
| General | General held-out | **5.093776** | **163.004** |
| STEM mixture | General held-out | 5.216966 | 184.374 |

Result: the STEM mixture strongly improves its target domain but causes an unacceptable general-domain regression at equal total tokens. The next data experiment must reduce STEM concentration or increase total training tokens rather than replacing general exposure.

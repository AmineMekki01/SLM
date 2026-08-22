# Progress log

## 2026-08-22

### Decisions

- Selected working name MUSE-49M: Multi-hypothesis Uncertainty-guided Shared-depth Edge Language Model. The name is unrelated to Meta's and Google's existing Muse model names; the collision was reviewed and accepted as a project acronym.
- Kept causal next-token prediction as the primary objective because the competition evaluates autoregressive perplexity and multiple-choice likelihood.
- Rejected pure text JEPA as the main model because deterministic future-latent regression is poorly matched to multimodal language continuations.
- Rejected an LFM2 clone because its main advantage depends on proprietary search/training infrastructure, larger scales, and distillation that this competition forbids.
- Chose a nine-unique-block transformer with a three-block recurrent core and a target below 49.5M parameters.
- Chose staged implementation: baseline first, recurrence second, future hypotheses third, adaptive routing fourth.
- **Dropped the competition target entirely, and everything tied to it** (user decision, later in the same day): the official WikiText-103 eval-domain alignment, the `lm-evaluation-harness`-revision/organizer-confirmation questions, and the anti-distillation/synthetic-data restriction on training corpora all no longer apply. This supersedes the two competition-driven decisions above (causal-LM-for-the-competition-metric, and rejecting distillation because "this competition forbids" it — the model choice itself still stands, just not for that reason). New goal: the best possible 40-60M-parameter model at science/math/physics that explains concepts pedagogically, like a teacher — not a competition submission. Corpus policy in `docs/DATA.md` rewritten accordingly; teacher-model-distilled/synthetic STEM data (Cosmopedia, MathX-5M, Nemotron-Science-v1, MegaScience, filtered NuminaMath-CoT) is now in scope, curated for relevance to the pedagogy goal rather than excluded for provenance.

### Environment

- Workspace began empty.
- Initialized a Git repository.
- Selected Python 3.12, `uv`, PyTorch, and pytest.

### Implemented and verified

- Created the Python 3.12 `uv` project with pinned core, test, and optional evaluation dependencies.
- Implemented grouped-query causal attention, RoPE, QK normalization, per-head gates, SwiGLU blocks, tied embeddings, and shared recurrent depth.
- Measured the full configuration at 48,698,832 trainable parameters.
- Implemented four-branch future-span prediction, hard assignment, router supervision, balance/diversity losses, utilization, and effective-rank diagnostics.
- Implemented future-mode entropy and Jensen-Shannon convergence routing with sequence-level adaptive exit.
- Implemented byte-level BPE training, corpus normalization, exact deduplication, deterministic splits, buffered curriculum ordering, contamination shingles, and memory-mapped token blocks.
- Implemented deterministic training, WSD scheduling, staged auxiliary losses, CUDA FP16 scaling, activation checkpointing, atomic checkpoints, resume, manifests, and JSONL metrics.
- Implemented the `lm-evaluation-harness` adapter, rolling likelihood, generation, fixed-loop evaluation, local validation, routing calibration, and controlled ablation configurations.
- Implemented provenance-preserving Hugging Face ingestion and export of 5,481 benchmark contamination references.
- Prepared a 14.43M-token FineWeb-Edu control corpus and a 20.67M-token licensed STEM mixture with the same tokenizer.
- Implemented and verified MUSE Solver v1 with 10,000 deterministic math/physics examples; no teacher model is involved.
- Added human-written GSM8K-train and OpenBookQA-train plus a human-origin FineMath-4+ sample for STEM experiments.
- Fixed a PyTorch device-transfer bug caused by naming the RoPE helper `_apply`, an MPS SVD limitation, and deterministic `K=1` validation handling.
- Passed 32 automated tests.
- Passed E000 one-block overfit: loss 5.768699 to 0.004467 in 100 steps.
- Completed initial E001/E003/E004/E005/E010 proxy screens; all positive and negative results are recorded in `docs/EXPERIMENTS.md`.
- Found and fixed `routing_eval.py`: a `draft_js` signal was registered in `evaluate_routing`'s output dict but never computed, so the function crashed with `RuntimeError: torch.cat(): expected a non-empty list of Tensors` on every call. Added the missing Jensen-Shannon divergence line between consecutive draft-head distributions and updated the corresponding test's expected signal set.
- Found and fixed `routing.jensen_shannon_divergence`: float roundoff let it return values slightly below zero (e.g. `-4.9e-10`) for near-identical distributions, which is mathematically impossible for JS divergence and broke a `mean >= 0` test invariant. Clamped at the source function rather than at each of its four call sites (`logit_js`, `future_mode_js`, `draft_js`, `convergence_score`).
- Noticed `docs/ARCHITECTURE.md`'s adaptive-recurrence description was stale: `forward_adaptive` actually stops on draft-head JS divergence (`draft_js`), not the future-mode convergence score the doc described. Corrected.

- Reran E005 (E005b, `docs/EXPERIMENTS.md`) with `draft_js` included. Required retraining: every existing checkpoint predates the draft head and could not load into the current model. `draft_js` correlation is 0.025 with 2x quartile separation — weak, close to `future_convergence`'s ~0.004-0.013 and far below `logit_js`'s 0.12-0.15 with 7.5x separation. `forward_adaptive`'s routing signal is confirmed to be a poor proxy for the one that actually predicts benefit.
- E005c: added a `topk_logit_js` signal that projects through the top-32 rows of the tied `lm_head` weight (no new parameters) instead of the trained draft head. Recovers 86% of `logit_js`'s correlation (0.106 vs 0.123). Also added a linear probe combining all signals — only reaches 0.131, barely above `logit_js` alone, meaning the other signals carry little extra information.
- E005d: exposed `MUSEOutput.recurrent_hidden_states` (the pre-exit-block hidden state per loop) and tested `topk_logit_js` on it instead of the post-exit state `forward_adaptive` could actually afford to use cheaply. Correlation dropped to **-0.019** — noise. The exit blocks (3 transformer layers + norm) are load-bearing for the tied output projection to mean anything; skipping them breaks the signal. A probe over every genuinely-cheap (pre-exit) signal tops out at 0.037. This rules out hand-crafted-or-combined formulas on the current representation as a path to a good router — the representation itself doesn't carry the needed information yet.
- Rechecked the full-model parameter count (49,266,801) after `draft_head` and `value_head` were added — the "48,698,832" figure logged above predates both and is stale; still under the 50M limit with 733,199 to spare. Also ran the first-ever smoke test of the *full* model config (not proxy/tiny): 20 steps, loops=2, all auxiliary losses including `value_weight` active, no crash, loss falling, ~2,960 tok/s on the M5 Pro.
- E005e: implemented `ValueHead` (`d_model -> 1` linear on the pre-exit hidden state), trained end-to-end via `objectives.value_objective` against the real measured benefit label (one extra forward pass at `loops - 1`, training-time only, never at inference). Wired into `train.py` (`--value-weight`), `ablations.py` (`value-router` preset), and `forward_adaptive`, which now gates directly on the predicted value instead of `draft_js`/JS-divergence. First proxy run: `value_loss` 0.0368, `value_head` correlation 0.027 — mechanism works, result not yet conclusive (same-recipe reruns show `logit_js` alone swinging 0.06-0.15 at this scale). Measured training cost: +22% wall time on the M5 Pro for the extra forward pass (92s to 112s for 1,000 steps / 1,024,000 tokens, proxy 11.4M-parameter model).

- Ran the first full-scale (46.3M-parameter) comparison (E011, `docs/EXPERIMENTS.md`): `baseline-loop1` vs `recurrent-loop2` vs `value-router`, 3,000 steps / 3,072,000 tokens each, combined FineWeb-Edu+STEM data (35,102,059 tokens available, concatenated into `data/combined/prepared/train.bin`), held-out validation on the original proxy validation split. Recurrence won by -1.1% perplexity (85.07 → 84.11) — this **reverses** the negative proxy-scale E001 screen. The staged auxiliary losses add a further small -0.1pp on top (84.11 → 84.00), not a regression. Wall time on the M5 Pro: 338s / 425s / 578s respectively.
- Ran E002 (FLOP-matched unique-depth control), same recipe as E011: a 60.5M-parameter, no-weight-sharing model with the same per-token compute as `recurrent-loop2` (12 block-passes) scored 85.43 perplexity — *worse* than both `baseline-loop1` (85.07, fewer FLOPs) and clearly worse than `recurrent-loop2` (84.11, same FLOPs, fewer params). Recurrence's E011 win is not just extra FLOPs — weight-sharing itself is adding value beyond what a bigger non-shared model gets at the same compute. This is the strongest evidence yet for the core architectural bet, single-seed caveat aside.

### Next

- Get a second seed on the E011/E002 comparison to strengthen the recurrence-beats-FLOP-matched-control result before relying on it in any writeup — currently single-seed.
- Rerun the value-head training with more steps/tokens (proxy scale first — it's cheap) before judging whether `value_head` beats `logit_js`; one short single-seed run is not conclusive given the measured run-to-run noise on this recipe.
- Replace or augment the weak future-convergence router using the measured output-distribution-movement signal.
- Reduce the STEM mixture concentration or increase total exposure to retain general-domain quality (re-evaluate once the newly-approved pedagogy-focused corpora are mixed in — the mixture target has changed).
- Ingested and prepared the Cosmopedia pedagogy corpus (`openstax`+`khanacademy`+`auto_math_text`, 20MB cap each, `docs/DATA.md`): 19,140,950 train tokens / 182,697 validation tokens, same 4,096-vocab tokenizer, contamination-scanned. Total tokens now available across all corpora: ~54.2M (14.4M FineWeb-Edu + 20.7M STEM + 19.1M Cosmopedia).
- Next data step: ingest Nemotron-Science-v1/MegaScience/MathX-5M/filtered NuminaMath-CoT, then rerun the mixture hypothesis from `docs/DATA.md` at the larger combined token budget.
- Confirmed the `lm-evaluation-harness` adapter actually works end-to-end for the first time in this project (never exercised before): both loglikelihood tasks (OpenBookQA, ARC-Easy) and generation-based tasks (GSM8K) ran successfully via `muse-evaluate` against the `value-router` checkpoint. Results at these tiny sample limits (n=5-20) are near chance/near-zero as expected for a 3,000-step, no-Cosmopedia checkpoint — not a real measurement, just infrastructure validation. This is the metric that actually reflects the STEM-tutor goal; everything measured before this was perplexity, a proxy.
- Concatenated all three train splits into `data/combined-v2/prepared/train.bin` (54,243,009 tokens, ~103MB) and added `configs/full-4096vocab.json` (the vocab=4096 model-config override used for every full-scale run so far) to the repo so both travel with the project. Prepared for transfer to the RTX 3060 machine for a real (non-screen-scale) training run.

### Risks being monitored

- recurrent compute may improve reasoning while hurting perplexity
- future predictors may collapse to one mode
- routing overhead may erase theoretical savings
- a 40-60M model may remain data-limited despite architectural improvements
- mixing in large teacher-distilled corpora risks diluting the pedagogical/STEM signal per parameter if not curated for relevance (see E010's STEM-vs-general tradeoff, which generalizes)
- `forward_adaptive` now gates on the trained `value_head` (E005e); its first measured correlation (0.027) is not yet shown to beat `logit_js`, so the `threshold=0.01` default is still uncalibrated

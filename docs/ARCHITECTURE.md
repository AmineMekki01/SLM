# MUSE-49M architecture

## Research hypothesis

A causal language model can use its own uncertainty about several plausible future-span representations to decide whether additional shared-depth computation is useful. This may allocate compute more meaningfully than a router trained only to select a depth.

This is a hypothesis, not a result.

## Full-size target

| Item | Value |
|---|---:|
| Vocabulary | 8,192 byte-fallback BPE tokens |
| Hidden size | 672 |
| Unique blocks | 9 |
| Block layout | 3 entry, 3 recurrent, 3 exit |
| Recurrent passes | 1 to 4 |
| Query heads | 12 |
| Key/value heads | 3 |
| Head size | 56 |
| SwiGLU hidden size | 1,792 |
| Context length | initially 512; increase only after evidence |
| Position representation | RoPE |
| Normalization | pre-RMSNorm plus QK normalization |
| Embedding/output weights | tied |
| Future hypotheses | 4 |
| Future latent rank | 128 |

The implementation calculates **49,266,801 trainable parameters** for the current full configuration (rechecked 2026-08-22, after `draft_head` and `value_head` were added — the previous 48,698,832 figure predated both and was stale). This is the authoritative count for the current code revision and leaves 733,199 parameters below the hard limit. It must be rechecked after every architectural change.

## Data flow

1. Token and rotary position representations enter three unique causal transformer blocks.
2. A three-block core is applied one to four times with shared parameters.
3. Four future-span hypotheses and their probabilities are computed at every recurrent exit.
4. Three unique exit blocks produce token logits through the tied embedding matrix.
5. Fixed-depth mode always performs the requested number of loops.
6. Adaptive mode exits when further latent computation appears unproductive.

## Transformer block

Each block uses:

- pre-normalization
- grouped-query causal self-attention
- RoPE on queries and keys
- QK RMS normalization
- per-query-head output gating
- residual connection
- pre-normalized SwiGLU feed-forward network
- residual connection

Attention and feed-forward projections omit biases unless an ablation demonstrates a benefit.

## Multi-hypothesis future prediction

At selected positions, the future target is a normalized, stop-gradient aggregate of causal hidden states from a later span in the same sequence. No external teacher or pretrained encoder is used.

A shared low-rank projection and four predictor branches produce candidate future representations. Hard or soft nearest-candidate assignment trains the candidate that best matches the observed continuation. The objective also needs measured anti-collapse terms:

- balanced candidate utilization
- candidate diversity
- representation effective rank

These terms must be independently ablated. They will not be retained merely because they sound theoretically attractive.

## Adaptive recurrence

`MUSEModel.forward_adaptive` currently gates on Jensen-Shannon divergence between the low-rank draft head's softmax output at consecutive recurrent exits (`draft_js`), not the future-mode convergence score the original design used. It stops once this score falls at or below a fixed `threshold` (default 0.01, only after `min_loops` passes). The future-mode convergence score (`normalized entropy x JS movement of future-mode probabilities`, implemented as `routing.convergence_score`) is still computed and evaluated by `routing_eval.py` but is no longer wired into `forward_adaptive`.

High entropy alone is insufficient because linguistic ambiguity can be irreducible. The implementation makes one decision per recurrent exit, driven by the final-token draft distribution; token-level sparse execution remains deferred.

E005 found that the future-convergence score has only ~0.01 correlation with actual next-loop token-loss improvement and is therefore not accepted as a router. Jensen-Shannon movement of the full output token distribution (`logit_js`) reached the highest measured correlation (0.12-0.15 across runs) and separated high-benefit from low-benefit quartiles far more clearly than any other measured signal. `draft_js` — the signal `forward_adaptive` actually uses — was measured in E005b at only 0.025 correlation and 2x quartile separation, close to the noise floor and much weaker than `logit_js`.

E005c/E005d (`docs/EXPERIMENTS.md`) chased this down further. Restricting the output projection to the top-32 (of 4,096) vocab rows via the **tied** `lm_head` weight (no new parameters) recovers 86% of `logit_js`'s correlation when applied to the post-exit hidden state — a genuinely good, cheap-in-parameters signal. But it only works on the post-exit, post-final-norm hidden state; the same computation on the pre-exit recurrent hidden state (`recurrent_hidden_states`, the only thing actually available per loop inside `forward_adaptive` without an extra pass through the exit blocks) scores **-0.019** — noise. The exit blocks are doing real representational work the tied output projection depends on, not cosmetic refinement, and skipping them to save compute breaks the signal. A linear probe combining every signal that genuinely is available pre-exit (`candidate_movement`, `candidate_spread`, `draft_js`, `future_convergence`, `future_mode_entropy`, `future_mode_js`, and the pre-exit top-k signal) still only reaches 0.037 held-out correlation — a real but small improvement from combining, and nowhere near `logit_js`'s 0.12.

Conclusion: no hand-crafted or linearly-combined formula on the current pre-exit representation is going to be a good router, because nothing during training currently shapes that representation to carry "is more computation worth it" information. The current `threshold=0.01` default in `forward_adaptive` has no calibration basis and should not be tuned further. The next design must supervise a small value-of-computation head end-to-end against the measured benefit label (`previous_nll - nll`) rather than search for another parameter-free proxy — that search is now exhausted, not merely incomplete.

**Implemented (E005e).** `MUSEModel.value_head` is a single `d_model -> 1` linear layer applied to the pre-exit recurrent hidden state at every loop (`MUSEOutput.value_predictions`), genuinely cheap at inference. During training, when `ObjectiveWeights.value > 0` and `loops >= 2`, one extra forward pass at `loops - 1` supplies the real benefit label (`previous_nll - nll`, stop-gradient) that `value_head`'s prediction is regressed against (`objectives.value_objective`); this cost is paid only during training, never at inference. `forward_adaptive` now stops when `value_head`'s prediction at the final position falls at or below `threshold`, replacing the `draft_js`/JS-divergence gate entirely. `draft_head` no longer participates in routing and keeps its original role (trained via its own `draft_loss`).

First measured result (E005e, single short proxy run): `value_head` correlation 0.027, better than the weakest cheap signals but not yet better than `logit_js`/`topk_logit_js` measured the same run. Not conclusive — proxy-scale single runs show real run-to-run noise (E005b through E005e used the same recipe and `logit_js` alone moved between 0.06 and 0.15). More steps/tokens are needed before judging whether this closes the gap.

Fixed-depth evaluation remains mandatory. Adaptive-routing quality claims are suspended until a signal demonstrates useful calibration. Adaptive execution still requires at least two hypotheses and two recurrent passes in the current implementation.

## Losses

The primary loss is next-token cross-entropy. Optional losses are added incrementally:

1. cross-entropy at the final recurrent exit
2. auxiliary cross-entropy at earlier exits
3. future-hypothesis matching
4. hypothesis balancing/diversity
5. compute penalty for adaptive routing

Every auxiliary coefficient begins at zero in the baseline configuration.

## Small verification model

Tests and smoke experiments use the same code with a tiny configuration. The first success condition is overfitting one short batch. Scaling is forbidden until that succeeds and gradients, masks, cache behavior, and parameter counting are tested.

## Deployment target

The eventual target is local phone execution with quantized weights. Deployment work starts only after a model beats or meaningfully matches controlled baselines. Weight size alone is not runtime memory; KV cache, activations, tokenizer, and runtime overhead must all be reported.

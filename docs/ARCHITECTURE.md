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

The implementation calculates **48,698,832 trainable parameters** for the current full configuration, including tied embeddings/output weights and the future predictor. This is the authoritative count for the current code revision and leaves 1,301,168 parameters below the hard limit. It must be rechecked after every architectural change.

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

E005 found that the future-convergence score has only 0.0128 correlation with actual next-loop token-loss improvement and is therefore not accepted as a router. Jensen-Shannon movement of the full output token distribution (`logit_js`) reached 0.1464 correlation and separated high-benefit from low-benefit quartiles more clearly than any other measured signal. `draft_js` — the signal `forward_adaptive` actually uses — was added to `routing_eval.py` on 2026-08-22 but its correlation has not yet been measured (the harness had a bug that crashed before producing a result; see `docs/PROGRESS.md`). Until E005 is rerun with `draft_js` included, the 0.01 threshold in `forward_adaptive` is an unvalidated guess, not a calibrated value.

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

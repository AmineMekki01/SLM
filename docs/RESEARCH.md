# Research position

Last reviewed: 2026-08-22

## Proposed contribution

MUSE-49M studies future-hypothesis-guided adaptive latent computation in a causal language model below 50 million trainable parameters. The name expands to Multi-hypothesis Uncertainty-guided Shared-depth Edge and is unrelated to Meta's Muse model family or Google's Muse image model.

The intended novelty is not grouped-query attention, recurrent depth, JEPA, or mixture prediction individually. It is the use of convergence among multiple predicted future-span representations to control recurrent computation while preserving ordinary autoregressive likelihood training.

A literature search has not established global novelty. The claim must remain narrow and must be revised if closer prior work is found.

## Closest work

### Mixture-of-Recursions

Reuses shared transformer layers and dynamically routes tokens to recursion depths. MUSE differs by supervising its routing signal through observed future-span modes and by testing predictive convergence rather than directly predicting a depth.

- https://proceedings.neurips.cc/paper_files/paper/2025/file/8b08bbf8b420faa6eeb4020720582ec7-Paper-Conference.pdf

### Looped language models and LoopFormer

Demonstrate parameter-shared latent depth and variable inference budgets. MUSE adds multi-hypothesis semantic future prediction as the proposed compute-control signal.

- https://arxiv.org/html/2510.25741
- https://arxiv.org/html/2602.11451

### JEPA paradox in language

Argues that deterministic text-latent prediction tends toward centroid degeneracy because valid linguistic continuations are multimodal. This motivates predicting several candidate futures rather than one.

- https://arxiv.org/html/2607.23531

### MoP-JEPA

Uses hard-assigned predictor mixtures for stochastic world-model transitions. MUSE adapts the multi-successor principle to causal text and couples future-mode convergence to recurrent depth.

- https://arxiv.org/html/2607.05238

### Adaptive multi-token prediction

Adjusts discrete future-token prediction horizons using entropy. MUSE instead predicts latent future spans and changes internal recurrent depth.

- https://arxiv.org/html/2608.00434

### LFM2

Uses hardware-searched gated short convolutions and grouped-query attention for edge inference. MUSE does not claim to reproduce or outperform LFM2 kernels; its focus is adaptive reasoning within a self-imposed 40-60M-parameter budget.

- https://www.liquid.ai/research/lfm2-technical-report

## Novelty boundary

Claims allowed before experiments:

- the implementation is trained from random initialization
- it remains below the measured parameter cap
- it predicts multiple future-span representations
- it uses their convergence as an adaptive-depth signal

Claims requiring evidence:

- better perplexity
- better reasoning
- better compute-quality tradeoff
- less collapse than a deterministic future predictor
- faster or more energy-efficient phone execution

## Open research questions

1. Do recurrent passes improve the required commonsense benchmarks at this scale?
2. Do multiple latent predictors specialize, or does one dominate?
3. Does future-mode movement predict whether another loop will reduce language-model loss?
4. Is the routing overhead smaller than the compute it saves?
5. Does the auxiliary objective improve representations while preserving perplexity?
6. Does an 8,192-token vocabulary provide the best capacity/sequence-length tradeoff?
7. Does the pedagogy-focused mixture (Cosmopedia + curated reasoning traces, `docs/DATA.md`) measurably improve GSM8K/OpenBookQA/ARC-Challenge accuracy over the general+STEM-web mixture, without destroying HellaSwag/PIQA/WinoGrande?
8. What does "explains well, like a teacher" actually mean as a measurable target — accuracy on STEM benchmarks alone, or something closer to output quality/style that needs a rubric or LLM-judge eval?

# Progress log

## 2026-08-22

### Decisions

- Selected working name MUSE-49M: Multi-hypothesis Uncertainty-guided Shared-depth Edge Language Model. The name is unrelated to Meta's and Google's existing Muse model names; the collision was reviewed and accepted as a project acronym.
- Kept causal next-token prediction as the primary objective because the competition evaluates autoregressive perplexity and multiple-choice likelihood.
- Rejected pure text JEPA as the main model because deterministic future-latent regression is poorly matched to multimodal language continuations.
- Rejected an LFM2 clone because its main advantage depends on proprietary search/training infrastructure, larger scales, and distillation that this competition forbids.
- Chose a nine-unique-block transformer with a three-block recurrent core and a target below 49.5M parameters.
- Chose staged implementation: baseline first, recurrence second, future hypotheses third, adaptive routing fourth.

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

### Next

- Rerun E005 routing-signal calibration now that `draft_js` is fixed; compare its correlation against `future_convergence` and `logit_js` before trusting or tuning `forward_adaptive`'s fixed 0.01 threshold.
- Replace or augment the weak future-convergence router using the measured output-distribution-movement signal.
- Replicate promising deterministic-future and staged multi-future results at a larger token budget.
- Reduce the STEM mixture concentration or increase total exposure to retain general-domain quality.
- Confirm the official WikiText dataset/metric, synthetic-data policy, and harness revision with organizers.
- Make a first Git commit; the repository has no commits yet and everything so far is untracked.

### Risks being monitored

- recurrent compute may improve reasoning while hurting perplexity
- future predictors may collapse to one mode
- routing overhead may erase theoretical savings
- a 50M model may remain data-limited despite architectural improvements
- tokenizer-dependent perplexity may make official comparison ambiguous
- `forward_adaptive` gates on `draft_js` with an unvalidated fixed threshold; no correlation measurement exists for this signal yet

# Project instructions

- Use Python 3.12 through `uv`.
- Install core and development dependencies with `uv sync`.
- Install benchmark dependencies with `uv sync --extra eval`.
- Run the full test suite with `uv run pytest -q`.
- Keep `docs/ARCHITECTURE.md`, `docs/RESEARCH.md`, `docs/EXPERIMENTS.md`, `docs/DATA.md`, `docs/COMPUTE.md`, and `docs/PROGRESS.md` synchronized with architectural decisions and measured results.
- Treat unmeasured quality and efficiency statements as hypotheses.
- Never train from pretrained weights or use teacher distillation; GIBC Track 01 requires random initialization.
- Keep the authoritative trainable-parameter count below 50,000,000, including embeddings and output head.
- Do not add training data until its source, license, split, deduplication, and contamination status can be recorded.

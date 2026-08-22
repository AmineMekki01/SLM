# MUSE-49M

MUSE-49M is a from-scratch causal language-model research project for the GIBC V2 50-million-parameter track.

The hypothesis is that a small recurrent-depth model can allocate computation more effectively by predicting multiple plausible future-span representations and continuing its shared reasoning core only while those predictions are still changing.

## Status

Early implementation. No quality or efficiency claim is considered validated until a controlled experiment records it in `docs/EXPERIMENTS.md`.

## Project records

- `docs/ARCHITECTURE.md`: current model specification and parameter budget
- `docs/RESEARCH.md`: literature position, novelty boundary, and open questions
- `docs/EXPERIMENTS.md`: experiment registry, controls, metrics, and results
- `docs/DATA.md`: corpus provenance, licenses, splits, and contamination status
- `docs/COMPUTE.md`: hardware, budget, memory controls, and run allocation
- `docs/PROGRESS.md`: chronological implementation log and next actions

## Development

```bash
uv sync --extra eval
uv run pytest -q
```

Prepare local text or JSONL data:

```bash
uv run muse-prepare --input corpus.jsonl --output-dir data/prepared
```

Train from random initialization:

```bash
uv run muse-train --train-bin data/prepared/train.bin --run-dir runs/baseline
```

Run controlled ablations:

```bash
uv run muse-ablate --train-bin data/prepared/train.bin --run-root runs/ablations
```

Evaluate fixed recurrent depths through `lm-evaluation-harness`:

```bash
uv run muse-evaluate \
  --checkpoint runs/baseline/checkpoint.pt \
  --tokenizer data/prepared/tokenizer.json \
  --loops 1 2 3 4 \
  --output runs/baseline/evaluation.json
```

## Competition constraints

- At most 50,000,000 trainable parameters, including embeddings and output head
- All model weights trained from scratch
- No initialization from pretrained weights and no knowledge distillation
- Required evaluation: HellaSwag, ARC-Easy, PIQA, WinoGrande, and held-out WikiText-103 perplexity

## License

A license will be selected before publishing the repository. Third-party datasets and tools retain their own licenses.

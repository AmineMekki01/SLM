from dataclasses import replace

import numpy as np
import torch

from muse_lm import MUSEConfig, MUSEModel
from muse_lm.data import TokenBlockDataset
from muse_lm.validate import validate


def test_validation_reports_quality_efficiency_and_collapse_metrics(tmp_path) -> None:
    token_path = tmp_path / "validation.bin"
    np.tile(np.arange(64, dtype=np.uint16), 4).tofile(token_path)
    dataset = TokenBlockDataset(token_path, sequence_length=16)
    model = MUSEModel(MUSEConfig.tiny())

    metrics = validate(
        model,
        dataset,
        batch_size=2,
        loops=2,
        device=torch.device("cpu"),
        max_batches=2,
        future_offset=2,
        future_span=2,
    )

    assert metrics["batches"] == 2
    assert metrics["tokens"] == 60
    assert metrics["cross_entropy"] > 0
    assert metrics["perplexity"] > 1
    assert metrics["tokens_per_second"] > 0
    assert len(metrics["hypothesis_utilization"]) == model.config.future_hypotheses
    assert abs(sum(metrics["hypothesis_utilization"]) - 1.0) < 1e-6


def test_deterministic_future_validation_has_no_convergence_score(tmp_path) -> None:
    token_path = tmp_path / "validation.bin"
    np.tile(np.arange(32, dtype=np.uint16), 2).tofile(token_path)
    config = replace(MUSEConfig.tiny(), future_hypotheses=1)

    metrics = validate(
        MUSEModel(config),
        TokenBlockDataset(token_path, sequence_length=16),
        batch_size=2,
        loops=2,
        device=torch.device("cpu"),
        max_batches=1,
        future_offset=2,
        future_span=2,
    )

    assert metrics["mean_convergence_score"] == 0.0
    assert metrics["hypothesis_utilization"] == [1.0]

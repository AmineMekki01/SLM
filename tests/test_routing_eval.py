import numpy as np
import torch

from muse_lm import MUSEConfig, MUSEModel
from muse_lm.data import TokenBlockDataset
from muse_lm.routing_eval import evaluate_routing


def test_routing_evaluation_reports_predictive_utility(tmp_path) -> None:
    token_path = tmp_path / "validation.bin"
    np.tile(np.arange(64, dtype=np.uint16), 4).tofile(token_path)
    dataset = TokenBlockDataset(token_path, sequence_length=16)

    metrics = evaluate_routing(
        MUSEModel(MUSEConfig.tiny()),
        dataset,
        batch_size=2,
        max_loops=2,
        device=torch.device("cpu"),
        max_batches=2,
    )

    assert metrics["batches"] == 2
    assert metrics["examples"] == 4
    assert metrics["transitions"] == 60
    assert 0.0 <= metrics["positive_benefit_rate"] <= 1.0
    assert set(metrics["signals"]) == {
        "candidate_movement",
        "candidate_spread",
        "draft_js",
        "future_convergence",
        "future_mode_entropy",
        "future_mode_js",
        "logit_js",
        "token_entropy",
    }
    for signal in metrics["signals"].values():
        assert -1.0 <= signal["correlation"] <= 1.0
        assert signal["mean"] >= 0.0

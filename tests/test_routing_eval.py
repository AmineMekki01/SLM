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
        "topk_logit_js",
        "topk_logit_js_pre_exit",
        "value_head",
    }
    for name, signal in metrics["signals"].items():
        assert -1.0 <= signal["correlation"] <= 1.0
        if name != "value_head":
            assert signal["mean"] >= 0.0
    probe = metrics["probe"]
    assert set(probe["signals"]) == set(metrics["signals"])
    assert len(probe["weights"]) == len(probe["signals"])
    assert -1.0 <= probe["held_out_correlation"] <= 1.0
    probe_cheap = metrics["probe_cheap"]
    assert set(probe_cheap["signals"]) == set(metrics["signals"]) - {"logit_js", "topk_logit_js", "token_entropy"}
    assert len(probe_cheap["weights"]) == len(probe_cheap["signals"])
    assert -1.0 <= probe_cheap["held_out_correlation"] <= 1.0

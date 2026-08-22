from dataclasses import replace

import torch

from muse_lm import MUSEConfig, MUSEModel
from muse_lm.ablations import ablation_plan
from muse_lm.objectives import ObjectiveWeights, muse_objective
from muse_lm.training import TrainingConfig


def test_ablation_plan_changes_one_claim_at_a_time() -> None:
    plan = ablation_plan(
        MUSEConfig.tiny(),
        TrainingConfig(max_steps=10, warmup_steps=1, decay_steps=1),
    )
    experiments = {item.name: item for item in plan}

    assert set(experiments) == {
        "baseline-loop1",
        "recurrent-loop2",
        "deterministic-future",
        "multi-future",
        "multi-future-no-qk-norm",
        "multi-future-no-head-gate",
        "value-router",
        "flop-matched-unique-depth",
    }
    assert experiments["baseline-loop1"].training.loops == 1
    assert experiments["recurrent-loop2"].training.loops == 2
    assert experiments["deterministic-future"].model.future_hypotheses == 1
    assert experiments["multi-future"].model.future_hypotheses > 1
    assert not experiments["multi-future-no-qk-norm"].model.qk_norm
    assert not experiments["multi-future-no-head-gate"].model.head_gate
    assert experiments["value-router"].training.objective_weights.value > 0.0
    flop_matched = experiments["flop-matched-unique-depth"]
    assert flop_matched.training.loops == 1
    assert flop_matched.model.n_recurrent_layers == 2 * MUSEConfig.tiny().n_recurrent_layers


def test_deterministic_future_objective_is_finite() -> None:
    config = replace(MUSEConfig.tiny(), future_hypotheses=1)
    model = MUSEModel(config)
    labels = torch.randint(0, config.vocab_size, (2, 12))
    objective = muse_objective(
        model(labels, loops=2),
        labels,
        ObjectiveWeights(future_match=0.1),
        future_offset=2,
        future_span=2,
    )

    assert torch.isfinite(objective.total)
    assert all(value.diversity.item() == 0.0 for value in objective.future)

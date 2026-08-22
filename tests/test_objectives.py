import torch

from muse_lm import MUSEConfig, MUSEModel
from muse_lm.model import FuturePrediction
from muse_lm.objectives import (
    ObjectiveWeights,
    effective_rank,
    future_objective,
    future_span_targets,
    muse_objective,
    value_objective,
)


def test_future_span_targets_are_aligned() -> None:
    hidden_states = torch.arange(6, dtype=torch.float32).view(1, 6, 1)
    targets = future_span_targets(hidden_states, offset=2, span=2)

    torch.testing.assert_close(targets, torch.ones(1, 3, 1))


def test_matching_selects_the_closest_hypothesis() -> None:
    target_hidden_states = torch.tensor(
        [[[1.0, 0.0], [0.0, 1.0], [1.0, 1.0], [1.0, -1.0]]]
    )
    targets = future_span_targets(target_hidden_states, offset=1, span=1)
    candidates = torch.zeros(1, 4, 2, 2)
    candidates[:, : targets.size(1), 0] = targets
    candidates[:, : targets.size(1), 1] = -targets
    prediction = FuturePrediction(candidates, torch.full((1, 4, 2), 0.5))

    objective = future_objective(prediction, target_hidden_states, offset=1, span=1)

    torch.testing.assert_close(objective.matching, torch.tensor(0.0))
    assert objective.assignments.eq(0).all()
    torch.testing.assert_close(objective.utilization, torch.tensor([1.0, 0.0]))


def test_full_objective_is_finite_and_backpropagates() -> None:
    torch.manual_seed(0)
    config = MUSEConfig.tiny()
    model = MUSEModel(config)
    labels = torch.randint(0, config.vocab_size, (2, 12))
    output = model(labels, loops=2)
    objective = muse_objective(
        output,
        labels,
        ObjectiveWeights(0.1, 0.1, 0.01, 0.01, 0.1),
        future_offset=2,
        future_span=2,
    )
    objective.total.backward()

    assert torch.isfinite(objective.total)
    assert len(objective.future) == 2
    assert model.future_predictor.branches.grad is not None
    assert torch.isfinite(model.future_predictor.branches.grad).all()
    assert model.future_predictor.router.weight.grad is not None
    assert model.draft_head.up.weight.grad is not None


def test_value_objective_regresses_measured_benefit_and_backpropagates() -> None:
    torch.manual_seed(0)
    model = MUSEModel(MUSEConfig.tiny())
    input_ids = torch.randint(0, model.config.vocab_size, (2, 10))
    low_output = model(input_ids, loops=1)
    high_output = model(input_ids, loops=2)

    loss = value_objective(low_output, high_output, input_ids)
    loss.backward()

    assert torch.isfinite(loss)
    assert model.value_head.linear.weight.grad is not None
    assert torch.isfinite(model.value_head.linear.weight.grad).all()


def test_effective_rank_distinguishes_collapsed_states() -> None:
    collapsed = torch.ones(2, 8, 4)
    varied = torch.cat((torch.eye(4), -torch.eye(4))).repeat(2, 1).reshape(2, 8, 4)

    assert effective_rank(collapsed) <= 1.0
    assert effective_rank(varied) > 3.9

import torch

from muse_lm import MUSEConfig, MUSEModel
from muse_lm.routing import convergence_score, jensen_shannon_divergence, normalized_entropy


def test_entropy_and_divergence_are_zero_for_stable_confident_modes() -> None:
    probabilities = torch.tensor([[1.0, 0.0, 0.0]])

    torch.testing.assert_close(normalized_entropy(probabilities), torch.tensor([-0.0]))
    torch.testing.assert_close(
        jensen_shannon_divergence(probabilities, probabilities),
        torch.tensor([0.0]),
    )
    torch.testing.assert_close(
        convergence_score(probabilities, probabilities),
        torch.tensor([-0.0]),
    )


def test_convergence_score_detects_changing_uncertain_modes() -> None:
    previous = torch.tensor([[0.8, 0.1, 0.1]])
    current = torch.tensor([[0.1, 0.8, 0.1]])

    assert convergence_score(current, previous).item() > 0.1


def test_adaptive_forward_exits_when_value_head_predicts_no_benefit() -> None:
    torch.manual_seed(0)
    model = MUSEModel(MUSEConfig.tiny()).eval()
    model.value_head.linear.weight.data.zero_()
    model.value_head.linear.bias.data.zero_()
    input_ids = torch.randint(0, model.config.vocab_size, (1, 10))

    output = model.forward_adaptive(input_ids, min_loops=2, threshold=0.0)

    assert output.loops_used == 2
    assert len(output.future_predictions) == 2
    torch.testing.assert_close(output.routing_scores[0], torch.tensor([0.0]))


def test_adaptive_forward_respects_maximum() -> None:
    torch.manual_seed(0)
    model = MUSEModel(MUSEConfig.tiny()).eval()
    input_ids = torch.randint(0, model.config.vocab_size, (1, 10))

    output = model.forward_adaptive(input_ids, min_loops=2, threshold=-1.0)

    assert output.loops_used == model.config.max_loops

import pytest
import torch
import torch.nn.functional as F

from muse_lm import MUSEConfig, MUSEModel


def test_config_rejects_invalid_head_layout() -> None:
    with pytest.raises(ValueError, match="divisible"):
        MUSEConfig(d_model=62, n_heads=4)


def test_tiny_forward_shapes_and_tied_embeddings() -> None:
    config = MUSEConfig.tiny()
    model = MUSEModel(config)
    output = model(torch.randint(0, config.vocab_size, (2, 12)), loops=2)

    assert output.logits.shape == (2, 12, config.vocab_size)
    assert output.hidden_states.shape == (2, 12, config.d_model)
    assert len(output.future_predictions) == 2
    assert len(output.draft_logits) == 2
    assert output.draft_logits[0].shape == (2, 12, config.vocab_size)
    assert len(output.value_predictions) == 2
    assert output.value_predictions[0].shape == (2, 12)
    assert output.future_predictions[0].candidates.shape == (
        2,
        12,
        config.future_hypotheses,
        config.d_model,
    )
    assert output.future_predictions[0].probabilities.shape == (2, 12, config.future_hypotheses)
    assert model.lm_head.weight.data_ptr() == model.token_embedding.weight.data_ptr()


def test_model_is_causal() -> None:
    torch.manual_seed(0)
    model = MUSEModel(MUSEConfig.tiny()).eval()
    prefix = torch.randint(0, model.config.vocab_size, (1, 8))
    suffix = torch.randint(0, model.config.vocab_size, (1, 4))

    prefix_logits = model(prefix, loops=2).logits
    full_logits = model(torch.cat((prefix, suffix), dim=1), loops=2).logits[:, : prefix.size(1)]

    torch.testing.assert_close(prefix_logits, full_logits, atol=1e-5, rtol=1e-5)


def test_backward_is_finite() -> None:
    torch.manual_seed(0)
    model = MUSEModel(MUSEConfig.tiny())
    input_ids = torch.randint(0, model.config.vocab_size, (2, 10))
    logits = model(input_ids[:, :-1], loops=2).logits
    loss = F.cross_entropy(logits.flatten(0, 1), input_ids[:, 1:].flatten())
    loss.backward()

    assert torch.isfinite(loss)
    assert all(
        parameter.grad is None or torch.isfinite(parameter.grad).all()
        for parameter in model.parameters()
    )


def test_activation_checkpointing_preserves_outputs_and_gradients() -> None:
    torch.manual_seed(0)
    model = MUSEModel(MUSEConfig.tiny()).train()
    input_ids = torch.randint(0, model.config.vocab_size, (2, 10))
    regular = model(input_ids, loops=2).logits
    model.enable_activation_checkpointing()
    checkpointed = model(input_ids, loops=2).logits
    loss = checkpointed.square().mean()
    loss.backward()

    torch.testing.assert_close(regular, checkpointed)
    assert model.token_embedding.weight.grad is not None
    assert torch.isfinite(model.token_embedding.weight.grad).all()


def test_proxy_and_full_parameter_budgets() -> None:
    proxy_count = MUSEModel(MUSEConfig.proxy()).num_parameters()
    full_count = MUSEModel(MUSEConfig()).num_parameters()

    assert 11_000_000 < proxy_count < 12_000_000
    assert 48_000_000 < full_count < 50_000_000

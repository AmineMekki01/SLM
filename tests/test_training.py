from json import loads

import numpy as np
import pytest
import torch

from muse_lm import MUSEConfig, MUSEModel
from muse_lm.data import TokenBlockDataset
from muse_lm.objectives import ObjectiveWeights
from muse_lm.training import TrainingConfig, learning_rate_multiplier, objective_weights_at_step, train


def test_warmup_stable_decay_schedule() -> None:
    config = TrainingConfig(max_steps=10, warmup_steps=2, decay_steps=2)

    assert learning_rate_multiplier(0, config) == 0.5
    assert learning_rate_multiplier(1, config) == 1.0
    assert learning_rate_multiplier(5, config) == 1.0
    assert learning_rate_multiplier(9, config) == pytest.approx(0.1)


def test_auxiliary_objectives_start_and_ramp_separately() -> None:
    config = TrainingConfig(
        max_steps=10,
        warmup_steps=1,
        decay_steps=1,
        auxiliary_start_step=2,
        auxiliary_warmup_steps=4,
        objective_weights=ObjectiveWeights(0.2, 0.1, 0.02, 0.01, 0.3),
    )

    before, before_scale = objective_weights_at_step(config, 1)
    middle, middle_scale = objective_weights_at_step(config, 3)
    after, after_scale = objective_weights_at_step(config, 8)

    assert before == ObjectiveWeights()
    assert before_scale == 0.0
    assert middle_scale == 0.5
    assert middle.future_match == 0.1
    assert middle.draft == 0.15
    assert after_scale == 1.0
    assert after == config.objective_weights


def test_training_logs_and_resumes(tmp_path) -> None:
    token_path = tmp_path / "tokens.bin"
    np.tile(np.arange(32, dtype=np.uint16), 8).tofile(token_path)
    dataset = TokenBlockDataset(token_path, sequence_length=8)
    run_dir = tmp_path / "run"
    first_config = TrainingConfig(
        max_steps=3,
        batch_size=2,
        learning_rate=1e-3,
        warmup_steps=1,
        decay_steps=1,
        checkpoint_every=2,
        log_every=1,
        activation_checkpointing=True,
    )

    first_metrics = train(
        MUSEModel(MUSEConfig.tiny()),
        dataset,
        first_config,
        run_dir,
        device=torch.device("cpu"),
    )

    assert first_metrics["step"] == 3
    assert "initial_loss" in first_metrics
    assert (run_dir / "checkpoint.pt").exists()
    assert len((run_dir / "metrics.jsonl").read_text().splitlines()) == 3
    manifest = loads((run_dir / "manifest.json").read_text())
    assert manifest["parameters"] < 1_000_000

    resumed_metrics = train(
        MUSEModel(MUSEConfig.tiny()),
        dataset,
        TrainingConfig(
            max_steps=5,
            batch_size=2,
            learning_rate=1e-3,
            warmup_steps=1,
            decay_steps=1,
            checkpoint_every=2,
            log_every=1,
            activation_checkpointing=True,
        ),
        run_dir,
        device=torch.device("cpu"),
        resume=run_dir / "checkpoint.pt",
    )

    assert resumed_metrics["step"] == 5
    assert len((run_dir / "metrics.jsonl").read_text().splitlines()) == 5


def test_non_finite_gradient_raises_without_active_scaler(monkeypatch, tmp_path) -> None:
    token_path = tmp_path / "tokens.bin"
    np.tile(np.arange(32, dtype=np.uint16), 8).tofile(token_path)
    dataset = TokenBlockDataset(token_path, sequence_length=8)
    config = TrainingConfig(max_steps=2, batch_size=2, warmup_steps=1, decay_steps=1)

    monkeypatch.setattr(torch.nn.utils, "clip_grad_norm_", lambda *a, **k: torch.tensor(float("nan")))

    with pytest.raises(FloatingPointError, match="non-finite gradient"):
        train(MUSEModel(MUSEConfig.tiny()), dataset, config, tmp_path / "run", device=torch.device("cpu"))


def test_non_finite_gradient_recovers_when_scaler_is_active(monkeypatch, tmp_path) -> None:
    token_path = tmp_path / "tokens.bin"
    np.tile(np.arange(32, dtype=np.uint16), 8).tofile(token_path)
    dataset = TokenBlockDataset(token_path, sequence_length=8)
    config = TrainingConfig(
        max_steps=3, batch_size=2, warmup_steps=1, decay_steps=1, log_every=1, checkpoint_every=3
    )

    monkeypatch.setattr(torch.amp.GradScaler, "is_enabled", lambda self: True)
    real_clip = torch.nn.utils.clip_grad_norm_
    calls = {"count": 0}

    def flaky_clip(*args, **kwargs):
        calls["count"] += 1
        return torch.tensor(float("nan")) if calls["count"] == 1 else real_clip(*args, **kwargs)

    monkeypatch.setattr(torch.nn.utils, "clip_grad_norm_", flaky_clip)

    metrics = train(
        MUSEModel(MUSEConfig.tiny()), dataset, config, tmp_path / "run", device=torch.device("cpu")
    )

    assert metrics["step"] == 3
    lines = (tmp_path / "run" / "metrics.jsonl").read_text().splitlines()
    assert len(lines) == 2


def test_value_loss_runs_when_loops_allow_it(tmp_path) -> None:
    token_path = tmp_path / "tokens.bin"
    np.tile(np.arange(32, dtype=np.uint16), 8).tofile(token_path)
    dataset = TokenBlockDataset(token_path, sequence_length=8)
    config = TrainingConfig(
        max_steps=2,
        batch_size=2,
        learning_rate=1e-3,
        warmup_steps=1,
        decay_steps=1,
        loops=2,
        objective_weights=ObjectiveWeights(value=0.1),
        log_every=1,
        checkpoint_every=2,
    )

    metrics = train(
        MUSEModel(MUSEConfig.tiny()),
        dataset,
        config,
        tmp_path / "value-run",
        device=torch.device("cpu"),
    )

    assert metrics["value_loss"] > 0.0

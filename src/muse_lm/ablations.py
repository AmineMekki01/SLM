from dataclasses import dataclass, replace
from pathlib import Path

from muse_lm.config import MUSEConfig
from muse_lm.data import TokenBlockDataset
from muse_lm.model import MUSEModel
from muse_lm.objectives import ObjectiveWeights
from muse_lm.training import TrainingConfig, train


@dataclass(frozen=True)
class Ablation:
    name: str
    model: MUSEConfig
    training: TrainingConfig


def ablation_plan(model: MUSEConfig, training: TrainingConfig) -> tuple[Ablation, ...]:
    if model.max_loops < 2:
        raise ValueError("ablation plan requires at least two recurrent passes")
    no_future = ObjectiveWeights()
    multi_future = ObjectiveWeights(0.03, 0.01, 0.001, 0.001, 0.05)
    value_router = ObjectiveWeights(0.03, 0.01, 0.001, 0.001, 0.05, 0.1)
    recurrent = replace(training, loops=2, objective_weights=no_future)
    multi = replace(
        training,
        loops=2,
        objective_weights=multi_future,
        auxiliary_start_step=training.max_steps // 5,
        auxiliary_warmup_steps=training.max_steps // 5,
    )
    value = replace(
        training,
        loops=2,
        objective_weights=value_router,
        auxiliary_start_step=training.max_steps // 5,
        auxiliary_warmup_steps=training.max_steps // 5,
    )
    flop_matched_unique_depth = replace(model, n_recurrent_layers=model.n_recurrent_layers * 2)
    return (
        Ablation("baseline-loop1", model, replace(training, loops=1, objective_weights=no_future)),
        Ablation("recurrent-loop2", model, recurrent),
        Ablation(
            "flop-matched-unique-depth",
            flop_matched_unique_depth,
            replace(training, loops=1, objective_weights=no_future),
        ),
        Ablation(
            "deterministic-future",
            replace(model, future_hypotheses=1),
            replace(training, loops=2, objective_weights=ObjectiveWeights(future_match=0.1)),
        ),
        Ablation("multi-future", model, multi),
        Ablation("multi-future-no-qk-norm", replace(model, qk_norm=False), multi),
        Ablation("multi-future-no-head-gate", replace(model, head_gate=False), multi),
        Ablation("value-router", model, value),
    )


def run_ablations(
    plan: tuple[Ablation, ...],
    dataset: TokenBlockDataset,
    run_root: str | Path,
    selected: set[str] | None = None,
) -> dict[str, dict[str, float | int]]:
    run_root = Path(run_root)
    results = {}
    for experiment in plan:
        if selected is not None and experiment.name not in selected:
            continue
        results[experiment.name] = train(
            MUSEModel(experiment.model),
            dataset,
            experiment.training,
            run_root / experiment.name,
        )
    return results

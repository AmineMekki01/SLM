from contextlib import nullcontext
from dataclasses import asdict, dataclass, field
from json import dumps
from math import cos, isfinite, pi
from pathlib import Path
from time import monotonic

import torch
from torch import Tensor, nn

from muse_lm.config import MUSEConfig
from muse_lm.data import TokenBlockDataset
from muse_lm.model import MUSEModel
from muse_lm.objectives import ObjectiveWeights, muse_objective, value_objective


@dataclass(frozen=True)
class TrainingConfig:
    max_steps: int = 1_000
    batch_size: int = 8
    gradient_accumulation: int = 1
    learning_rate: float = 3e-4
    min_learning_rate_ratio: float = 0.1
    warmup_steps: int = 100
    decay_steps: int = 200
    weight_decay: float = 0.1
    gradient_clip: float = 1.0
    loops: int = 1
    future_offset: int = 4
    future_span: int = 4
    assignment_temperature: float = 0.1
    objective_weights: ObjectiveWeights = field(default_factory=ObjectiveWeights)
    auxiliary_start_step: int = 0
    auxiliary_warmup_steps: int = 0
    seed: int = 42
    precision: str = "float32"
    activation_checkpointing: bool = False
    log_every: int = 10
    checkpoint_every: int = 500
    sample_blocks: int | None = None

    def __post_init__(self) -> None:
        if min(self.max_steps, self.batch_size, self.gradient_accumulation) <= 0:
            raise ValueError("training sizes must be positive")
        if self.learning_rate <= 0 or self.weight_decay < 0 or self.gradient_clip <= 0:
            raise ValueError("optimizer values are invalid")
        if not 0.0 <= self.min_learning_rate_ratio <= 1.0:
            raise ValueError("min_learning_rate_ratio must be in [0, 1]")
        if self.warmup_steps < 0 or self.decay_steps < 0:
            raise ValueError("schedule lengths cannot be negative")
        if self.warmup_steps + self.decay_steps > self.max_steps:
            raise ValueError("warmup_steps + decay_steps cannot exceed max_steps")
        if self.auxiliary_start_step < 0 or self.auxiliary_warmup_steps < 0:
            raise ValueError("auxiliary schedule lengths cannot be negative")
        if self.auxiliary_start_step + self.auxiliary_warmup_steps > self.max_steps:
            raise ValueError("auxiliary schedule cannot exceed max_steps")
        if self.precision not in {"float32", "float16", "bfloat16"}:
            raise ValueError("precision must be float32, float16, or bfloat16")
        if self.log_every <= 0 or self.checkpoint_every <= 0:
            raise ValueError("logging intervals must be positive")
        if self.sample_blocks is not None and self.sample_blocks <= 0:
            raise ValueError("sample_blocks must be positive when set")


def select_device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def learning_rate_multiplier(step: int, config: TrainingConfig) -> float:
    if step < config.warmup_steps:
        return (step + 1) / max(config.warmup_steps, 1)
    decay_start = config.max_steps - config.decay_steps
    if step < decay_start or config.decay_steps == 0:
        return 1.0
    progress = (step - decay_start + 1) / config.decay_steps
    cosine = 0.5 * (1.0 + cos(pi * progress))
    return config.min_learning_rate_ratio + (1.0 - config.min_learning_rate_ratio) * cosine


def objective_weights_at_step(config: TrainingConfig, step: int) -> tuple[ObjectiveWeights, float]:
    if step < config.auxiliary_start_step:
        scale = 0.0
    elif config.auxiliary_warmup_steps == 0:
        scale = 1.0
    else:
        scale = min(1.0, (step - config.auxiliary_start_step + 1) / config.auxiliary_warmup_steps)
    weights = config.objective_weights
    return (
        ObjectiveWeights(
            weights.future_match * scale,
            weights.future_router * scale,
            weights.hypothesis_balance * scale,
            weights.hypothesis_diversity * scale,
            weights.draft * scale,
            weights.value * scale,
        ),
        scale,
    )


def _sample_batch(
    dataset: TokenBlockDataset,
    sample_count: int,
    batch_size: int,
    seed: int,
    sample_step: int,
    device: torch.device,
) -> Tensor:
    generator = torch.Generator().manual_seed(seed + sample_step)
    indices = torch.randint(sample_count, (batch_size,), generator=generator).tolist()
    return torch.stack([dataset[index] for index in indices]).to(device)


def _save_checkpoint(
    path: Path,
    model: MUSEModel,
    optimizer: torch.optim.Optimizer,
    scaler: torch.amp.GradScaler,
    step: int,
    model_config: MUSEConfig,
    training_config: TrainingConfig,
) -> None:
    payload = {
        "step": step,
        "model": model.state_dict(),
        "optimizer": optimizer.state_dict(),
        "scaler": scaler.state_dict(),
        "model_config": asdict(model_config),
        "training_config": asdict(training_config),
        "torch_rng_state": torch.get_rng_state(),
    }
    temporary = path.with_suffix(path.suffix + ".tmp")
    torch.save(payload, temporary)
    temporary.replace(path)


def _load_checkpoint(
    path: Path,
    model: MUSEModel,
    optimizer: torch.optim.Optimizer,
    scaler: torch.amp.GradScaler,
    device: torch.device,
) -> int:
    payload = torch.load(path, map_location=device, weights_only=True)
    if payload["model_config"] != asdict(model.config):
        raise ValueError("checkpoint model configuration does not match")
    model.load_state_dict(payload["model"])
    optimizer.load_state_dict(payload["optimizer"])
    if payload.get("scaler"):
        scaler.load_state_dict(payload["scaler"])
    for state in optimizer.state.values():
        for key, value in state.items():
            if isinstance(value, Tensor):
                state[key] = value.to(device)
    torch.set_rng_state(payload["torch_rng_state"].cpu())
    return int(payload["step"])


def train(
    model: MUSEModel,
    dataset: TokenBlockDataset,
    config: TrainingConfig,
    run_dir: str | Path,
    device: torch.device | None = None,
    resume: str | Path | None = None,
) -> dict[str, float | int]:
    if len(dataset) == 0:
        raise ValueError("training dataset has no complete token blocks")
    if dataset.sequence_length > model.config.max_seq_len:
        raise ValueError("dataset sequence length exceeds model max_seq_len")
    if not 1 <= config.loops <= model.config.max_loops:
        raise ValueError("training loops exceed model configuration")
    sample_count = len(dataset) if config.sample_blocks is None else config.sample_blocks
    if sample_count > len(dataset):
        raise ValueError("sample_blocks exceeds the dataset size")
    device = select_device() if device is None else device
    if config.precision == "float16" and device.type != "cuda":
        raise ValueError("float16 training requires CUDA; use bfloat16 or float32 elsewhere")
    run_dir = Path(run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(config.seed)
    model.enable_activation_checkpointing(config.activation_checkpointing)
    model.to(device).train()
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=config.learning_rate,
        weight_decay=config.weight_decay,
        betas=(0.9, 0.95),
    )
    scaler = torch.amp.GradScaler("cuda", enabled=config.precision == "float16")
    start_step = (
        _load_checkpoint(Path(resume), model, optimizer, scaler, device)
        if resume
        else 0
    )
    if start_step >= config.max_steps:
        raise ValueError("checkpoint has already reached max_steps")
    manifest = {
        "device": str(device),
        "model_config": asdict(model.config),
        "parameters": model.num_parameters(),
        "torch_version": torch.__version__,
        "training_config": asdict(config),
    }
    (run_dir / "manifest.json").write_text(dumps(manifest, indent=2) + "\n")
    metrics_path = run_dir / "metrics.jsonl"
    checkpoint_path = run_dir / "checkpoint.pt"
    started = monotonic()
    initial_loss = None
    final_metrics = {}
    for step in range(start_step, config.max_steps):
        multiplier = learning_rate_multiplier(step, config)
        for group in optimizer.param_groups:
            group["lr"] = config.learning_rate * multiplier
        optimizer.zero_grad(set_to_none=True)
        objective_weights, auxiliary_scale = objective_weights_at_step(config, step)
        component_sums = {
            "loss": 0.0,
            "lm_loss": 0.0,
            "draft_loss": 0.0,
            "future_match": 0.0,
            "routing": 0.0,
            "value_loss": 0.0,
        }
        for micro_step in range(config.gradient_accumulation):
            sample_step = step * config.gradient_accumulation + micro_step
            batch = _sample_batch(
                dataset,
                sample_count,
                config.batch_size,
                config.seed,
                sample_step,
                device,
            )
            precision_dtype = {
                "float16": torch.float16,
                "bfloat16": torch.bfloat16,
            }.get(config.precision)
            autocast = (
                torch.autocast(device.type, dtype=precision_dtype)
                if precision_dtype is not None
                else nullcontext()
            )
            with autocast:
                output = model(batch, loops=config.loops)
                objective = muse_objective(
                    output,
                    batch,
                    objective_weights,
                    config.future_offset,
                    config.future_span,
                    config.assignment_temperature,
                )
                total = objective.total
                value_loss = None
                if objective_weights.value > 0 and config.loops >= 2:
                    low_output = model(batch, loops=config.loops - 1)
                    value_loss = value_objective(low_output, output, batch)
                    total = total + objective_weights.value * value_loss
                loss = total / config.gradient_accumulation
            if not torch.isfinite(loss):
                raise FloatingPointError(f"non-finite loss at step {step}")
            scaler.scale(loss).backward()
            component_sums["loss"] += total.detach().item() / config.gradient_accumulation
            component_sums["lm_loss"] += objective.language_model.detach().item() / config.gradient_accumulation
            component_sums["draft_loss"] += objective.draft.detach().item() / config.gradient_accumulation
            component_sums["value_loss"] += (
                value_loss.detach().item() if value_loss is not None else 0.0
            ) / config.gradient_accumulation
            component_sums["future_match"] += sum(
                value.matching.detach().item() for value in objective.future
            ) / (len(objective.future) * config.gradient_accumulation)
            component_sums["routing"] += sum(
                value.routing.detach().item() for value in objective.future
            ) / (len(objective.future) * config.gradient_accumulation)
        if initial_loss is None:
            initial_loss = component_sums["loss"]
        scaler.unscale_(optimizer)
        gradient_norm = float(nn.utils.clip_grad_norm_(model.parameters(), config.gradient_clip))
        scaler.step(optimizer)
        scaler.update()
        if not isfinite(gradient_norm):
            if not scaler.is_enabled():
                raise FloatingPointError(f"non-finite gradient at step {step}")
            continue
        final_metrics = {
            "step": step + 1,
            "loss": component_sums["loss"],
            "lm_loss": component_sums["lm_loss"],
            "draft_loss": component_sums["draft_loss"],
            "value_loss": component_sums["value_loss"],
            "future_match": component_sums["future_match"],
            "routing": component_sums["routing"],
            "auxiliary_scale": auxiliary_scale,
            "gradient_norm": gradient_norm,
            "learning_rate": optimizer.param_groups[0]["lr"],
            "tokens_seen": (step + 1) * config.batch_size * config.gradient_accumulation * dataset.sequence_length,
            "elapsed_seconds": monotonic() - started,
        }
        if not all(isfinite(value) for value in final_metrics.values() if isinstance(value, float)):
            raise FloatingPointError(f"non-finite metric at step {step}")
        if (step + 1) % config.log_every == 0 or step == start_step:
            with metrics_path.open("a") as metrics_file:
                metrics_file.write(dumps(final_metrics) + "\n")
        if (step + 1) % config.checkpoint_every == 0:
            _save_checkpoint(checkpoint_path, model, optimizer, scaler, step + 1, model.config, config)
    _save_checkpoint(
        checkpoint_path,
        model,
        optimizer,
        scaler,
        config.max_steps,
        model.config,
        config,
    )
    final_metrics["initial_loss"] = float(initial_loss)
    final_metrics["loss_reduction"] = float(initial_loss) - float(final_metrics["loss"])
    return final_metrics

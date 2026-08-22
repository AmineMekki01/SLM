from dataclasses import dataclass
from math import exp

import torch
import torch.nn.functional as F
from torch import Tensor

from muse_lm.model import FuturePrediction, MUSEOutput


@dataclass(frozen=True)
class ObjectiveWeights:
    future_match: float = 0.0
    future_router: float = 0.0
    hypothesis_balance: float = 0.0
    hypothesis_diversity: float = 0.0
    draft: float = 0.0
    value: float = 0.0


@dataclass
class FutureObjective:
    matching: Tensor
    routing: Tensor
    balance: Tensor
    diversity: Tensor
    assignments: Tensor
    utilization: Tensor


@dataclass
class MUSEObjective:
    total: Tensor
    language_model: Tensor
    future: tuple[FutureObjective, ...]
    draft: Tensor


def future_span_targets(hidden_states: Tensor, offset: int, span: int) -> Tensor:
    if offset <= 0 or span <= 0:
        raise ValueError("offset and span must be positive")
    if offset + span > hidden_states.size(1):
        raise ValueError("sequence is too short for the requested future span")
    pooled = F.avg_pool1d(hidden_states.transpose(1, 2), span, stride=1).transpose(1, 2)
    return F.normalize(pooled[:, offset:].detach(), dim=-1)


def future_objective(
    prediction: FuturePrediction,
    target_hidden_states: Tensor,
    offset: int,
    span: int,
    assignment_temperature: float = 0.1,
) -> FutureObjective:
    if assignment_temperature <= 0:
        raise ValueError("assignment_temperature must be positive")
    targets = future_span_targets(target_hidden_states, offset, span)
    candidates = prediction.candidates[:, : targets.size(1)]
    probabilities = prediction.probabilities[:, : targets.size(1)]
    distances = 1.0 - torch.einsum("btkd,btd->btk", candidates, targets)
    assignments = distances.detach().argmin(dim=-1)
    matching = distances.gather(-1, assignments.unsqueeze(-1)).mean()
    routing = F.nll_loss(
        probabilities.clamp_min(torch.finfo(probabilities.dtype).tiny).log().flatten(0, 1),
        assignments.flatten(),
    )
    soft_assignments = (-distances / assignment_temperature).softmax(dim=-1)
    usage = soft_assignments.mean(dim=(0, 1))
    balance = (usage * (usage.clamp_min(torch.finfo(usage.dtype).tiny) * usage.numel()).log()).sum()
    gram = torch.einsum("btkd,btjd->btkj", candidates, candidates)
    off_diagonal = ~torch.eye(gram.size(-1), device=gram.device, dtype=torch.bool)
    diversity = (
        gram[..., off_diagonal].square().mean()
        if gram.size(-1) > 1
        else gram.sum() * 0.0
    )
    utilization = torch.bincount(assignments.flatten(), minlength=candidates.size(2)).float()
    utilization = utilization / utilization.sum().clamp_min(1.0)
    return FutureObjective(matching, routing, balance, diversity, assignments, utilization)


def language_model_loss(logits: Tensor, labels: Tensor) -> Tensor:
    if logits.shape[:2] != labels.shape:
        raise ValueError("logits and labels must share batch and sequence dimensions")
    if labels.size(1) < 2:
        raise ValueError("language-model loss requires at least two tokens")
    return F.cross_entropy(logits[:, :-1].flatten(0, 1), labels[:, 1:].flatten())


def per_token_nll(logits: Tensor, labels: Tensor) -> Tensor:
    return F.cross_entropy(logits[:, :-1].transpose(1, 2), labels[:, 1:], reduction="none")


def value_objective(low_output: MUSEOutput, high_output: MUSEOutput, labels: Tensor) -> Tensor:
    benefit = (per_token_nll(low_output.logits, labels) - per_token_nll(high_output.logits, labels)).detach()
    predicted = low_output.value_predictions[-1][:, :-1]
    return F.mse_loss(predicted, benefit)


def muse_objective(
    output: MUSEOutput,
    labels: Tensor,
    weights: ObjectiveWeights = ObjectiveWeights(),
    future_offset: int = 4,
    future_span: int = 4,
    assignment_temperature: float = 0.1,
) -> MUSEObjective:
    lm_loss = language_model_loss(output.logits, labels)
    future_losses = tuple(
        future_objective(
            prediction,
            output.hidden_states,
            future_offset,
            future_span,
            assignment_temperature,
        )
        for prediction in output.future_predictions
    )
    matching = torch.stack([loss.matching for loss in future_losses]).mean()
    routing = torch.stack([loss.routing for loss in future_losses]).mean()
    balance = torch.stack([loss.balance for loss in future_losses]).mean()
    diversity = torch.stack([loss.diversity for loss in future_losses]).mean()
    draft = torch.stack([language_model_loss(logits, labels) for logits in output.draft_logits]).mean()
    total = (
        lm_loss
        + weights.future_match * matching
        + weights.future_router * routing
        + weights.hypothesis_balance * balance
        + weights.hypothesis_diversity * diversity
        + weights.draft * draft
    )
    return MUSEObjective(total, lm_loss, future_losses, draft)


def effective_rank(hidden_states: Tensor) -> float:
    samples = hidden_states.detach().float().reshape(-1, hidden_states.size(-1)).cpu()
    singular_values = torch.linalg.svdvals(samples - samples.mean(dim=0, keepdim=True))
    probabilities = singular_values / singular_values.sum().clamp_min(torch.finfo(torch.float32).tiny)
    entropy = -(probabilities * probabilities.clamp_min(torch.finfo(torch.float32).tiny).log()).sum()
    return exp(entropy.item())

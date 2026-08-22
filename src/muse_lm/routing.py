from math import log

import torch
from torch import Tensor


def normalized_entropy(probabilities: Tensor) -> Tensor:
    if probabilities.size(-1) < 2:
        raise ValueError("entropy requires at least two hypotheses")
    tiny = torch.finfo(probabilities.dtype).tiny
    entropy = -(probabilities * probabilities.clamp_min(tiny).log()).sum(dim=-1)
    return entropy / log(probabilities.size(-1))


def jensen_shannon_divergence(first: Tensor, second: Tensor) -> Tensor:
    if first.shape != second.shape:
        raise ValueError("probability tensors must have identical shapes")
    tiny = torch.finfo(first.dtype).tiny
    midpoint = 0.5 * (first + second)
    first_kl = (first * (first.clamp_min(tiny).log() - midpoint.clamp_min(tiny).log())).sum(dim=-1)
    second_kl = (second * (second.clamp_min(tiny).log() - midpoint.clamp_min(tiny).log())).sum(dim=-1)
    return (0.5 * (first_kl + second_kl)).clamp_min(0.0)


def convergence_score(current: Tensor, previous: Tensor) -> Tensor:
    return normalized_entropy(current) * jensen_shannon_divergence(current, previous)

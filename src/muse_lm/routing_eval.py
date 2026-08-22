from argparse import ArgumentParser
from json import dumps
from pathlib import Path

import torch
import torch.nn.functional as F

from muse_lm.config import MUSEConfig
from muse_lm.data import TokenBlockDataset
from muse_lm.model import MUSEModel
from muse_lm.routing import jensen_shannon_divergence, normalized_entropy
from muse_lm.training import select_device


def _candidate_spread(candidates: torch.Tensor) -> torch.Tensor:
    gram = torch.einsum("btkd,btjd->btkj", candidates, candidates)
    count = gram.size(-1)
    mask = ~torch.eye(count, device=gram.device, dtype=torch.bool)
    return 1.0 - gram[..., mask].view(*gram.shape[:-2], count, count - 1).mean(dim=(-1, -2))


def _correlation(first: torch.Tensor, second: torch.Tensor) -> float:
    first = first - first.mean()
    second = second - second.mean()
    denominator = first.square().sum().sqrt() * second.square().sum().sqrt()
    return float((first * second).sum() / denominator) if denominator > 0 else 0.0


def _fit_probe(features: torch.Tensor, target: torch.Tensor, train_fraction: float = 0.8) -> dict:
    generator = torch.Generator().manual_seed(0)
    permutation = torch.randperm(features.size(0), generator=generator)
    split = int(features.size(0) * train_fraction)
    train_index, test_index = permutation[:split], permutation[split:]
    mean = features[train_index].mean(dim=0)
    std = features[train_index].std(dim=0).clamp_min(1e-8)
    standardized = (features - mean) / std
    ones = torch.ones(standardized.size(0), 1)
    design = torch.cat([standardized, ones], dim=-1)
    solution = torch.linalg.lstsq(design[train_index], target[train_index].unsqueeze(-1)).solution.squeeze(-1)
    predicted = design @ solution
    return {
        "weights": solution[:-1].tolist(),
        "bias": solution[-1].item(),
        "feature_mean": mean.tolist(),
        "feature_std": std.tolist(),
        "held_out_correlation": _correlation(predicted[test_index], target[test_index]),
        "train_correlation": _correlation(predicted[train_index], target[train_index]),
    }


@torch.inference_mode()
def evaluate_routing(
    model: MUSEModel,
    dataset: TokenBlockDataset,
    batch_size: int,
    max_loops: int,
    device: torch.device,
    max_batches: int | None = None,
    topk_candidates: int = 32,
) -> dict:
    if model.config.future_hypotheses < 2:
        raise ValueError("routing evaluation requires multiple future hypotheses")
    if not 2 <= max_loops <= model.config.max_loops:
        raise ValueError("max_loops must be between two and the configured maximum")
    model.to(device).eval()
    batches = min((len(dataset) + batch_size - 1) // batch_size, max_batches or len(dataset))
    top_k = min(topk_candidates, model.config.vocab_size)
    signal_values = {
        name: []
        for name in (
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
        )
    }
    last_signal_values = {name: [] for name in signal_values}
    benefits = []
    last_benefits = []
    for batch_index in range(batches):
        start = batch_index * batch_size
        stop = min(start + batch_size, len(dataset))
        batch = torch.stack([dataset[index] for index in range(start, stop)]).to(device)
        previous_nll = None
        previous_logits = None
        previous_topk_probs = None
        previous_topk_probs_pre_exit = None
        previous_value_prediction = None
        topk_indices = None
        for loops in range(1, max_loops + 1):
            output = model(batch, loops=loops)
            logits = output.logits[:, :-1].float()
            nll = F.cross_entropy(
                logits.transpose(1, 2),
                batch[:, 1:],
                reduction="none",
            )
            if topk_indices is None:
                topk_indices = output.draft_logits[-1][:, :-1].topk(top_k, dim=-1).indices
            gathered_weight = F.embedding(topk_indices, model.lm_head.weight)
            current_topk_probs = torch.einsum(
                "btkd,btd->btk",
                gathered_weight,
                output.hidden_states[:, :-1].float(),
            ).softmax(dim=-1)
            current_topk_probs_pre_exit = torch.einsum(
                "btkd,btd->btk",
                gathered_weight,
                output.recurrent_hidden_states[-1][:, :-1].float(),
            ).softmax(dim=-1)
            if previous_nll is not None and previous_logits is not None:
                current_prediction = output.future_predictions[-1]
                previous_prediction = output.future_predictions[-2]
                current_modes = current_prediction.probabilities[:, :-1]
                previous_modes = previous_prediction.probabilities[:, :-1]
                mode_entropy = normalized_entropy(current_modes)
                mode_js = jensen_shannon_divergence(current_modes, previous_modes)
                current_candidates = current_prediction.candidates[:, :-1]
                previous_candidates = previous_prediction.candidates[:, :-1]
                current_log_probs = F.log_softmax(logits, dim=-1)
                previous_log_probs = F.log_softmax(previous_logits, dim=-1)
                current_token_probs = current_log_probs.exp()
                previous_token_probs = previous_log_probs.exp()
                current_draft_probs = output.draft_logits[-1][:, :-1].float().softmax(dim=-1)
                previous_draft_probs = output.draft_logits[-2][:, :-1].float().softmax(dim=-1)
                signals = {
                    "candidate_movement": 1.0
                    - (current_candidates * previous_candidates).sum(dim=-1).mean(dim=-1),
                    "candidate_spread": _candidate_spread(current_candidates),
                    "draft_js": jensen_shannon_divergence(
                        current_draft_probs,
                        previous_draft_probs,
                    ),
                    "future_convergence": mode_entropy * mode_js,
                    "future_mode_entropy": mode_entropy,
                    "future_mode_js": mode_js,
                    "logit_js": jensen_shannon_divergence(
                        current_token_probs,
                        previous_token_probs,
                    ),
                    "token_entropy": normalized_entropy(current_token_probs),
                    "topk_logit_js": jensen_shannon_divergence(
                        current_topk_probs,
                        previous_topk_probs,
                    ),
                    "topk_logit_js_pre_exit": jensen_shannon_divergence(
                        current_topk_probs_pre_exit,
                        previous_topk_probs_pre_exit,
                    ),
                    "value_head": previous_value_prediction[:, :-1],
                }
                benefit = previous_nll - nll
                benefits.append(benefit.flatten().cpu())
                last_benefits.append(benefit[:, -1].cpu())
                for name, signal in signals.items():
                    signal_values[name].append(signal.flatten().cpu())
                    last_signal_values[name].append(signal[:, -1].cpu())
            previous_nll = nll
            previous_logits = logits
            previous_topk_probs = current_topk_probs
            previous_topk_probs_pre_exit = current_topk_probs_pre_exit
            previous_value_prediction = output.value_predictions[-1]
    benefit = torch.cat(benefits).float()
    last_benefit = torch.cat(last_benefits).float()
    signal_metrics = {}
    concatenated_signals = {}
    for name in signal_values:
        signal = torch.cat(signal_values[name]).float()
        last_signal = torch.cat(last_signal_values[name]).float()
        concatenated_signals[name] = signal
        lower = signal <= torch.quantile(signal, 0.25)
        upper = signal >= torch.quantile(signal, 0.75)
        signal_metrics[name] = {
            "correlation": _correlation(signal, benefit),
            "high_quartile_benefit": benefit[upper].mean().item(),
            "last_token_correlation": _correlation(last_signal, last_benefit),
            "low_quartile_benefit": benefit[lower].mean().item(),
            "mean": signal.mean().item(),
        }
    probe_names = sorted(concatenated_signals)
    feature_matrix = torch.stack([concatenated_signals[name] for name in probe_names], dim=-1)
    probe = _fit_probe(feature_matrix, benefit)
    probe["signals"] = probe_names
    expensive_signals = {"logit_js", "topk_logit_js", "token_entropy"}
    cheap_names = [name for name in probe_names if name not in expensive_signals]
    cheap_feature_matrix = torch.stack([concatenated_signals[name] for name in cheap_names], dim=-1)
    probe_cheap = _fit_probe(cheap_feature_matrix, benefit)
    probe_cheap["signals"] = cheap_names
    return {
        "batches": batches,
        "examples": int(last_benefit.numel()),
        "mean_extra_loop_benefit": benefit.mean().item(),
        "positive_benefit_rate": benefit.gt(0).float().mean().item(),
        "probe": probe,
        "probe_cheap": probe_cheap,
        "signals": signal_metrics,
        "transitions": int(benefit.numel()),
    }


def main() -> None:
    parser = ArgumentParser()
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--tokens", required=True)
    parser.add_argument("--sequence-length", type=int, required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--max-loops", type=int, default=2)
    parser.add_argument("--max-batches", type=int)
    parser.add_argument("--topk-candidates", type=int, default=32)
    parser.add_argument("--device")
    args = parser.parse_args()

    device = torch.device(args.device) if args.device else select_device()
    payload = torch.load(args.checkpoint, map_location=device, weights_only=True)
    model = MUSEModel(MUSEConfig(**payload["model_config"]))
    model.load_state_dict(payload["model"])
    metrics = evaluate_routing(
        model,
        TokenBlockDataset(args.tokens, args.sequence_length),
        args.batch_size,
        args.max_loops,
        device,
        args.max_batches,
        args.topk_candidates,
    )
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    Path(args.output).write_text(dumps(metrics, indent=2) + "\n")
    print(dumps(metrics, indent=2))


if __name__ == "__main__":
    main()

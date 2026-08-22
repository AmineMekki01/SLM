from argparse import ArgumentParser
from json import dumps
from math import exp
from pathlib import Path
from time import monotonic

import torch
import torch.nn.functional as F

from muse_lm.config import MUSEConfig
from muse_lm.data import TokenBlockDataset
from muse_lm.model import MUSEModel
from muse_lm.objectives import effective_rank, future_objective
from muse_lm.routing import convergence_score
from muse_lm.training import select_device


def _synchronize(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    elif device.type == "mps":
        torch.mps.synchronize()


@torch.inference_mode()
def validate(
    model: MUSEModel,
    dataset: TokenBlockDataset,
    batch_size: int,
    loops: int,
    device: torch.device,
    max_batches: int | None = None,
    future_offset: int = 4,
    future_span: int = 4,
) -> dict[str, float | int | list[float]]:
    if batch_size <= 0:
        raise ValueError("batch_size must be positive")
    if len(dataset) == 0:
        raise ValueError("validation dataset has no complete blocks")
    model.to(device).eval()
    total_loss = 0.0
    predicted_tokens = 0
    batches = min((len(dataset) + batch_size - 1) // batch_size, max_batches or len(dataset))
    utilization = torch.zeros(model.config.future_hypotheses, device=device)
    future_match = 0.0
    future_diversity = 0.0
    convergence = 0.0
    rank = 0.0
    _synchronize(device)
    started = monotonic()
    for batch_index in range(batches):
        start = batch_index * batch_size
        stop = min(start + batch_size, len(dataset))
        batch = torch.stack([dataset[index] for index in range(start, stop)]).to(device)
        output = model(batch, loops=loops)
        logits = output.logits[:, :-1].float()
        labels = batch[:, 1:]
        total_loss += F.cross_entropy(
            logits.flatten(0, 1),
            labels.flatten(),
            reduction="sum",
        ).item()
        predicted_tokens += labels.numel()
        objective = future_objective(
            output.future_predictions[-1],
            output.hidden_states,
            future_offset,
            future_span,
        )
        utilization += objective.utilization
        future_match += objective.matching.item()
        future_diversity += objective.diversity.item()
        if len(output.future_predictions) > 1 and model.config.future_hypotheses > 1:
            convergence += convergence_score(
                output.future_predictions[-1].probabilities,
                output.future_predictions[-2].probabilities,
            ).mean().item()
        if batch_index < 10:
            rank += effective_rank(output.hidden_states)
    _synchronize(device)
    elapsed = monotonic() - started
    average_loss = total_loss / predicted_tokens
    utilization = utilization / utilization.sum().clamp_min(1.0)
    return {
        "batches": batches,
        "cross_entropy": average_loss,
        "effective_rank": rank / min(batches, 10),
        "future_diversity": future_diversity / batches,
        "future_match": future_match / batches,
        "hypothesis_utilization": utilization.cpu().tolist(),
        "loops": loops,
        "parameters": model.num_parameters(),
        "perplexity": exp(min(average_loss, 50.0)),
        "seconds": elapsed,
        "tokens": predicted_tokens,
        "tokens_per_second": predicted_tokens / elapsed,
        "mean_convergence_score": (
            convergence / batches
            if loops > 1 and model.config.future_hypotheses > 1
            else 0.0
        ),
    }


def main() -> None:
    parser = ArgumentParser()
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--tokens", required=True)
    parser.add_argument("--sequence-length", type=int, required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--loops", type=int, default=1)
    parser.add_argument("--max-batches", type=int)
    parser.add_argument("--device")
    args = parser.parse_args()

    device = torch.device(args.device) if args.device else select_device()
    payload = torch.load(args.checkpoint, map_location=device, weights_only=True)
    model = MUSEModel(MUSEConfig(**payload["model_config"]))
    model.load_state_dict(payload["model"])
    metrics = validate(
        model,
        TokenBlockDataset(args.tokens, args.sequence_length),
        args.batch_size,
        args.loops,
        device,
        args.max_batches,
    )
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    Path(args.output).write_text(dumps(metrics, indent=2) + "\n")
    print(dumps(metrics, indent=2))


if __name__ == "__main__":
    main()

from argparse import ArgumentParser
from json import dumps
from pathlib import Path

import lm_eval
import torch

from muse_lm.evaluation import load_checkpoint
from muse_lm.harness import MUSEHarness
from muse_lm.training import select_device


def main() -> None:
    parser = ArgumentParser()
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--tokenizer", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument(
        "--tasks",
        nargs="+",
        default=["hellaswag", "arc_easy", "piqa", "winogrande", "wikitext"],
    )
    parser.add_argument("--loops", nargs="+", type=int, default=[1])
    parser.add_argument("--limit", type=float)
    parser.add_argument("--device")
    args = parser.parse_args()

    device = torch.device(args.device) if args.device else select_device()
    all_results = {}
    for loops in args.loops:
        scorer = load_checkpoint(args.checkpoint, args.tokenizer, device, loops)
        results = lm_eval.simple_evaluate(
            model=MUSEHarness(scorer, str(Path(args.tokenizer).resolve())),
            tasks=args.tasks,
            num_fewshot=0,
            batch_size=1,
            device=str(device),
            limit=args.limit,
        )
        all_results[str(loops)] = results
    Path(args.output).write_text(dumps(all_results, indent=2, default=str) + "\n")


if __name__ == "__main__":
    main()

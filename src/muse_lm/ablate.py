from argparse import ArgumentParser
from json import dumps, loads
from pathlib import Path

from muse_lm.ablations import ablation_plan, run_ablations
from muse_lm.config import MUSEConfig
from muse_lm.data import TokenBlockDataset
from muse_lm.training import TrainingConfig


def main() -> None:
    parser = ArgumentParser()
    parser.add_argument("--train-bin", required=True)
    parser.add_argument("--run-root", required=True)
    parser.add_argument("--model-config")
    parser.add_argument("--proxy", action="store_true")
    parser.add_argument("--tiny", action="store_true")
    parser.add_argument("--sequence-length", type=int, default=512)
    parser.add_argument("--steps", type=int, default=1_000)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--warmup-steps", type=int, default=100)
    parser.add_argument("--decay-steps", type=int, default=200)
    parser.add_argument(
        "--precision",
        choices=("float32", "float16", "bfloat16"),
        default="float32",
    )
    parser.add_argument("--activation-checkpointing", action="store_true")
    parser.add_argument("--variants", nargs="+")
    args = parser.parse_args()

    if sum((args.tiny, args.proxy, bool(args.model_config))) > 1:
        parser.error("--tiny, --proxy, and --model-config are mutually exclusive")
    if args.model_config:
        model_config = MUSEConfig(**loads(Path(args.model_config).read_text()))
    elif args.proxy:
        model_config = MUSEConfig.proxy()
    else:
        model_config = MUSEConfig.tiny() if args.tiny else MUSEConfig()
    training_config = TrainingConfig(
        max_steps=args.steps,
        batch_size=args.batch_size,
        warmup_steps=args.warmup_steps,
        decay_steps=args.decay_steps,
        precision=args.precision,
        activation_checkpointing=args.activation_checkpointing,
    )
    results = run_ablations(
        ablation_plan(model_config, training_config),
        TokenBlockDataset(args.train_bin, args.sequence_length),
        args.run_root,
        set(args.variants) if args.variants else None,
    )
    Path(args.run_root).mkdir(parents=True, exist_ok=True)
    (Path(args.run_root) / "summary.json").write_text(dumps(results, indent=2) + "\n")


if __name__ == "__main__":
    main()

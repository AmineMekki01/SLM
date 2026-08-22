from argparse import ArgumentParser
from json import loads
from pathlib import Path

from muse_lm.config import MUSEConfig
from muse_lm.data import TokenBlockDataset
from muse_lm.model import MUSEModel
from muse_lm.objectives import ObjectiveWeights
from muse_lm.training import TrainingConfig, train


def main() -> None:
    parser = ArgumentParser()
    parser.add_argument("--train-bin", required=True)
    parser.add_argument("--run-dir", required=True)
    parser.add_argument("--model-config")
    parser.add_argument("--proxy", action="store_true")
    parser.add_argument("--tiny", action="store_true")
    parser.add_argument("--sequence-length", type=int, default=512)
    parser.add_argument("--steps", type=int, default=1_000)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--gradient-accumulation", type=int, default=1)
    parser.add_argument("--learning-rate", type=float, default=3e-4)
    parser.add_argument("--warmup-steps", type=int, default=100)
    parser.add_argument("--decay-steps", type=int, default=200)
    parser.add_argument("--loops", type=int, default=1)
    parser.add_argument(
        "--precision",
        choices=("float32", "float16", "bfloat16"),
        default="float32",
    )
    parser.add_argument("--activation-checkpointing", action="store_true")
    parser.add_argument("--future-match-weight", type=float, default=0.0)
    parser.add_argument("--future-router-weight", type=float, default=0.0)
    parser.add_argument("--balance-weight", type=float, default=0.0)
    parser.add_argument("--diversity-weight", type=float, default=0.0)
    parser.add_argument("--draft-weight", type=float, default=0.0)
    parser.add_argument("--value-weight", type=float, default=0.0)
    parser.add_argument("--auxiliary-start-step", type=int, default=0)
    parser.add_argument("--auxiliary-warmup-steps", type=int, default=0)
    parser.add_argument("--sample-blocks", type=int)
    parser.add_argument("--resume")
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
        gradient_accumulation=args.gradient_accumulation,
        learning_rate=args.learning_rate,
        warmup_steps=args.warmup_steps,
        decay_steps=args.decay_steps,
        loops=args.loops,
        precision=args.precision,
        activation_checkpointing=args.activation_checkpointing,
        sample_blocks=args.sample_blocks,
        auxiliary_start_step=args.auxiliary_start_step,
        auxiliary_warmup_steps=args.auxiliary_warmup_steps,
        objective_weights=ObjectiveWeights(
            args.future_match_weight,
            args.future_router_weight,
            args.balance_weight,
            args.diversity_weight,
            args.draft_weight,
            args.value_weight,
        ),
    )
    dataset = TokenBlockDataset(args.train_bin, args.sequence_length)
    metrics = train(
        MUSEModel(model_config),
        dataset,
        training_config,
        args.run_dir,
        resume=args.resume,
    )
    print(metrics)


if __name__ == "__main__":
    main()

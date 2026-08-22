from argparse import ArgumentParser
from json import dumps, loads
from pathlib import Path

from muse_lm.data import (
    ContaminationIndex,
    TextTokenizer,
    curriculum_documents,
    deduplicate_documents,
    iter_documents,
    prepare_token_file,
    validation_split,
)


def main() -> None:
    parser = ArgumentParser()
    parser.add_argument("--input", nargs="+", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--text-field", default="text")
    parser.add_argument("--vocab-size", type=int, default=8192)
    parser.add_argument("--tokenizer")
    parser.add_argument("--validation-fraction", type=float, default=0.01)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--curriculum-buffer", type=int, default=10_000)
    parser.add_argument("--contamination-jsonl")
    parser.add_argument("--minimum-contamination-coverage", type=float, default=0.5)
    args = parser.parse_args()

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    contamination = None
    if args.contamination_jsonl:
        references = {}
        with Path(args.contamination_jsonl).open() as source:
            for line in source:
                record = loads(line)
                references[str(record["id"])] = str(record["text"])
        contamination = ContaminationIndex(references)

    def documents(split_name: str):
        source = deduplicate_documents(iter_documents(args.input, args.text_field))
        for document in source:
            if validation_split(document, args.validation_fraction, args.seed) != split_name:
                continue
            if contamination and contamination.matches(
                document,
                args.minimum_contamination_coverage,
            ):
                continue
            yield document

    tokenizer = (
        TextTokenizer.load(args.tokenizer)
        if args.tokenizer
        else TextTokenizer.train(documents("train"), args.vocab_size)
    )
    tokenizer_path = output_dir / "tokenizer.json"
    tokenizer.save(tokenizer_path)
    train_metadata = prepare_token_file(
        curriculum_documents(documents("train"), args.curriculum_buffer),
        tokenizer,
        output_dir / "train.bin",
    )
    validation_metadata = prepare_token_file(
        documents("validation"),
        tokenizer,
        output_dir / "validation.bin",
    )
    report = {
        "tokenizer": str(tokenizer_path),
        "vocab_size": tokenizer.vocab_size,
        "train": train_metadata,
        "validation": validation_metadata,
    }
    (output_dir / "report.json").write_text(dumps(report, indent=2) + "\n")
    print(dumps(report, indent=2))


if __name__ == "__main__":
    main()

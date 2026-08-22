from argparse import ArgumentParser
from collections.abc import Iterable, Iterator, Mapping
from hashlib import sha256
from json import dumps
from pathlib import Path
from re import sub


def format_gsm8k(records: Iterable[Mapping]) -> Iterator[dict[str, str]]:
    for record in records:
        reasoning, separator, answer = str(record["answer"]).rpartition("####")
        if not separator:
            raise ValueError("GSM8K answer has no final-answer delimiter")
        reasoning = sub(r"<<[^>]+>>", "", reasoning).strip()
        text = f"Question: {record['question']}\nReasoning: {reasoning}\nAnswer: {answer.strip()}"
        yield {
            "id": sha256(text.encode()).hexdigest(),
            "license": "MIT",
            "source": "openai/gsm8k/main/train",
            "text": text,
        }


def format_openbookqa(records: Iterable[Mapping]) -> Iterator[dict[str, str]]:
    for record in records:
        labels = list(record["choices"]["label"])
        choices = list(record["choices"]["text"])
        answer_label = str(record["answerKey"])
        if answer_label not in labels:
            raise ValueError("OpenBookQA answer label is absent from choices")
        answer = choices[labels.index(answer_label)]
        rendered_choices = "\n".join(f"{label}. {choice}" for label, choice in zip(labels, choices))
        fact = str(record.get("fact1", "")).strip()
        evidence = f"Science fact: {fact}\n" if fact else ""
        text = (
            f"{evidence}Question: {record['question_stem']}\nChoices:\n{rendered_choices}\n"
            f"Answer: {answer_label}. {answer}"
        )
        yield {
            "id": sha256(text.encode()).hexdigest(),
            "license": "Apache-2.0",
            "source": "allenai/openbookqa/additional/train",
            "text": text,
        }


def main() -> None:
    parser = ArgumentParser()
    parser.add_argument("--source", choices=("gsm8k", "openbookqa"), required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()

    try:
        from datasets import load_dataset
    except ModuleNotFoundError as error:
        raise SystemExit("install data support with: uv sync --extra data") from error
    if args.source == "gsm8k":
        records = format_gsm8k(load_dataset("openai/gsm8k", "main", split="train"))
    else:
        records = format_openbookqa(
            load_dataset("allenai/openbookqa", "additional", split="train")
        )
    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    temporary = output_path.with_suffix(output_path.suffix + ".tmp")
    count = 0
    with temporary.open("w", encoding="utf-8") as output:
        for record in records:
            output.write(dumps(record, ensure_ascii=False) + "\n")
            count += 1
    temporary.replace(output_path)
    print(dumps({"examples": count, "output": str(output_path), "source": args.source}, indent=2))


if __name__ == "__main__":
    main()

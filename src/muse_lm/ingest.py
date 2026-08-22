from argparse import ArgumentParser
from collections.abc import Iterable, Mapping
from hashlib import sha256
from json import dumps
from pathlib import Path


def ingest_records(
    records: Iterable[Mapping],
    output_path: str | Path,
    text_field: str,
    source: str,
    license_name: str,
    max_documents: int | None = None,
    max_bytes: int | None = None,
) -> dict[str, int | str]:
    if max_documents is not None and max_documents <= 0:
        raise ValueError("max_documents must be positive")
    if max_bytes is not None and max_bytes <= 0:
        raise ValueError("max_bytes must be positive")
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    temporary = output_path.with_suffix(output_path.suffix + ".tmp")
    seen = set()
    documents = 0
    bytes_written = 0
    duplicates = 0
    empty = 0
    with temporary.open("w", encoding="utf-8") as output:
        for record in records:
            text = record.get(text_field)
            if not isinstance(text, str) or not text.strip():
                empty += 1
                continue
            encoded = text.encode()
            digest = sha256(encoded).hexdigest()
            if digest in seen:
                duplicates += 1
                continue
            if max_bytes is not None and bytes_written + len(encoded) > max_bytes:
                break
            seen.add(digest)
            output.write(
                dumps(
                    {
                        "id": digest,
                        "license": license_name,
                        "source": source,
                        "text": text,
                    },
                    ensure_ascii=False,
                )
                + "\n"
            )
            documents += 1
            bytes_written += len(encoded)
            if max_documents is not None and documents >= max_documents:
                break
    temporary.replace(output_path)
    report = {
        "bytes": bytes_written,
        "documents": documents,
        "duplicates": duplicates,
        "empty": empty,
        "license": license_name,
        "source": source,
    }
    output_path.with_suffix(output_path.suffix + ".report.json").write_text(
        dumps(report, indent=2) + "\n"
    )
    return report


def main() -> None:
    parser = ArgumentParser()
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--config")
    parser.add_argument("--split", default="train")
    parser.add_argument("--revision")
    parser.add_argument("--text-field", default="text")
    parser.add_argument("--output", required=True)
    parser.add_argument("--source", required=True)
    parser.add_argument("--license", required=True)
    parser.add_argument("--max-documents", type=int)
    parser.add_argument("--max-bytes", type=int)
    args = parser.parse_args()

    try:
        from datasets import load_dataset
    except ModuleNotFoundError as error:
        raise SystemExit("install data support with: uv sync --extra data") from error
    dataset = load_dataset(
        args.dataset,
        args.config,
        split=args.split,
        revision=args.revision,
        streaming=True,
    )
    report = ingest_records(
        dataset,
        args.output,
        args.text_field,
        args.source,
        args.license,
        args.max_documents,
        args.max_bytes,
    )
    print(dumps(report, indent=2))


if __name__ == "__main__":
    main()

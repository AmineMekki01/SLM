from argparse import ArgumentParser
from collections.abc import Iterator, Mapping
from json import dumps
from pathlib import Path


def _leaf_tasks(tasks: Mapping) -> Iterator[tuple[str, object]]:
    for name, task in tasks.items():
        if isinstance(task, Mapping):
            yield from _leaf_tasks(task)
        else:
            yield str(name), task


def main() -> None:
    parser = ArgumentParser()
    parser.add_argument(
        "--tasks",
        nargs="+",
        default=["hellaswag", "arc_easy", "piqa", "winogrande", "wikitext"],
    )
    parser.add_argument("--output", required=True)
    args = parser.parse_args()

    try:
        from lm_eval.tasks import TaskManager, get_task_dict
    except ModuleNotFoundError as error:
        raise SystemExit("install evaluation support with: uv sync --extra eval") from error
    task_dict = get_task_dict(args.tasks, TaskManager())
    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    records = 0
    with output_path.open("w", encoding="utf-8") as output:
        for task_name, task in _leaf_tasks(task_dict):
            documents = task.test_docs() if task.has_test_docs() else task.validation_docs()
            for index, document in enumerate(documents):
                try:
                    text = task.doc_to_decontamination_query(document)
                except (AttributeError, SyntaxError, TypeError, ValueError):
                    text = task.doc_to_text(document)
                    try:
                        choices = (
                            task.doc_to_choice(document)
                            if task.config.doc_to_choice is not None
                            else None
                        )
                    except (AttributeError, TypeError):
                        choices = None
                    if choices:
                        text = " ".join((text, *map(str, choices)))
                if not isinstance(text, str) or not text.strip():
                    continue
                output.write(
                    dumps(
                        {
                            "id": f"{task_name}:{index}",
                            "task": task_name,
                            "text": text,
                        },
                        ensure_ascii=False,
                    )
                    + "\n"
                )
                records += 1
    print(dumps({"output": str(output_path), "records": records}, indent=2))


if __name__ == "__main__":
    main()

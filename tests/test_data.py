from json import dumps

import torch

from muse_lm.data import (
    ContaminationIndex,
    TextTokenizer,
    TokenBlockDataset,
    curriculum_documents,
    deduplicate_documents,
    iter_documents,
    prepare_token_file,
    validation_split,
)

DOCUMENTS = [
    "A fox crossed the quiet garden at sunrise.",
    "The student compared two possible answers before choosing one.",
    "Small models benefit from carefully filtered educational text.",
]


def test_document_reading_deduplication_and_curriculum(tmp_path) -> None:
    text_path = tmp_path / "documents.txt"
    jsonl_path = tmp_path / "documents.jsonl"
    text_path.write_text(DOCUMENTS[0] + "\n" + DOCUMENTS[0] + "\n")
    jsonl_path.write_text(dumps({"text": DOCUMENTS[1]}) + "\n")

    documents = list(deduplicate_documents(iter_documents((text_path, jsonl_path))))
    ordered = list(curriculum_documents(reversed(documents), buffer_size=10))

    assert documents == DOCUMENTS[:2]
    assert set(ordered) == set(documents)
    assert validation_split(DOCUMENTS[0], seed=7) == validation_split(DOCUMENTS[0], seed=7)


def test_contamination_index_finds_reused_benchmark_text() -> None:
    reference = "A person drops a glass on a stone floor and it breaks into several pieces"
    index = ContaminationIndex({"example-1": reference}, shingle_size=4)

    contaminated = "Training note: " + reference + ". This outcome is expected."

    assert index.matches(contaminated) == {"example-1": 1.0}
    assert index.matches("A completely unrelated short document about astronomy.") == {}


def test_tokenizer_round_trip_and_token_blocks(tmp_path) -> None:
    tokenizer = TextTokenizer.train(DOCUMENTS * 4, vocab_size=300)
    tokenizer_path = tmp_path / "tokenizer.json"
    tokenizer.save(tokenizer_path)
    loaded = TextTokenizer.load(tokenizer_path)

    text = "A fox crossed the garden."
    assert loaded.decode(loaded.encode(text)) == text

    token_path = tmp_path / "train.bin"
    metadata = prepare_token_file(DOCUMENTS, loaded, token_path)
    dataset = TokenBlockDataset(token_path, sequence_length=4)

    assert metadata["documents"] == len(DOCUMENTS)
    assert metadata["tokens"] > 4
    assert len(dataset) > 0
    assert dataset[0].shape == (4,)
    assert dataset[0].dtype == torch.int64

from json import loads

from muse_lm.ingest import ingest_records


def test_ingest_records_tracks_provenance_and_deduplicates(tmp_path) -> None:
    output = tmp_path / "corpus.jsonl"
    records = [
        {"text": "first document"},
        {"text": "first document"},
        {"text": ""},
        {"text": "second document"},
    ]

    report = ingest_records(
        records,
        output,
        "text",
        "test-source",
        "test-license",
    )
    written = [loads(line) for line in output.read_text().splitlines()]

    assert report["documents"] == 2
    assert report["duplicates"] == 1
    assert report["empty"] == 1
    assert {record["text"] for record in written} == {"first document", "second document"}
    assert all(record["source"] == "test-source" for record in written)
    assert all(record["license"] == "test-license" for record in written)

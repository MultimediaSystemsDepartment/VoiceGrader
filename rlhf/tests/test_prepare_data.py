from pathlib import Path

import prepare_data
from prepare_data import _config_path, _deduplicate_rows, _split_by_transcript


def test_admedvoice_split_keeps_repeated_transcripts_together() -> None:
    rows = [
        {"file_path": "one.wav", "transcript": "Repeated phrase"},
        {"file_path": "two.wav", "transcript": "Repeated   phrase"},
        {"file_path": "three.wav", "transcript": "Unique phrase"},
        {"file_path": "four.wav", "transcript": "Another phrase"},
    ]

    train, test = _split_by_transcript(rows, test_ratio=0.25, seed=42)

    train_texts = {" ".join(row["transcript"].split()) for row in train}
    test_texts = {" ".join(row["transcript"].split()) for row in test}
    assert train_texts.isdisjoint(test_texts)
    assert sorted(train + test, key=lambda row: row["file_path"]) == sorted(
        rows, key=lambda row: row["file_path"]
    )


def test_admedvoice_rows_deduplicate_paths_and_reject_conflicts() -> None:
    repeated = {"file_path": "one.wav", "transcript": "Same phrase"}
    rows, conflicts = _deduplicate_rows([repeated, repeated])
    assert rows == [repeated]
    assert conflicts == []

    rows, conflicts = _deduplicate_rows([
        repeated,
        {"file_path": "one.wav", "transcript": "Different phrase"},
        {"file_path": "two.wav", "transcript": "Usable phrase"},
    ])
    assert rows == [{"file_path": "two.wav", "transcript": "Usable phrase"}]
    assert conflicts == ["one.wav"]


def test_manifest_config_paths_are_project_relative() -> None:
    assert _config_path(prepare_data.ROOT / "_data" / "manifest.csv") == (
        "_data/manifest.csv"
    )
    assert _config_path(Path("/external/manifest.csv")) == "/external/manifest.csv"

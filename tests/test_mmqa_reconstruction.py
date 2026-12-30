"""Offline MMQA reconstruction tests. All source values below are synthetic."""

import csv
import hashlib
import io
import json
import zipfile
from email.message import Message

import pytest

from experiments import reconstruct_mmqa as mmqa
from tqa_experiments.source_adapters import SourceTooLargeError, mmqa_input
from tqa_experiments.source_catalog import configured_source_entries


def example():
    return {
        "id_": 7,
        "Question": "Which ID has the lowest price?",
        "SQL": "SELECT id FROM sales ORDER BY price LIMIT 1",
        "table_names": ["sales", "labels"],
        "primary_keys": ["id"],
        "foreign_keys": [],
        "tables": [
            {"table_columns": ["id", "price"], "table_content": [[1, 2.5], [2, 1.5]]},
            {"table_columns": ["id", "label"], "table_content": [[1, "A"], [2, "B"]]},
        ],
        "answer": "unused upstream string",
    }


@pytest.fixture
def sample(tmp_path, monkeypatch):
    record = example()
    # Use an offset that cannot be inferred from the source ID or character count.
    prefix = '[{"note": "é"}, '.encode()
    value = json.dumps(record).encode()
    raw = prefix + value + b"]"
    file = {
        "name": "fixture.json",
        "url": "https://example.org/fixture.json",
        "bytes": len(raw),
        "sha256": hashlib.sha256(raw).hexdigest(),
    }
    rows = [
        {
            "entry_id": "two_table_7",
            "source": "two",
            "source_id": "7",
            "offset": str(len(prefix)),
            "length": str(len(value)),
            "cohort": "evaluation",
            "input_sha256": mmqa.digest(mmqa_input(record)),
            "answer_sha256": mmqa.digest([[2.0]]),
        }
    ]
    monkeypatch.setattr(
        mmqa, "load_manifest", lambda: ({"files": {"two": file}, "evaluation_entries": 1}, rows)
    )
    folder = tmp_path / "sources/upstream/mmqa"
    folder.mkdir(parents=True)
    path = folder / file["name"]
    path.write_bytes(raw)
    return path


def test_selection_matches_published_cases():
    spec, rows = mmqa.load_manifest()
    assert len(rows) == 465
    assert len({(r["source"], r["source_id"]) for r in rows}) == 465
    assert sum(r["cohort"] != "pool" for r in rows) == 150
    ids = [r["entry_id"] for r in rows if r["cohort"] == "evaluation"]
    assert len(ids) == 141
    for row in rows:
        assert int(row["offset"]) + int(row["length"]) <= spec["files"][row["source"]]["bytes"]
    study = json.loads((mmqa.CONFIG / "study.json").read_text(encoding="utf-8"))
    expected = {
        hashlib.sha256(f"mixed:MMQA:{seed}:{key}".encode()).hexdigest()[:15]
        for key in ids
        for seed in study["construction_seeds"]
    }
    with (
        zipfile.ZipFile(mmqa.CONFIG.parent / "measurements.zip") as archive,
        io.TextIOWrapper(archive.open("records/mixed.csv"), encoding="utf-8") as stream,
    ):
        observed = {r["case"] for r in csv.DictReader(stream) if r["dataset"] == "MMQA"}
    assert len(expected) == 423
    assert observed == expected


def test_adapter_preserves_column_types_and_table_count():
    data = example()
    data["table_names"].extend(["third", "fourth"])
    data["tables"].extend([data["tables"][1]] * 2)
    entry = mmqa_input(data)
    assert entry["id_"] == "4_table_7"
    assert type(entry["tables"]["tables"][0]["table_content"][0][0]) is float
    assert type(entry["tables"]["tables"][1]["table_content"][0][0]) is int
    assert type(data["tables"][0]["table_content"][0][0]) is int
    data["tables"][0]["table_content"] *= 50
    with pytest.raises(SourceTooLargeError):
        mmqa_input(data)


def test_round_trip_and_cache(tmp_path, sample, monkeypatch):
    def offline(*args, **kwargs):
        pytest.fail("unexpected network request")

    monkeypatch.setattr(mmqa, "urlopen", offline)
    mmqa.run(tmp_path)
    mmqa.run(tmp_path, download=True)
    entries = list(configured_source_entries(tmp_path, "MMQA", 100))
    assert entries[0]["answer"] == [[2.0]]
    clean_path = tmp_path / "benchmarks/mmqa/clean_entries.jsonl"
    assert json.loads(clean_path.read_bytes())["entry"] == entries[0]
    sample.unlink()
    mmqa.run(tmp_path, verify_only=True)
    with pytest.raises(FileNotFoundError, match="--download"):
        mmqa.run(tmp_path)
    clean_path.write_bytes(b"changed")
    with pytest.raises(ValueError, match="differs"):
        mmqa.run(tmp_path, verify_only=True)
    assert clean_path.read_bytes() == b"changed"


def test_download_only_publishes_verified_file(tmp_path, sample, monkeypatch):
    raw = sample.read_bytes()
    sample.unlink()

    def fetch(data):
        response = io.BytesIO(data)
        response.headers = Message()
        response.headers["Content-Type"] = "application/octet-stream"
        monkeypatch.setattr(mmqa, "urlopen", lambda url, timeout: response)

    fetch(raw[:-1])
    with pytest.raises(ValueError, match="size"):
        mmqa.run(tmp_path, download=True)
    assert not sample.exists()
    fetch(raw[:-1] + b"!")
    with pytest.raises(ValueError, match="SHA-256"):
        mmqa.run(tmp_path, download=True)
    assert not sample.exists()
    fetch(raw)
    mmqa.run(tmp_path, download=True)
    assert sample.read_bytes() == raw


@pytest.mark.parametrize("field", ["Question", "SQL", "tables", "answer"])
def test_modified_output_rejected_without_overwriting(tmp_path, sample, field):
    mmqa.run(tmp_path)
    path = tmp_path / "sources/normalized/mmqa_len_lt100.json"
    entries = json.loads(path.read_bytes())
    entries[0][field] = "changed"
    changed = json.dumps(entries).encode()
    path.write_bytes(changed)
    with pytest.raises(ValueError, match="mismatch"):
        mmqa.run(tmp_path, verify_only=True)
    with pytest.raises(ValueError, match="differs"):
        mmqa.run(tmp_path)
    assert path.read_bytes() == changed

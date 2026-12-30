"""Check the released selection and rebuild a small synthetic BIRD archive offline."""

import csv
import hashlib
import io
import json
import sqlite3
from collections import Counter
from contextlib import closing
from email.message import Message
from zipfile import ZipFile

import pytest

from experiments import reconstruct_bird as bird
from tqa_experiments.source_adapters import SourceTooLargeError, bird_input
from tqa_experiments.source_catalog import configured_source_entries


def test_seed_selections_match_recorded_mixed_cases():
    _, rows = bird.load_manifest()
    assert len(rows) == 400
    assert len({r["source_index"] for r in rows}) == 400
    assert sum(bool(r["construction_seeds"]) for r in rows) == 234
    assert sum(bool(r["evaluation_seeds"]) for r in rows) == 181
    for field, n in (("construction_seeds", 150), ("evaluation_seeds", 124)):
        assert Counter(s for row in rows for s in row[field]) == {1701: n, 2701: n, 3701: n}
    cases = list(csv.DictReader(io.StringIO(bird.evaluation_cases(rows).decode())))
    assert len(cases) == 372
    with (
        ZipFile(bird.CONFIG.parent / "measurements.zip") as archive,
        io.TextIOWrapper(archive.open("records/mixed.csv"), encoding="utf-8") as stream,
    ):
        published = {
            (r["case"], r["seed"]) for r in csv.DictReader(stream) if r["dataset"] == "BIRD"
        }
    assert {(r["case"], r["seed"]) for r in cases} == published


@pytest.fixture
def sample(tmp_path, monkeypatch):
    db = tmp_path / "fixture.sqlite"
    with closing(sqlite3.connect(db)) as con:
        # Schema order differs from both alphabetical order and the query's join order.
        con.execute("CREATE TABLE z (n INTEGER)")
        con.execute("CREATE TABLE unused (x TEXT)")
        con.execute("CREATE TABLE a (n INTEGER)")
        con.executemany("INSERT INTO z VALUES (?)", [(i,) for i in range(101)])
        con.execute("INSERT INTO a VALUES (1)")
        con.commit()
    question = {
        "question_id": 1,
        "db_id": "demo",
        "question": "How many rows?",
        "SQL": "SELECT COUNT(*) FROM a CROSS JOIN z",
    }
    inner = io.BytesIO()
    with ZipFile(inner, "w") as z:
        z.write(db, "dev_databases/demo/demo.sqlite")
    archive = tmp_path / "dev.zip"
    with ZipFile(archive, "w") as z:
        z.writestr("release/dev.json", json.dumps([{}, question]))
        z.writestr("release/dev_databases.zip", inner.getvalue())
    entry = {
        "id_": "bird_1_demo",
        "Question": question["question"],
        "SQL": question["SQL"],
        "table_names": ["z", "a"],
        "foreign_keys": [],
        "primary_keys": [],
        "used_keys": [],
        "tables": {
            "table_names": ["z", "a"],
            "tables": [
                {"table_columns": ["n"], "table_content": [[i] for i in range(100)]},
                {"table_columns": ["n"], "table_content": [[1]]},
            ],
        },
        "answer": [[100]],
        "_row_count": 1,
    }
    expected = json.dumps([entry]).encode()
    spec = {
        "archive": {
            "name": "dev.zip",
            "url": "https://example.org/dev.zip",
            "bytes": archive.stat().st_size,
            "sha256": hashlib.sha256(archive.read_bytes()).hexdigest(),
        },
        "release": "release",
        "normalized_bytes": len(expected),
        "normalized_sha256": hashlib.sha256(expected).hexdigest(),
        "evaluation_entries": 1,
    }
    row = {
        "entry_id": "bird_1_demo",
        "source_index": 1,
        "table_indices": [0, 2],
        "construction_seeds": [1701, 2701],
        "evaluation_seeds": [2701],
        "answer_sha256": bird.digest([[100]]),
    }
    monkeypatch.setattr(bird, "load_manifest", lambda: (spec, [row]))
    return archive, expected


def test_archive_round_trip_and_offline_verification(tmp_path, sample, monkeypatch):
    archive, expected = sample
    root = tmp_path / "out"
    monkeypatch.setattr(bird, "urlopen", lambda *a, **kw: pytest.fail("unexpected download"))
    bird.run(root, source_dir=tmp_path)
    bird.run(root, archive=archive)
    assert (root / "sources/normalized/bird.json").read_bytes() == expected
    clean = json.loads((root / "benchmarks/bird/clean_entries.jsonl").read_bytes())
    assert [clean["entry"]] == list(configured_source_entries(root, "BIRD", 100))
    archive.unlink()
    bird.run(root, verify_only=True)
    with pytest.raises(FileNotFoundError, match="--download"):
        bird.run(root)


def test_download_and_reuse(tmp_path, sample, monkeypatch):
    archive, _ = sample
    response = io.BytesIO(archive.read_bytes())
    response.headers = Message()
    response.headers["Content-Type"] = "application/zip"
    monkeypatch.setattr(bird, "urlopen", lambda url, timeout: response)
    bird.run(tmp_path, download=True)
    monkeypatch.setattr(bird, "urlopen", lambda *a, **kw: pytest.fail("unexpected download"))
    bird.run(tmp_path, download=True)
    assert (tmp_path / "sources/upstream/bird/dev.zip").read_bytes() == archive.read_bytes()


def test_reject_changed_archive_before_extraction(tmp_path, sample):
    archive, _ = sample
    archive.write_bytes(b"!" + archive.read_bytes()[1:])
    with pytest.raises(ValueError, match="SHA-256"):
        bird.run(tmp_path, archive=archive)
    assert not (tmp_path / "sources/normalized/bird.json").exists()


@pytest.mark.parametrize(
    "name",
    [
        "sources/normalized/bird.json",
        "benchmarks/bird/clean_entries.jsonl",
        "benchmarks/bird/evaluation_cases.csv",
    ],
)
def test_altered_output_is_never_replaced(tmp_path, sample, name):
    archive, _ = sample
    bird.run(tmp_path, archive=archive)
    path = tmp_path / name
    path.write_bytes(b"changed")
    with pytest.raises(ValueError, match="differs"):
        bird.run(tmp_path, verify_only=True)
    with pytest.raises(ValueError, match="differs"):
        bird.run(tmp_path, archive=archive)
    assert path.read_bytes() == b"changed"


def test_maximum_cells_applies_across_tables():
    table = {"table_columns": list(range(40)), "table_content": [[1] * 40] * 100}
    q = {"question_id": 1, "db_id": "example", "SQL": "SELECT 1", "question": "One?"}
    assert bird_input(q, [("t1", table)])["table_names"] == ["t1"]
    with pytest.raises(SourceTooLargeError, match="4,000"):
        bird_input(q, [("t1", table), ("t2", table)])

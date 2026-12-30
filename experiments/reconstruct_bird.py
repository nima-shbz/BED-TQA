"""Rebuild and verify clean BED-TQA inputs from the pinned BIRD development archive."""

from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import shutil
import sqlite3
import tempfile
from collections import defaultdict
from http.client import HTTPException
from pathlib import Path
from urllib.request import urlopen
from zipfile import BadZipFile, ZipFile

from tqa_experiments.execution import QueryExecutionError, execute_reference
from tqa_experiments.reconstruction import (
    check_file,
    check_or_write,
    clean_jsonl,
    digest,
    load_selection,
    source_file,
)
from tqa_experiments.source_adapters import SourceCompatibilityError, bird_input, bird_tables

CONFIG = Path(__file__).resolve().parent / "config"


def load_manifest():
    spec, rows = load_selection(CONFIG, "BIRD")
    seeds = json.loads((CONFIG / "study.json").read_text(encoding="utf-8"))["construction_seeds"]
    for row in rows:
        row["source_index"] = int(row["source_index"])
        for field in ("table_indices", "construction_seeds", "evaluation_seeds"):
            row[field] = [int(v) for v in row[field].split()]
            if len(set(row[field])) != len(row[field]):
                raise ValueError(f"Duplicate {field} for {row['entry_id']}")
        if not set(row["evaluation_seeds"]) <= set(row["construction_seeds"]) <= set(seeds):
            raise ValueError(f"Invalid seed selection for {row['entry_id']}")
    for group in ("construction", "evaluation"):
        selections = [r[f"{group}_seeds"] for r in rows]
        if sum(map(bool, selections)) != spec[f"{group}_entries"] or any(
            sum(seed in s for s in selections) != spec[f"{group}_per_seed"] for seed in seeds
        ):
            raise ValueError(f"Unexpected BIRD {group} selection size")
    return spec, rows


def evaluation_cases(rows):
    """Map each selected question and seed to its published mixed.csv case ID."""
    stream = io.StringIO()
    writer = csv.writer(stream, lineterminator="\n")
    writer.writerow(["case", "entry_id", "seed"])
    pairs = [(s, row["entry_id"]) for row in rows for s in row["evaluation_seeds"]]
    for seed, key in sorted(pairs):
        case = hashlib.sha256(f"mixed:BIRD:{seed}:{key}".encode()).hexdigest()[:15]
        writer.writerow([case, key, seed])
    return stream.getvalue().encode("utf-8")


def copy_member(archive, name, target):
    # Always use a local filename. Never extract paths supplied by a ZIP member.
    with archive.open(name) as src, target.open("xb") as dst:
        shutil.copyfileobj(src, dst, length=1024 * 1024)


def reconstruct(archive, release, rows):
    """Read the nested archive one database at a time without keeping extracted databases."""
    with tempfile.TemporaryDirectory() as tmp:
        folder = Path(tmp)
        inner = folder / "databases.zip"
        with ZipFile(archive) as outer:
            questions = json.loads(outer.read(f"{release}/dev.json"))
            copy_member(outer, f"{release}/dev_databases.zip", inner)
        needed = defaultdict(set)
        selected = []
        for row in rows:
            index = row["source_index"]
            q = questions[index]
            db = q["db_id"]
            if q["question_id"] != index or row["entry_id"] != f"bird_{index}_{db}":
                raise ValueError(f"Source question mismatch for {row['entry_id']}")
            needed[db].update(row["table_indices"])
            selected.append((q, row["table_indices"]))

        tables = {}
        database = folder / "source.sqlite"
        with ZipFile(inner) as sources:
            for db, indices in needed.items():
                copy_member(sources, f"dev_databases/{db}/{db}.sqlite", database)
                tables[db] = bird_tables(database, indices)
                database.unlink()
    return [bird_input(q, [tables[q["db_id"]][i] for i in indices]) for q, indices in selected]


def check_snapshot(data, spec):
    if (
        len(data) != spec["normalized_bytes"]
        or hashlib.sha256(data).hexdigest() != spec["normalized_sha256"]
    ):
        raise ValueError("bird.json differs from the original study snapshot")


def run(root, source_dir=None, *, archive=None, download=False, verify_only=False):
    spec, rows = load_manifest()
    normalized = root / "sources/normalized/bird.json"
    benchmark = root / "benchmarks/bird"
    if verify_only:
        data = normalized.read_bytes()
        # Check the entire snapshot, including SQL, before executing anything from disk.
        check_snapshot(data, spec)
        entries = json.loads(data)
    else:
        if archive is None:
            folder = source_dir or root / "sources/upstream/bird"
            archive = source_file(folder, spec["archive"], download, opener=urlopen)
        else:
            check_file(archive, spec["archive"])
        entries = reconstruct(archive, spec["release"], rows)

    clean = []
    for entry, row in zip(entries, rows, strict=True):
        if entry["id_"] != row["entry_id"]:
            raise ValueError(f"Unexpected question order at {row['entry_id']}")
        answer = execute_reference(entry)
        if digest(answer) != row["answer_sha256"]:
            raise ValueError(
                f"Answer mismatch for {row['entry_id']} (SQLite {sqlite3.sqlite_version})"
            )
        entry["answer"] = answer
        # In the original BIRD file this field counts result rows, not source rows.
        entry["_row_count"] = len(answer)
        if row["construction_seeds"]:
            clean.append(entry)

    data = json.dumps(entries, ensure_ascii=False).encode("utf-8")
    check_snapshot(data, spec)
    check_or_write(
        {
            normalized: data,
            benchmark / "clean_entries.jsonl": clean_jsonl("BIRD", clean),
            benchmark / "evaluation_cases.csv": evaluation_cases(rows),
        },
        verify_only=verify_only,
    )
    n_cases = sum(len(row["evaluation_seeds"]) for row in rows)
    print(
        f"Verified {len(entries)} BIRD inputs and answers, {len(clean)} construction "
        f"questions, {spec['evaluation_entries']} main evaluation questions ({n_cases} cases)."
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--root", type=Path, default=Path("data"), help="Output root (default: data)"
    )
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--download", action="store_true", help="Download dev.zip if missing")
    mode.add_argument("--source-dir", type=Path, help="Directory containing the original dev.zip")
    mode.add_argument("--archive", type=Path, help="Local development ZIP with any filename")
    mode.add_argument("--verify-only", action="store_true", help="Recheck local outputs offline")
    args = parser.parse_args()
    try:
        run(**vars(args))
    except (
        OSError,
        ValueError,
        HTTPException,
        BadZipFile,
        sqlite3.Error,
        SourceCompatibilityError,
        QueryExecutionError,
    ) as e:
        parser.error(str(e))


if __name__ == "__main__":
    main()

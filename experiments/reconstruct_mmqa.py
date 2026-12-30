"""Rebuild the clean MMQA inputs from two pinned public JSON files."""

from __future__ import annotations

import argparse
import json
import sqlite3
from contextlib import ExitStack
from http.client import HTTPException
from pathlib import Path
from urllib.request import urlopen

from tqa_experiments.execution import QueryExecutionError, execute_reference
from tqa_experiments.reconstruction import (
    check_or_write,
    clean_jsonl,
    digest,
    load_selection,
    source_file,
)
from tqa_experiments.source_adapters import SourceCompatibilityError, mmqa_input

CONFIG = Path(__file__).resolve().parent / "config"


def load_manifest():
    spec, rows = load_selection(CONFIG, "MMQA-short")
    if (
        sum(r["cohort"] in {"evaluation", "construction"} for r in rows)
        != spec["construction_entries"]
        or sum(r["cohort"] == "evaluation" for r in rows) != spec["evaluation_entries"]
    ):
        raise ValueError("Unexpected MMQA selection or cohort sizes")
    return spec, rows


def reconstruct(sources, rows):
    # The byte ranges index the two checksum-verified arrays. Only decode selected records.
    entries = []
    with ExitStack() as stack:
        files = {key: stack.enter_context(path.open("rb")) for key, path in sources.items()}
        for row in rows:
            f = files[row["source"]]
            f.seek(int(row["offset"]))
            record = json.loads(f.read(int(row["length"])))
            if str(record["id_"]) != row["source_id"]:
                raise ValueError(f"Unexpected source ID for {row['entry_id']}")
            entries.append(mmqa_input(record))
    return entries


def validate(entries, rows, *, verify_only):
    if not isinstance(entries, list) or len(entries) != len(rows):
        raise ValueError(f"Expected {len(rows)} MMQA inputs")
    clean = []
    for entry, row in zip(entries, rows, strict=True):
        identifier = row["entry_id"]
        if not isinstance(entry, dict) or entry.get("id_") != identifier:
            raise ValueError(f"Unexpected entry or order at {identifier}")
        inputs = {k: v for k, v in entry.items() if k != "answer"}
        # Verify the entire input, including the reference SQL, before executing it.
        if digest(inputs) != row["input_sha256"]:
            raise ValueError(f"Input mismatch for {identifier}")
        answer = execute_reference(inputs)
        if digest(answer) != row["answer_sha256"]:
            raise ValueError(
                f"Reference answer mismatch for {identifier} (SQLite {sqlite3.sqlite_version})"
            )
        if verify_only and digest(entry.get("answer")) != row["answer_sha256"]:
            raise ValueError(f"Saved answer mismatch for {identifier}")
        entry["answer"] = answer
        if row["cohort"] in {"evaluation", "construction"}:
            clean.append(entry)
    return clean


def run(root, source_dir=None, *, download=False, verify_only=False):
    spec, rows = load_manifest()
    normalized = root / "sources/normalized/mmqa_len_lt100.json"
    clean_path = root / "benchmarks/mmqa/clean_entries.jsonl"
    if verify_only:
        entries = json.loads(normalized.read_text(encoding="utf-8"))
    else:
        folder = source_dir or root / "sources/upstream/mmqa"
        paths = {
            k: source_file(folder, f, download, opener=urlopen) for k, f in spec["files"].items()
        }
        entries = reconstruct(paths, rows)
    clean = validate(entries, rows, verify_only=verify_only)
    check_or_write(
        {
            normalized: (json.dumps(entries, ensure_ascii=False, indent=2) + "\n").encode("utf-8"),
            clean_path: clean_jsonl("MMQA", clean),
        },
        verify_only=verify_only,
    )
    print(
        f"Verified {len(entries)} MMQA inputs and answers, {len(clean)} construction "
        f"questions, {spec['evaluation_entries']} main evaluation questions."
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--root", type=Path, default=Path("data"), help="Output root (default: data)"
    )
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument(
        "--download", action="store_true", help="Fetch missing source files from Drive"
    )
    mode.add_argument("--source-dir", type=Path, help="Directory with both original JSON files")
    mode.add_argument("--verify-only", action="store_true", help="Recheck local outputs offline")
    args = parser.parse_args()
    try:
        run(**vars(args))
    except (OSError, ValueError, HTTPException, SourceCompatibilityError, QueryExecutionError) as e:
        parser.error(str(e))


if __name__ == "__main__":
    main()

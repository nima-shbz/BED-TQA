"""Rebuild the clean MMQA inputs from two pinned public JSON files."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import sqlite3
import tempfile
from contextlib import ExitStack
from http.client import HTTPException
from pathlib import Path
from urllib.request import urlopen

from tqa_experiments.execution import QueryExecutionError, execute_reference
from tqa_experiments.source_adapters import SourceCompatibilityError, mmqa_input

CONFIG = Path(__file__).resolve().parent / "config"


def digest(value):
    """Use the benchmark's canonical JSON encoding, including numeric types."""
    data = json.dumps(value, ensure_ascii=False, sort_keys=True).encode("utf-8")
    return hashlib.sha256(data).hexdigest()


def load_manifest():
    datasets = json.loads((CONFIG / "datasets.json").read_text(encoding="utf-8"))
    spec = next(d for d in datasets["included_datasets"] if d["name"] == "MMQA-short")
    path = CONFIG / spec["selection_manifest"]
    if hashlib.sha256(path.read_bytes()).hexdigest() != spec["selection_sha256"]:
        raise ValueError(f"{path.name} checksum mismatch. Restore the original manifest.")
    with path.open(encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    if (
        len(rows) != spec["normalized_entries"]
        or len({r["entry_id"] for r in rows}) != len(rows)
        or sum(r["cohort"] in {"evaluation", "construction"} for r in rows)
        != spec["construction_entries"]
        or sum(r["cohort"] == "evaluation" for r in rows) != spec["evaluation_entries"]
    ):
        raise ValueError("Unexpected MMQA selection or cohort sizes")
    return spec, rows


def check_file(path, spec):
    if path.stat().st_size != spec["bytes"]:
        raise ValueError(f"Unexpected size for {spec['name']}. Check the original download.")
    with path.open("rb") as f:
        if hashlib.file_digest(f, "sha256").hexdigest() != spec["sha256"]:
            raise ValueError(f"SHA-256 mismatch for {spec['name']}. Use the pinned release.")


def source_file(folder, spec, download):
    path = folder / spec["name"]
    if path.exists():
        check_file(path, spec)
        return path
    if not download:
        raise FileNotFoundError(f"Missing {path}. Supply --source-dir or use --download.")
    print(f"Downloading {path.name} ({spec['bytes'] / 1e6:.0f} MB)", flush=True)
    folder.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=folder) as tmp:
        partial = Path(tmp) / path.name
        with urlopen(spec["url"], timeout=120) as response, partial.open("wb") as out:
            if response.headers.get_content_type() == "text/html":
                raise ValueError(
                    "Drive returned a web page. Download manually and use --source-dir."
                )
            while chunk := response.read(1024 * 1024):
                out.write(chunk)
                if out.tell() > spec["bytes"]:
                    raise ValueError(f"Download exceeded the expected size for {path.name}")
        check_file(partial, spec)
        partial.replace(path)
    return path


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
            clean.append(
                {
                    "schema_version": 2,
                    "dataset": "MMQA",
                    "entry_id": identifier,
                    "entry": {**entry, "_source": {"dataset": "MMQA"}},
                }
            )
    return sorted(clean, key=lambda r: r["entry_id"])


def run(root, source_dir=None, *, download=False, verify_only=False):
    spec, rows = load_manifest()
    normalized = root / "sources/normalized/mmqa_len_lt100.json"
    clean_path = root / "benchmarks/mmqa/clean_entries.jsonl"
    if verify_only:
        entries = json.loads(normalized.read_text(encoding="utf-8"))
    else:
        folder = source_dir or root / "sources/upstream/mmqa"
        paths = {k: source_file(folder, f, download) for k, f in spec["files"].items()}
        entries = reconstruct(paths, rows)
    clean = validate(entries, rows, verify_only=verify_only)
    outputs = {
        normalized: json.dumps(entries, ensure_ascii=False, indent=2) + "\n",
        clean_path: "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in clean),
    }
    for path, content in outputs.items():
        if (verify_only or path.exists()) and path.read_bytes() != content.encode("utf-8"):
            raise ValueError(f"{path} differs from the expected output. Use a fresh --root.")
    if not verify_only:
        for path, content in outputs.items():
            if not path.exists():
                path.parent.mkdir(parents=True, exist_ok=True)
                with tempfile.TemporaryDirectory(dir=path.parent) as tmp:
                    staged = Path(tmp) / path.name
                    staged.write_bytes(content.encode("utf-8"))
                    staged.replace(path)
            print(path)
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

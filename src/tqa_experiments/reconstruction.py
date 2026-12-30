"""Shared file checks for rebuilding clean inputs from pinned source releases."""

from __future__ import annotations

import csv
import hashlib
import json
import tempfile
from pathlib import Path


def digest(value):
    """Use the benchmark's canonical JSON encoding, including numeric types."""
    data = json.dumps(value, ensure_ascii=False, sort_keys=True).encode("utf-8")
    return hashlib.sha256(data).hexdigest()


def load_selection(config: Path, dataset: str):
    datasets = json.loads((config / "datasets.json").read_text(encoding="utf-8"))
    spec = next(d for d in datasets["included_datasets"] if d["name"] == dataset)
    path = config / spec["selection_manifest"]
    if hashlib.sha256(path.read_bytes()).hexdigest() != spec["selection_sha256"]:
        raise ValueError(f"{path.name} checksum mismatch. Restore the original manifest.")
    with path.open(encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    if len(rows) != spec["normalized_entries"] or len({r["entry_id"] for r in rows}) != len(rows):
        raise ValueError(f"Unexpected {dataset} selection size or duplicate question")
    return spec, rows


def check_file(path: Path, spec):
    if path.stat().st_size != spec["bytes"]:
        raise ValueError(f"Unexpected size for {spec['name']}. Check the original download.")
    with path.open("rb") as f:
        if hashlib.file_digest(f, "sha256").hexdigest() != spec["sha256"]:
            raise ValueError(f"SHA-256 mismatch for {spec['name']}. Use the pinned release.")


def source_file(folder: Path, spec, download: bool, *, opener):
    """Cache a source only after verifying its expected size and SHA-256."""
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
        with opener(spec["url"], timeout=120) as response, partial.open("wb") as out:
            if response.headers.get_content_type() == "text/html":
                raise ValueError(
                    "Received a web page. Download the file manually and use --source-dir."
                )
            while chunk := response.read(1024 * 1024):
                out.write(chunk)
                if out.tell() > spec["bytes"]:
                    raise ValueError(f"Download exceeded the expected size for {path.name}")
        check_file(partial, spec)
        partial.replace(path)
    return path


def clean_jsonl(dataset: str, entries) -> bytes:
    """Serialize construction questions once, in benchmark entry ID order."""
    records = (
        {
            "schema_version": 2,
            "dataset": dataset,
            "entry_id": entry["id_"],
            "entry": {**entry, "_source": {"dataset": dataset}},
        }
        for entry in sorted(entries, key=lambda e: e["id_"])
    )
    return "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in records).encode("utf-8")


def check_or_write(outputs: dict[Path, bytes], *, verify_only: bool):
    """Check all existing outputs before publishing any missing ones."""
    for path, content in outputs.items():
        if (verify_only or path.exists()) and path.read_bytes() != content:
            raise ValueError(f"{path} differs from the expected output. Use a fresh --root.")
    if not verify_only:
        for path, content in outputs.items():
            if not path.exists():
                path.parent.mkdir(parents=True, exist_ok=True)
                with tempfile.TemporaryDirectory(dir=path.parent) as tmp:
                    staged = Path(tmp) / path.name
                    staged.write_bytes(content)
                    staged.replace(path)
            print(path)

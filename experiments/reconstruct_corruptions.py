"""Rebuild the BED-TQA evaluation suites and verify every changed cell offline."""

from __future__ import annotations

import argparse
import copy
import csv
import gzip
import hashlib
import io
import json
import subprocess
import tempfile
from contextlib import ExitStack
from http.client import HTTPException
from pathlib import Path
from zipfile import BadZipFile, ZipFile

from tqa_experiments.entries import table_index
from tqa_experiments.execution import QueryExecutionError, execute_reference
from tqa_experiments.frozen_replay import case_id, replay, suites
from tqa_experiments.policy_evaluation import answer_scores
from tqa_experiments.reconstruction import digest

if __package__:
    from . import reconstruct_bird, reconstruct_mmqa
    from .reconstruction import wiki
else:
    import reconstruct_bird
    import reconstruct_mmqa
    from reconstruction import wiki

CONFIG = Path(__file__).resolve().parent / "config"
DATASETS = ("BIRD", "MMQA", "SQuALL", "WikiSQL")
PINS = {
    "corruptions.json.gz": "b5fe4632260342ffed29e177d8c0cb1ba3a58b593c57c47364589018b83d10af",
    "semantic_rules.json": "4a1d1edbbdf1a4b5419eda99c88235811bc91aeb7d3753743b6bc6ad24c8c3d7",
}


def load_plan(config=CONFIG):
    for name, expected in PINS.items():
        if hashlib.sha256((config / name).read_bytes()).hexdigest() != expected:
            raise ValueError(f"Checksum mismatch in {name}. Restore the original file.")
    with gzip.open(config / "corruptions.json.gz", "rt", encoding="utf-8") as f:
        plan = json.load(f)
    if plan["version"] != 1 or set(plan["datasets"]) != set(DATASETS):
        raise ValueError("Unsupported corruption manifest")
    return plan["datasets"], json.loads((config / "semantic_rules.json").read_bytes())


def read_clean(path, dataset):
    entries = {}
    with path.open(encoding="utf-8") as stream:
        for line in stream:
            row = json.loads(line)
            key = row["entry_id"]
            if row["dataset"] == dataset:
                if key in entries or key != row["entry"]["id_"]:
                    raise ValueError(f"Duplicate or mismatched {dataset} entry {key}")
                entries[key] = row["entry"]
    return entries


def inputs(root, dataset, plan, download):
    """Reuse existing clean data. Only --download may contact upstream hosts."""
    path = root / "benchmarks" / dataset.lower() / "clean_entries.jsonl"
    if dataset in ("BIRD", "MMQA"):
        if not path.is_file():
            builder = reconstruct_bird if dataset == "BIRD" else reconstruct_mmqa
            builder.run(root, download=download)
        return read_clean(path, dataset)
    specs = json.loads((CONFIG / "datasets.json").read_bytes())["included_datasets"]
    spec = next(x for x in specs if x["name"] == dataset)
    return wiki.rebuild(root, spec, set(plan), download)


def verified_entry(dataset, identifier, entry, spec, verify_only):
    """Bind coordinates to the entire local input before applying any operation."""
    if not entry or entry["id_"] != identifier:
        raise ValueError(f"Missing {dataset} entry {identifier}")
    if dataset == "MMQA":
        entry = dict(entry)
        saved = entry.pop("used_keys", None)
    if digest(entry) != spec["clean_sha256"]:
        raise ValueError(f"Clean input mismatch for {dataset} {identifier}")
    if dataset == "MMQA":
        tables = entry["tables"]
        used = {
            tables["table_names"][i]: [tables["tables"][i]["table_columns"][j] for j in cols]
            for i, cols in spec["keys"]
        }
        if verify_only and saved != used:
            raise ValueError(f"MMQA key mismatch for {identifier}")
        entry["used_keys"] = used
    return entry


def publish(stage, dest, verify_only):
    """Reject mismatches before adding missing files. Never overwrite local work."""
    pending = []
    for path in sorted(stage.iterdir()):
        target = dest / path.name
        if target.exists():
            with path.open("rb") as a, target.open("rb") as b:
                if (
                    hashlib.file_digest(a, "sha256").digest()
                    != hashlib.file_digest(b, "sha256").digest()
                ):
                    raise ValueError(
                        f"{target} differs from the reconstruction. Use a fresh --root."
                    )
        elif verify_only:
            raise FileNotFoundError(f"Missing {target}")
        else:
            pending.append((path, target))
    if pending:
        dest.mkdir(parents=True, exist_ok=True)
        for path, target in pending:
            path.rename(target)


def recorded_scores(datasets):
    """Read independent no-repair measurements for the requested datasets."""
    scores = {}
    with ZipFile(CONFIG.parent / "measurements.zip") as archive:
        for name in ("fixed", "single_error"):
            with archive.open(f"records/{name}.csv") as stream:
                for row in csv.DictReader(io.TextIOWrapper(stream, encoding="utf-8")):
                    if row["dataset"] not in datasets:
                        continue
                    if name == "fixed":
                        scores[row["case"]] = (int(row["unrepaired"]), None)
                    elif row["policy"] == "No repair":
                        scores[row["case"]] = (int(row["accuracy"]), float(row["answer_F1"]))
    return scores


def check_scores(entry, records, scores):
    """Re-execute verified inputs. Unchanged single-error controls have no recorded score."""
    truth = execute_reference(entry)
    if digest(truth) != digest(entry["answer"]):
        raise ValueError(f"Reference answer mismatch for {entry['id_']}")
    for name, manifest, rows in records:
        if name == "single_error" and not rows:
            continue
        key = case_id(manifest["suite_id"])
        expected = scores.pop(key, None)
        if expected is None:
            raise ValueError(f"Missing recorded result for {key}")
        dirty = copy.deepcopy(entry)
        tables = table_index(dirty)
        for row in rows:
            table, columns = tables[row["table"]]
            table["table_content"][row["row"]][columns[row["column"]]] = row["corrupted_value"]
        exact, f1 = answer_scores(execute_reference(dirty), truth)
        if exact != expected[0] or (expected[1] is not None and abs(f1 - expected[1]) > 1e-8):
            raise ValueError(f"No-repair score mismatch for {key}")


def build(stage, dest, root, selection, rules, download, verify_only):
    scores = recorded_scores(selection) if verify_only else None
    filenames = (
        "clean_entries",
        "clean_master_manifest",
        "mixed_suite_manifest",
        "single_error_suite_manifest",
        "mixed_change_log",
        "single_error_change_log",
    )
    with ExitStack() as stack:

        def output(name):
            return stack.enter_context((stage / name).open("w", encoding="utf-8", newline=""))

        files = {key: output(key + ".jsonl") for key in filenames}

        def write(key, row):
            files[key].write(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n")

        index = csv.writer(output("cases.csv"), lineterminator="\n")
        index.writerow(["case", "suite_id", "dataset", "seed", "type", "changed_cells"])
        for dataset, plan in selection.items():
            if verify_only:
                clean = read_clean(dest / "clean_entries.jsonl", dataset)
            else:
                clean = inputs(root, dataset, plan, download)
            mixed = singles = dirty = cells = 0
            for key, spec in plan.items():
                entry = verified_entry(dataset, key, clean.get(key), spec, verify_only)
                write(
                    "clean_entries",
                    {"schema_version": 2, "dataset": dataset, "entry_id": key, "entry": entry},
                )
                for case in spec["cases"]:
                    changes = replay(dataset, entry, case, rules)
                    master, records = suites(dataset, entry, spec["scale"], case, changes)
                    if scores is not None:
                        check_scores(entry, records, scores)
                    write("clean_master_manifest", master)
                    mixed += 1
                    cells += len(changes)
                    for name, manifest, rows in records:
                        write(name + "_suite_manifest", manifest)
                        for row in rows:
                            write(name + "_change_log", row)
                        sid = manifest["suite_id"]
                        index.writerow(
                            [
                                case_id(sid),
                                sid,
                                dataset,
                                case["seed"],
                                manifest.get("error_type", "mixed"),
                                len(rows),
                            ]
                        )
                        if name == "single_error":
                            singles += 1
                            dirty += bool(rows)
            print(
                f"{dataset}: {mixed:,} mixed, {singles:,} single-error ({dirty:,} corrupted), {cells:,} changed cells."
            )

    if scores:
        raise ValueError(f"{len(scores)} recorded cases were not reconstructed")


def run(root, dataset=None, *, download=False, verify_only=False):
    plans, rules = load_plan()
    if download and verify_only:
        raise ValueError("Verification is offline")
    selection = {dataset: plans[dataset]} if dataset else plans
    dest = root / "benchmarks" / ("evaluation-" + dataset.lower() if dataset else "evaluation")
    if not verify_only and "SQuALL" in selection:
        wiki.require_node()
    if not verify_only:
        dest.parent.mkdir(parents=True, exist_ok=True)
    # Verification uses system scratch space, so the supplied root can be read-only.
    with tempfile.TemporaryDirectory(dir=None if verify_only else dest.parent) as folder:
        stage = Path(folder)
        build(stage, dest, root, selection, rules, download, verify_only)
        publish(stage, dest, verify_only)
    if verify_only:
        print("All recorded no-repair scores match.")
    print(f"Verified {dest}")
    return dest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--root", type=Path, default=Path("data"), help="Local data root (default: data)"
    )
    parser.add_argument("--dataset", choices=DATASETS, help="Build a separate single-dataset suite")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--download", action="store_true", help="Download missing upstream inputs")
    mode.add_argument(
        "--verify-only",
        action="store_true",
        help="Check saved suites and no-repair scores offline",
    )
    try:
        run(**vars(parser.parse_args()))
    except (
        OSError,
        ValueError,
        HTTPException,
        RuntimeError,
        BadZipFile,
        subprocess.SubprocessError,
        QueryExecutionError,
    ) as e:
        parser.error(str(e))


if __name__ == "__main__":
    main()

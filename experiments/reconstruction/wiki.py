"""Read the pinned WikiSQL and SQuALL archives without publishing their contents."""

from __future__ import annotations

import json
import shutil
import subprocess
import tarfile
import tempfile
from pathlib import Path
from urllib.request import urlopen
from zipfile import ZipFile

from tqa_experiments.reconstruction import source_file
from tqa_experiments.source_adapters import squall_entry, squall_token_sql, wikisql_entry


def wikisql(archive, ids):
    """Only the train split is used. Read the two JSONL members, never extract the tar."""
    wanted = {int(key.split(":")[2]) for key in ids}
    examples, tables = {}, {}
    with tarfile.open(archive, mode="r|bz2") as tar:
        for member in tar:
            if member.name not in {"data/train.jsonl", "data/train.tables.jsonl"}:
                continue
            if not member.isfile():
                raise ValueError("Expected a regular WikiSQL file")
            with tar.extractfile(member) as stream:
                if member.name == "data/train.jsonl":
                    examples = {i: json.loads(line) for i, line in enumerate(stream) if i in wanted}
                else:
                    needed = {key.split(":")[3] for key in ids}
                    tables = {t["id"]: t for t in map(json.loads, stream) if t["id"] in needed}
            if tables and examples:
                break
    if set(examples) != wanted:
        raise ValueError("Missing WikiSQL training questions")
    for i, q in sorted(examples.items()):
        yield wikisql_entry(q, tables[q["table_id"]], split="train", index=i)


def require_node():
    node = shutil.which("node")
    if node is None:
        raise RuntimeError("Install Node.js for SQuALL SQL completion or select another dataset.")
    return node


def squall(archive, ids, commit):
    """Run the official SQL completion routine on selected questions only."""
    node = require_node()
    prefix = f"squall-{commit}/"
    with tempfile.TemporaryDirectory() as folder, ZipFile(archive) as z:
        base = Path(folder)
        examples = [
            q for q in json.loads(z.read(prefix + "data/squall.json")) if f"squall:{q['nt']}" in ids
        ]
        required = {f"tables/{part}/{q['tbl']}.{part}" for part in ("db", "json") for q in examples}
        # The archive digest is checked before the upstream evaluator is used.
        for name in z.namelist():
            relative = name.removeprefix(prefix)
            if name.endswith("/") or not (relative.startswith("eval/") or relative in required):
                continue
            target = base / relative
            if not target.resolve().is_relative_to(base.resolve()):
                raise ValueError("Unexpected SQuALL archive path")
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(z.read(name))
        jobs = []
        for q in examples:
            meta = json.loads((base / "tables/json" / f"{q['tbl']}.json").read_bytes())
            jobs.append(
                json.dumps({"id": q["nt"], "sql": squall_token_sql(q), "is_list": meta["is_list"]})
            )
        script = Path(__file__).with_name("complete_squall_sql.cjs")
        result = subprocess.run(
            [node, str(script), str(base)],
            input="\n".join(jobs),
            encoding="utf-8",
            stdout=subprocess.PIPE,
            check=True,
            timeout=120,
        )
        for q, line in zip(examples, result.stdout.splitlines(), strict=True):
            record = json.loads(line)
            if record["id"] != q["nt"]:
                raise ValueError("Unexpected question order from SQuALL evaluator")
            yield squall_entry(base, q, completed_sql=record["sql"])


def rebuild(root, spec, ids, download):
    name = spec["name"]
    archive = source_file(
        root / "sources/upstream" / name.lower(), spec["archive"], download, opener=urlopen
    )
    entries = wikisql(archive, ids) if name == "WikiSQL" else squall(archive, ids, spec["commit"])
    return {entry["id_"]: entry for entry in entries}

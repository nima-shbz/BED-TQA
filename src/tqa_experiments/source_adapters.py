"""Read-only adapters from official TQA releases to the common entry format."""

from __future__ import annotations

import json
import re
import sqlite3
from collections.abc import Iterator, Mapping, Sequence
from contextlib import closing
from pathlib import Path
from typing import Any

import sqlglot
from sqlglot import expressions as exp

from .execution import execute_reference


class SourceCompatibilityError(RuntimeError):
    """Raised when an upstream source cannot be represented without changing it."""


class SourceTooLargeError(SourceCompatibilityError):
    """Raised before materialization when an entry exceeds an explicit row guard."""


def mmqa_input(record: Mapping[str, Any]) -> dict[str, Any]:
    """Normalize MMQA short-table inputs before verifying and executing their SQL."""

    names = record["table_names"]
    prefix = {2: "two", 3: "three"}.get(len(names), str(len(names)))
    identifier = f"{prefix}_table_{record['id_']}"
    tables = []
    for name, table in zip(names, record["tables"], strict=True):
        rows = table["table_content"]
        if len(rows) >= 100:
            raise SourceTooLargeError(f"{identifier}: {name} has {len(rows)} rows")
        # The study's numeric-only tables use a common numeric type across columns.
        if {type(v) for row in rows for v in row} == {int, float}:
            rows = [[float(v) for v in row] for row in rows]
        tables.append({**table, "table_content": rows})
    return {
        "id_": identifier,
        "Question": record["Question"],
        "SQL": record["SQL"],
        "table_names": names,
        "primary_keys": record["primary_keys"],
        "foreign_keys": record["foreign_keys"],
        "_row_count": max(len(t["table_content"]) for t in tables),
        "tables": {"table_names": names, "tables": tables},
    }


def _quote_identifier(identifier: str) -> str:
    return '"' + identifier.replace('"', '""') + '"'


def bird_tables(database: Path, indices: set[int]) -> dict[int, tuple[str, dict[str, Any]]]:
    """Read each requested BIRD table once using the study's SQLite scan order."""
    uri = database.resolve().as_uri() + "?mode=ro&immutable=1"
    tables = {}
    with closing(sqlite3.connect(uri, uri=True)) as connection:
        connection.text_factory = lambda b: b.decode("utf-8", "replace")
        # Indices refer to the original schema order, not alphabetical or SQL join order.
        names = [
            r[0]
            for r in connection.execute(
                "SELECT name FROM sqlite_master WHERE type='table' AND name NOT LIKE 'sqlite_%'"
            )
        ]
        for index in sorted(indices):
            if not 0 <= index < len(names):
                raise SourceCompatibilityError(f"Unknown BIRD table index {index}")
            name = names[index]
            cursor = connection.execute(f"SELECT * FROM {_quote_identifier(name)} LIMIT 100")
            tables[index] = (
                name,
                {
                    "table_columns": [col[0] for col in cursor.description],
                    "table_content": [list(row) for row in cursor],
                },
            )
    return tables


def bird_input(
    record: Mapping[str, Any], selected: Sequence[tuple[str, dict[str, Any]]]
) -> dict[str, Any]:
    """Recreate the ordered fields of the study's clean BIRD input."""
    names = [name for name, _ in selected]
    tables = [table for _, table in selected]
    cells = sum(len(t["table_columns"]) * len(t["table_content"]) for t in tables)
    if not cells or len(set(names)) != len(names):
        raise SourceCompatibilityError("Empty or duplicate BIRD table selection")
    if cells > 4000:
        raise SourceTooLargeError(f"BIRD question {record['question_id']} exceeds 4,000 cells")
    return {
        "id_": f"bird_{record['question_id']}_{record['db_id']}",
        "Question": record["question"],
        "SQL": record["SQL"],
        "table_names": names,
        "foreign_keys": [],
        "primary_keys": [],
        "used_keys": [],
        "tables": {"table_names": names, "tables": tables},
    }


def _sql_literal(value: Any) -> str:
    if value is None:
        return "NULL"
    if isinstance(value, bool):
        return "1" if value else "0"
    if isinstance(value, int | float):
        return repr(value)
    return "'" + str(value).replace("'", "''") + "'"


def _case_insensitive_unique(values: Sequence[Any]) -> list[str]:
    """Make identifiers SQLite-unique while retaining the released label."""

    result: list[str] = []
    seen: set[str] = set()
    for value in values:
        base = str(value) or "column"
        candidate = base
        suffix = 2
        while candidate.casefold() in seen:
            candidate = f"{base}__{suffix}"
            suffix += 1
        result.append(candidate)
        seen.add(candidate.casefold())
    return result


def wikisql_sql(
    logical_form: Mapping[str, Any],
    columns: Sequence[str],
    *,
    table_name: str = "table",
) -> str:
    aggregate_ops = ("", "MAX", "MIN", "COUNT", "SUM", "AVG")
    condition_ops = ("=", ">", "<")
    selected = _quote_identifier(columns[int(logical_form["sel"])])
    aggregate = aggregate_ops[int(logical_form["agg"])]
    projection = f"{aggregate}({selected})" if aggregate else selected
    query = f"SELECT {projection} FROM {_quote_identifier(table_name)}"
    conditions = []
    for column_index, operator_index, value in logical_form.get("conds", []):
        try:
            operator = condition_ops[int(operator_index)]
        except IndexError as error:
            raise SourceCompatibilityError(
                f"unsupported WikiSQL condition operator {operator_index}"
            ) from error
        normalized_value = value.lower() if isinstance(value, str) else value
        conditions.append(
            f"{_quote_identifier(columns[int(column_index)])} "
            f"{operator} {_sql_literal(normalized_value)}"
        )
    if conditions:
        query += " WHERE " + " AND ".join(conditions)
    return query


def wikisql_entry(
    example: Mapping[str, Any],
    table: Mapping[str, Any],
    *,
    split: str,
    index: int,
    expected_answer: list[list[Any]] | None = None,
) -> dict[str, Any]:
    columns = _case_insensitive_unique(table["header"])
    rows = [
        [value.lower() if isinstance(value, str) else value for value in row]
        for row in table["rows"]
    ]
    entry: dict[str, Any] = {
        "id_": f"wikisql:{split}:{index}:{example['table_id']}",
        "Question": str(example["question"]),
        "SQL": wikisql_sql(example["sql"], columns),
        "table_names": ["table"],
        "foreign_keys": [],
        "primary_keys": [],
        "used_keys": [],
        "tables": {
            "table_names": ["table"],
            "tables": [{"table_columns": columns, "table_content": rows}],
        },
        "_row_count": len(rows),
        "_column_affinities": {
            "table": {
                column: ("REAL" if str(kind).casefold() == "real" else "TEXT")
                for column, kind in zip(columns, table["types"], strict=True)
            }
        },
        "_source": {
            "dataset": "WikiSQL",
            "split": split,
            "table_id": str(example["table_id"]),
            "logical_form": example["sql"],
        },
    }
    entry["answer"] = execute_reference(entry)
    if expected_answer is not None and entry["answer"] != expected_answer:
        raise SourceCompatibilityError(
            f"WikiSQL adaptation changes source denotation for {entry['id_']}"
        )
    return entry


def iter_wikisql_entries(
    checkout: Path,
    *,
    splits: Sequence[str] = ("train", "dev", "test"),
) -> Iterator[dict[str, Any]]:
    data_root = checkout / "data"
    for split in splits:
        tables = {
            record["id"]: record
            for record in _jsonl(data_root / f"{split}.tables.jsonl")
        }
        database = sqlite3.connect(
            f"file:{data_root / f'{split}.db'}?mode=ro", uri=True
        )
        try:
            for index, example in enumerate(_jsonl(data_root / f"{split}.jsonl")):
                table = tables[example["table_id"]]
                canonical_columns = [f"col{i}" for i in range(len(table["header"]))]
                official_table = "table_" + str(example["table_id"]).replace("-", "_")
                official_sql = wikisql_sql(
                    example["sql"], canonical_columns, table_name=official_table
                )
                expected = [list(row) for row in database.execute(official_sql).fetchall()]
                yield wikisql_entry(
                    example,
                    table,
                    split=split,
                    index=index,
                    expected_answer=expected,
                )
        finally:
            database.close()


def _jsonl(path: Path) -> Iterator[dict[str, Any]]:
    with path.open() as stream:
        for line in stream:
            yield json.loads(line)


def sqlite_table_names(database: Path) -> list[str]:
    connection = sqlite3.connect(f"file:{database}?mode=ro", uri=True)
    try:
        return [
            row[0]
            for row in connection.execute(
                "SELECT name FROM sqlite_master "
                "WHERE type = 'table' AND name NOT LIKE 'sqlite_%' ORDER BY name"
            )
        ]
    finally:
        connection.close()


def referenced_tables(sql: str, available: Sequence[str]) -> list[str]:
    tree = sqlglot.parse_one(sql, dialect="sqlite")
    by_folded = {name.casefold(): name for name in available}
    result: list[str] = []
    for table in tree.find_all(exp.Table):
        name = table.name
        resolved = by_folded.get(name.casefold())
        if resolved is None:
            raise SourceCompatibilityError(f"query references unknown table {name!r}")
        if resolved not in result:
            result.append(resolved)
    if not result:
        raise SourceCompatibilityError("query contains no base-table reference")
    return result


def read_sqlite_tables(
    database: Path,
    table_names: Sequence[str],
    *,
    max_total_rows: int | None = None,
) -> tuple[list[dict[str, Any]], int, dict[str, dict[str, str]]]:
    connection = sqlite3.connect(f"file:{database}?mode=ro", uri=True)
    try:
        row_counts = {
            name: int(
                connection.execute(
                    f"SELECT COUNT(*) FROM {_quote_identifier(name)}"
                ).fetchone()[0]
            )
            for name in table_names
        }
        total_rows = sum(row_counts.values())
        if max_total_rows is not None and total_rows > max_total_rows:
            raise SourceTooLargeError(
                f"{database.stem} requires {total_rows:,} rows; guard is {max_total_rows:,}"
            )
        tables = []
        affinities: dict[str, dict[str, str]] = {}
        for name in table_names:
            cursor = connection.execute(f"SELECT * FROM {_quote_identifier(name)}")
            columns = [description[0] for description in cursor.description]
            rows = [list(row) for row in cursor.fetchall()]
            tables.append({"table_columns": columns, "table_content": rows})
            declarations = {
                str(row[1]): str(row[2])
                for row in connection.execute(
                    f"PRAGMA table_info({_quote_identifier(name)})"
                ).fetchall()
            }
            affinities[name] = {
                column: _sqlite_affinity(declarations.get(column, "")) for column in columns
            }
        return tables, total_rows, affinities
    finally:
        connection.close()


def _sqlite_affinity(declaration: str) -> str:
    declared = declaration.upper()
    if "INT" in declared:
        return "INTEGER"
    if any(marker in declared for marker in ("CHAR", "CLOB", "TEXT")):
        return "TEXT"
    if "BLOB" in declared or not declared:
        return "BLOB"
    if any(marker in declared for marker in ("REAL", "FLOA", "DOUB")):
        return "REAL"
    return "NUMERIC"


def execute_sqlite_readonly(database: Path, sql: str) -> list[list[Any]]:
    connection = sqlite3.connect(f"file:{database}?mode=ro", uri=True)
    try:
        return [list(row) for row in connection.execute(sql).fetchall()]
    finally:
        connection.close()


def sqlite_entry(
    *,
    identifier: str,
    question: str,
    sql: str,
    database: Path,
    dataset: str,
    table_names: Sequence[str] | None = None,
    max_total_rows: int | None = None,
    source_answer: Any | None = None,
    source_metadata: Mapping[str, Any] | None = None,
    column_labels: Mapping[str, Mapping[str, str]] | None = None,
) -> dict[str, Any]:
    available = sqlite_table_names(database)
    selected = list(table_names) if table_names is not None else referenced_tables(sql, available)
    tables, total_rows, affinities = read_sqlite_tables(
        database, selected, max_total_rows=max_total_rows
    )
    entry: dict[str, Any] = {
        "id_": identifier,
        "Question": question,
        "SQL": sql,
        "table_names": selected,
        "foreign_keys": [],
        "primary_keys": [],
        "used_keys": [],
        "tables": {"table_names": selected, "tables": tables},
        "_row_count": total_rows,
        "_column_affinities": affinities,
        "_source": {"dataset": dataset, **dict(source_metadata or {})},
    }
    if column_labels:
        entry["_column_labels"] = {
            table: dict(labels) for table, labels in column_labels.items()
        }
    if source_answer is not None:
        entry["source_answer"] = source_answer
    entry["answer"] = execute_reference(entry)
    source_result = execute_sqlite_readonly(database, sql)
    if entry["answer"] != source_result:
        raise SourceCompatibilityError(
            f"common materialization changes the source denotation for {identifier}"
        )
    return entry


def iter_kaggledbqa_examples(
    checkout: Path,
    *,
    partition: str = "test",
) -> Iterator[tuple[str, int, dict[str, Any]]]:
    if partition not in {"all", "fewshot", "test"}:
        raise ValueError("partition must be one of: all, fewshot, test")
    suffix = "" if partition == "all" else f"_{partition}"
    for path in sorted((checkout / "examples").glob(f"*{suffix}.json")):
        if partition == "all" and path.stem.endswith(("_fewshot", "_test")):
            continue
        for index, example in enumerate(json.loads(path.read_text())):
            yield path.stem, index, example


def kaggledbqa_entry(
    checkout: Path,
    example: Mapping[str, Any],
    *,
    partition: str,
    index: int,
    max_total_rows: int | None = None,
) -> dict[str, Any]:
    db_id = str(example["db_id"])
    database = checkout / "databases" / db_id / f"{db_id}.sqlite"
    return sqlite_entry(
        identifier=f"kaggledbqa:{partition}:{db_id}:{index}",
        question=str(example["question"]),
        sql=str(example["query"]),
        database=database,
        dataset="KaggleDBQA",
        max_total_rows=max_total_rows,
        source_metadata={"partition": partition, "db_id": db_id},
    )


def squall_token_sql(example: Mapping[str, Any]) -> str:
    sql = " ".join(str(token[1]) for token in example["sql"])
    return re.sub(r"\bpresent_ref\b", "2014", sql, flags=re.IGNORECASE)


def squall_column_labels(table_json: Mapping[str, Any]) -> dict[str, dict[str, str]]:
    labels: dict[str, str] = {}
    for header, variants in zip(
        table_json["headers"], table_json["contents"], strict=True
    ):
        for variant in variants:
            canonical = str(variant["col"])
            match = re.match(r"c\d+(.*)$", canonical)
            suffix = match.group(1) if match else ""
            labels[canonical] = f"{header}{suffix.replace('_', ' ')}".strip()
    return {"w": labels}


def squall_entry(
    checkout: Path,
    example: Mapping[str, Any],
    *,
    completed_sql: str,
    max_total_rows: int | None = None,
) -> dict[str, Any]:
    table_id = str(example["tbl"])
    table_json = json.loads((checkout / "tables" / "json" / f"{table_id}.json").read_text())
    database = checkout / "tables" / "db" / f"{table_id}.db"
    return sqlite_entry(
        identifier=f"squall:{example['nt']}",
        question=" ".join(str(token) for token in example["nl"]),
        sql=completed_sql,
        database=database,
        dataset="SQuALL",
        table_names=sqlite_table_names(database),
        max_total_rows=max_total_rows,
        source_answer=example.get("tgt"),
        source_metadata={"question_id": str(example["nt"]), "table_id": table_id},
        column_labels=squall_column_labels(table_json),
    )


def load_squall_completion_ledger(path: Path) -> dict[str, str]:
    payload = json.loads(path.read_text())
    if payload.get("dataset") != "SQuALL":
        raise SourceCompatibilityError("completion ledger is not for SQuALL")
    return {
        str(question_id): str(sql)
        for question_id, sql in payload["sql_by_question_id"].items()
    }


def squall_completion_failures(path: Path) -> dict[str, str]:
    payload = json.loads(path.read_text())
    return {
        str(record["id"]): str(record["error"])
        for record in payload.get("execution_failures", [])
    }


def iter_squall_entries(
    checkout: Path,
    completion_ledger: Path,
    *,
    max_total_rows: int | None = None,
) -> Iterator[dict[str, Any]]:
    completed = load_squall_completion_ledger(completion_ledger)
    failed = squall_completion_failures(completion_ledger)
    examples = json.loads((checkout / "data" / "squall.json").read_text())
    for example in examples:
        question_id = str(example["nt"])
        if question_id in failed:
            continue
        if question_id not in completed:
            raise SourceCompatibilityError(
                f"completion ledger is missing SQuALL question {question_id}"
            )
        yield squall_entry(
            checkout,
            example,
            completed_sql=completed[question_id],
            max_total_rows=max_total_rows,
        )

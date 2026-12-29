"""Deterministic SQLite materialization and clean-answer execution."""

from __future__ import annotations

import sqlite3
from collections.abc import Iterable
from typing import Any

from .entries import iter_tables


class QueryExecutionError(RuntimeError):
    """Raised when a reference query cannot execute on an experimental entry."""


def _quote(identifier: str) -> str:
    return '"' + identifier.replace('"', '""') + '"'


def _value_affinity(value: Any) -> str:
    if value is None:
        return "NULL"
    if isinstance(value, bool | int):
        return "INTEGER"
    if isinstance(value, float):
        return "REAL"
    if isinstance(value, str):
        try:
            int(value)
            return "INTEGER"
        except (TypeError, ValueError):
            try:
                float(value)
                return "REAL"
            except (TypeError, ValueError):
                return "TEXT"
    return "TEXT"


def _column_affinity(values: Iterable[Any]) -> str:
    affinities = {_value_affinity(value) for value in values if value is not None}
    if not affinities:
        return "TEXT"
    if "TEXT" in affinities:
        return "TEXT"
    if "REAL" in affinities:
        return "REAL"
    return "INTEGER"


def materialize_sqlite(entry: dict[str, Any]) -> sqlite3.Connection:
    connection = sqlite3.connect(":memory:")
    # Compatibility functions required by retained reference SQL. Each function is
    # deterministic and must remain listed in the environment manifest.
    connection.create_function(
        "RIGHT",
        2,
        lambda value, width: None if value is None else str(value)[-int(width) :],
        deterministic=True,
    )
    try:
        declared_affinities = entry.get("_column_affinities", {})
        for table_name, table in iter_tables(entry):
            columns = [str(column) for column in table["table_columns"]]
            rows = table["table_content"]
            table_affinities = declared_affinities.get(table_name, {})
            affinities = []
            for index, column in enumerate(columns):
                affinity = table_affinities.get(column)
                if affinity is None:
                    affinity = _column_affinity(row[index] for row in rows)
                affinity = str(affinity).upper()
                if affinity not in {"BLOB", "INTEGER", "NUMERIC", "REAL", "TEXT"}:
                    raise ValueError(
                        f"unsupported SQLite affinity {affinity!r} for {table_name}.{column}"
                    )
                affinities.append(affinity)
            definitions = ", ".join(
                f"{_quote(column)} {affinity}"
                for column, affinity in zip(columns, affinities, strict=True)
            )
            connection.execute(f"CREATE TABLE {_quote(table_name)} ({definitions})")
            if rows:
                placeholders = ", ".join("?" for _ in columns)
                connection.executemany(
                    f"INSERT INTO {_quote(table_name)} VALUES ({placeholders})", rows
                )
        connection.commit()
        return connection
    except Exception:
        connection.close()
        raise


def execute_reference(entry: dict[str, Any], sql: str | None = None) -> list[list[Any]]:
    query = sql if sql is not None else entry.get("SQL")
    if not isinstance(query, str) or not query.strip():
        raise QueryExecutionError("entry has no executable reference SQL")
    connection = materialize_sqlite(entry)
    try:
        return [list(row) for row in connection.execute(query).fetchall()]
    except sqlite3.Error as error:
        raise QueryExecutionError(str(error)) from error
    finally:
        connection.close()


def freeze_clean_answer(entry: dict[str, Any]) -> dict[str, Any]:
    """Return a shallow copy with source answer preserved and Y*=q(D*) frozen."""

    frozen = dict(entry)
    if "answer" in entry:
        frozen["source_answer"] = entry["answer"]
    frozen["answer"] = execute_reference(entry)
    return frozen

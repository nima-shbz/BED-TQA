"""Validation and indexing helpers for the common relational entry format."""

from __future__ import annotations

from typing import Any, Iterator

from .cells import CellRef


class EntryFormatError(ValueError):
    """Raised when an entry cannot be addressed safely."""


def entry_id(entry: dict[str, Any]) -> str:
    value = entry.get("id_")
    if not isinstance(value, str) or not value:
        raise EntryFormatError("entry requires a non-empty string id_")
    return value


def iter_tables(entry: dict[str, Any]) -> Iterator[tuple[str, dict[str, Any]]]:
    container = entry.get("tables")
    if not isinstance(container, dict):
        raise EntryFormatError("entry.tables must be a mapping")
    names = container.get("table_names")
    tables = container.get("tables")
    if not isinstance(names, list) or not isinstance(tables, list) or len(names) != len(tables):
        raise EntryFormatError("entry.tables names and tables must be equal-length lists")
    if len(names) != len(set(names)):
        raise EntryFormatError("table names must be unique within an entry")
    for name, table in zip(names, tables, strict=True):
        if not isinstance(name, str) or not name:
            raise EntryFormatError("table names must be non-empty strings")
        if not isinstance(table, dict):
            raise EntryFormatError(f"table {name!r} must be a mapping")
        columns = table.get("table_columns")
        rows = table.get("table_content")
        if not isinstance(columns, list) or not isinstance(rows, list):
            raise EntryFormatError(f"table {name!r} requires column and row lists")
        if len(columns) != len(set(columns)):
            raise EntryFormatError(f"table {name!r} contains duplicate columns")
        width = len(columns)
        if any(not isinstance(row, list) or len(row) != width for row in rows):
            raise EntryFormatError(f"table {name!r} has a ragged row")
        yield name, table


def table_index(entry: dict[str, Any]) -> dict[str, tuple[dict[str, Any], dict[str, int]]]:
    return {
        name: (table, {str(column): index for index, column in enumerate(table["table_columns"])})
        for name, table in iter_tables(entry)
    }


def cell_value(entry: dict[str, Any], cell: CellRef) -> Any:
    index = table_index(entry)
    if cell.table not in index:
        raise EntryFormatError(f"unknown table {cell.table!r}")
    table, columns = index[cell.table]
    if cell.column not in columns:
        raise EntryFormatError(f"unknown column {cell.table}.{cell.column}")
    rows = table["table_content"]
    if cell.row >= len(rows):
        raise EntryFormatError(f"row {cell.row} outside {cell.table} with {len(rows)} rows")
    return rows[cell.row][columns[cell.column]]


def set_cell_value(entry: dict[str, Any], cell: CellRef, value: Any) -> None:
    index = table_index(entry)
    if cell.table not in index:
        raise EntryFormatError(f"unknown table {cell.table!r}")
    table, columns = index[cell.table]
    if cell.column not in columns:
        raise EntryFormatError(f"unknown column {cell.table}.{cell.column}")
    rows = table["table_content"]
    if cell.row >= len(rows):
        raise EntryFormatError(f"row {cell.row} outside {cell.table} with {len(rows)} rows")
    rows[cell.row][columns[cell.column]] = value


def iter_cells(entry: dict[str, Any]) -> Iterator[tuple[CellRef, Any]]:
    for table_name, table in iter_tables(entry):
        for row_index, row in enumerate(table["table_content"]):
            for column_index, column in enumerate(table["table_columns"]):
                ref = CellRef(table=table_name, column=str(column), row=row_index)
                yield ref, row[column_index]

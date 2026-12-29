"""Strict cell coordinates and change-log records for benchmark artifacts."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping

from .taxonomy import ErrorType


@dataclass(frozen=True, order=True)
class CellRef:
    table: str
    column: str
    row: int

    def __post_init__(self) -> None:
        if not self.table:
            raise ValueError("cell table must be non-empty")
        if not self.column:
            raise ValueError("cell column must be non-empty")
        if self.row < 0:
            raise ValueError("cell row must be non-negative; corruptions must identify concrete cells")

    def as_tuple(self) -> tuple[str, str, int]:
        return self.table, self.column, self.row


@dataclass(frozen=True)
class ChangeRecord:
    entry_id: str
    cell: CellRef
    error_type: ErrorType
    clean_value: Any
    corrupted_value: Any
    scope: str | None = None
    dependency_role: str | None = None
    generator_id: str | None = None

    def __post_init__(self) -> None:
        if not self.entry_id:
            raise ValueError("change entry_id must be non-empty")
        if self.clean_value == self.corrupted_value:
            raise ValueError("a corruption must change the clean value")

    @classmethod
    def from_mapping(cls, row: Mapping[str, Any]) -> "ChangeRecord":
        return cls(
            entry_id=str(row["entry_id"]),
            cell=CellRef(
                table=str(row["table_name"]),
                column=str(row["column"]),
                row=int(row["row_idx"]),
            ),
            error_type=ErrorType(str(row["error_type"])),
            clean_value=row["clean_value"],
            corrupted_value=row["corrupted_value"],
            scope=row.get("scope"),
            dependency_role=row.get("dependency_role"),
            generator_id=row.get("generator_id"),
        )

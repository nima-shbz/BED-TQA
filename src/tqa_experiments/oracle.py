"""Cell-level oracle restoration and corruption-artifact validation."""

from __future__ import annotations

import copy
from collections.abc import Iterable
from typing import Any

from .cells import CellRef, ChangeRecord
from .entries import cell_value, entry_id, iter_cells, set_cell_value


class ArtifactValidationError(ValueError):
    """Raised when clean, corrupted, or change-log artifacts disagree."""


def validate_change_records(
    clean_entry: dict[str, Any],
    corrupted_entry: dict[str, Any],
    changes: Iterable[ChangeRecord],
) -> tuple[ChangeRecord, ...]:
    clean_id = entry_id(clean_entry)
    corrupt_id = entry_id(corrupted_entry)
    if clean_id != corrupt_id:
        raise ArtifactValidationError(f"entry mismatch: clean={clean_id!r}, corrupt={corrupt_id!r}")

    records = tuple(changes)
    seen: set[CellRef] = set()
    for change in records:
        if change.entry_id != clean_id:
            raise ArtifactValidationError(
                f"change entry {change.entry_id!r} does not match {clean_id!r}"
            )
        if change.cell in seen:
            raise ArtifactValidationError(f"multiple labels for corrupted cell {change.cell}")
        seen.add(change.cell)
        actual_clean = cell_value(clean_entry, change.cell)
        actual_corrupt = cell_value(corrupted_entry, change.cell)
        if actual_clean != change.clean_value:
            raise ArtifactValidationError(
                f"clean value mismatch at {change.cell}: {actual_clean!r} != {change.clean_value!r}"
            )
        if actual_corrupt != change.corrupted_value:
            raise ArtifactValidationError(
                f"corrupted value mismatch at {change.cell}: "
                f"{actual_corrupt!r} != {change.corrupted_value!r}"
            )
    return records


def restore_cells(
    corrupted_entry: dict[str, Any],
    clean_entry: dict[str, Any],
    flagged_cells: Iterable[CellRef],
) -> tuple[dict[str, Any], frozenset[CellRef]]:
    """Restore flagged coordinates by copying values directly from the clean entry."""

    if entry_id(corrupted_entry) != entry_id(clean_entry):
        raise ArtifactValidationError("clean and corrupted entries must have the same id")
    repaired = copy.deepcopy(corrupted_entry)
    changed: set[CellRef] = set()
    for cell in set(flagged_cells):
        clean = cell_value(clean_entry, cell)
        current = cell_value(repaired, cell)
        if current != clean:
            set_cell_value(repaired, cell, clean)
            changed.add(cell)
    return repaired, frozenset(changed)


def restore_ground_truth(
    corrupted_entry: dict[str, Any],
    clean_entry: dict[str, Any],
    changes: Iterable[ChangeRecord],
) -> tuple[dict[str, Any], frozenset[CellRef]]:
    records = validate_change_records(clean_entry, corrupted_entry, changes)
    return restore_cells(corrupted_entry, clean_entry, (record.cell for record in records))


def diff_cells(left: dict[str, Any], right: dict[str, Any]) -> dict[CellRef, tuple[Any, Any]]:
    if entry_id(left) != entry_id(right):
        raise ArtifactValidationError("entries must have the same id")
    left_cells = dict(iter_cells(left))
    right_cells = dict(iter_cells(right))
    if left_cells.keys() != right_cells.keys():
        missing_left = sorted(right_cells.keys() - left_cells.keys())
        missing_right = sorted(left_cells.keys() - right_cells.keys())
        raise ArtifactValidationError(
            f"entry shapes differ; missing_left={missing_left[:3]}, missing_right={missing_right[:3]}"
        )
    return {
        cell: (left_cells[cell], right_cells[cell])
        for cell in left_cells
        if left_cells[cell] != right_cells[cell]
    }

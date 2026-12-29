"""Materialize and validate replayable final-benchmark corruptions."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from .allocation import AllocationCandidate
from .cells import ChangeRecord
from .corruption_pilot import apply_pilot_candidate
from .execution import execute_reference
from .oracle import diff_cells, restore_ground_truth, validate_change_records


@dataclass(frozen=True)
class MaterializationOutcome:
    dirty_entry: dict[str, Any]
    changes: tuple[ChangeRecord, ...]
    clean_answer: Any
    dirty_answer: Any | None
    dirty_execution_error: str | None
    repaired_answer: Any


def materialize_and_validate(
    clean_entry: dict[str, Any],
    operations: Sequence[AllocationCandidate],
    *,
    seed: int,
    semantic_pairs: Mapping[str, Mapping[str, Any]],
    validated_clean_answer: Any | None = None,
) -> MaterializationOutcome:
    """Apply operations, validate their delta, and require exact oracle recovery."""

    dirty = clean_entry
    changes: list[ChangeRecord] = []
    for candidate in sorted(operations, key=lambda row: row.candidate_id):
        dirty, current = apply_pilot_candidate(
            dirty,
            candidate,
            seed=seed,
            semantic_pair=semantic_pairs.get(candidate.candidate_id),
            semantic_collision_reference_entry=clean_entry,
        )
        changes.extend(current)
    records = validate_change_records(clean_entry, dirty, changes)
    observed = diff_cells(clean_entry, dirty)
    if set(observed) != {record.cell for record in records}:
        raise ValueError("materialized cell diff differs from the change ledger")
    repaired, restored = restore_ground_truth(dirty, clean_entry, records)
    if len(restored) != len(records) or repaired != clean_entry:
        raise ValueError("oracle repair did not exactly restore the clean entry")
    clean_answer = (
        execute_reference(clean_entry) if validated_clean_answer is None else validated_clean_answer
    )
    repaired_answer = execute_reference(repaired)
    if repaired_answer != clean_answer:
        raise ValueError("oracle-repaired answer differs from the clean answer")
    try:
        dirty_answer = execute_reference(dirty)
        dirty_error = None
    except Exception as error:  # noqa: BLE001 - dirty failure is a benchmark outcome
        dirty_answer = None
        dirty_error = f"{type(error).__name__}: {error}"
    return MaterializationOutcome(
        dirty_entry=dirty,
        changes=tuple(records),
        clean_answer=clean_answer,
        dirty_answer=dirty_answer,
        dirty_execution_error=dirty_error,
        repaired_answer=repaired_answer,
    )

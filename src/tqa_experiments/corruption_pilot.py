"""Deterministic resolution and replay helpers for corruption candidates."""

from __future__ import annotations

import hashlib
import random
from collections import defaultdict
from collections.abc import Mapping, Sequence
from typing import Any

from .allocation import AllocationCandidate
from .cells import CellRef, ChangeRecord
from .corruptions import (
    SemanticVariant,
    apply_cell_corruption,
    apply_misfielded_swap,
)
from .entries import cell_value
from .taxonomy import ErrorType

SEMANTIC_LEDGER_TYPES = frozenset(
    {
        ErrorType.SYNONYMOUS_REPRESENTATION.value,
        ErrorType.ABBREVIATED_REPRESENTATION.value,
    }
)


def stable_priority(seed: int, label: str) -> int:
    return int.from_bytes(
        hashlib.sha256(f"{seed}:{label}".encode()).digest()[:8], "big"
    )


def resolved_candidate_rows(
    indexed_rows: Sequence[Mapping[str, Any]],
    materialized_semantic_rows: Sequence[Mapping[str, Any]],
    semantic_cell_rows: Sequence[Mapping[str, Any]],
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Replace provisional synonym/abbreviation opportunities with frozen cells."""

    materialized = {
        str(row["candidate_id"]): row for row in materialized_semantic_rows
    }
    if len(materialized) != len(materialized_semantic_rows):
        raise ValueError("materialized semantic candidate IDs must be unique")

    rows = [
        dict(row)
        for row in indexed_rows
        if str(row["error_type"]) not in SEMANTIC_LEDGER_TYPES
    ]
    semantic_rows: list[dict[str, Any]] = []
    for cell in semantic_cell_rows:
        if not bool(cell["semantic_covered"]):
            continue
        candidate_id = str(cell["candidate_id"])
        source = materialized.get(candidate_id)
        if source is None:
            raise ValueError(
                f"covered semantic cell is absent from materialized index: {candidate_id}"
            )
        for key in ("entry_id", "dataset", "scope", "error_type", "role"):
            if str(source[key]) != str(cell[key]):
                raise ValueError(f"semantic cell metadata mismatch for {candidate_id}: {key}")
        resolved = dict(source)
        resolved["candidate_status"] = "frozen_machine_validated_semantic_cell"
        resolved["accepted_candidate_ids"] = sorted(
            map(str, cell["accepted_candidate_ids"])
        )
        semantic_rows.append(resolved)

    rows.extend(semantic_rows)
    ids = [str(row["candidate_id"]) for row in rows]
    if len(ids) != len(set(ids)):
        raise ValueError("resolved allocation candidate IDs must be unique")
    return rows, {
        "indexed_operations_before_resolution": len(indexed_rows),
        "provisional_semantic_operations_removed": sum(
            str(row["error_type"]) in SEMANTIC_LEDGER_TYPES for row in indexed_rows
        ),
        "machine_validated_semantic_operations_added": len(semantic_rows),
        "resolved_candidate_operations": len(rows),
    }


def accepted_pairs_by_cell(
    accepted_pair_rows: Sequence[Mapping[str, Any]],
) -> dict[tuple[str, str], dict[str, Mapping[str, Any]]]:
    result: dict[tuple[str, str], dict[str, Mapping[str, Any]]] = defaultdict(dict)
    for row in accepted_pair_rows:
        if not bool(row["final_semantic_accepted"]):
            raise ValueError("final semantic pair ledger contains a non-accepted row")
        key = (str(row["entry_id"]), str(row["custom_id"]))
        candidate_id = str(row["candidate_id"])
        if candidate_id in result[key]:
            raise ValueError(f"duplicate accepted semantic candidate: {candidate_id}")
        result[key][candidate_id] = row
    return dict(result)


def choose_semantic_pair(
    candidate_row: Mapping[str, Any],
    pairs: Mapping[tuple[str, str], Mapping[str, Mapping[str, Any]]],
    *,
    seed: int,
) -> Mapping[str, Any]:
    custom_id = None
    available_ids = set(map(str, candidate_row["accepted_candidate_ids"]))
    entry = str(candidate_row["entry_id"])
    for (entry_id, candidate_custom_id), by_id in pairs.items():
        if entry_id == entry and available_ids <= set(by_id):
            custom_id = candidate_custom_id
            break
    if custom_id is None:
        raise ValueError(
            f"accepted semantic variants not found for {candidate_row['candidate_id']}"
        )
    by_id = pairs[(entry, custom_id)]
    selected_id = min(
        available_ids,
        key=lambda candidate_id: stable_priority(seed, candidate_id),
    )
    row = by_id[selected_id]
    if str(row["error_type"]) != str(candidate_row["error_type"]):
        raise ValueError("selected semantic pair type disagrees with allocation candidate")
    return row


def semantic_variant_from_pair(row: Mapping[str, Any], cell: CellRef) -> SemanticVariant:
    return SemanticVariant(
        entry_id=str(row["entry_id"]),
        cell=cell,
        error_type=ErrorType(str(row["error_type"])),
        clean_value=str(row["clean_value"]),
        candidate_value=str(row["candidate_value"]),
        generator_id=f"final_semantic_reserve_v1:{row['candidate_id']}",
        semantic_validated=True,
        validation_evidence=(
            f"{row['validator_model']}:{row['validator_response_id']}:"
            f"{row['final_semantic_rule']}"
        ),
    )


def embedded_value(clean: str, *, seed: int, candidate_id: str) -> str:
    """Choose a reproducible wrapper using the original candidate identifier."""
    templates = (
        "recorded value: {value}",
        "reported as {value}",
        "entry contains {value}",
        "value ({value})",
    )
    template = min(
        templates,
        key=lambda value: stable_priority(seed, f"{candidate_id}:{value}"),
    )
    return template.format(value=clean)


def deterministic_embedded_variant(
    entry: dict[str, Any], candidate: AllocationCandidate, *, seed: int
) -> SemanticVariant:
    """Create a reversible, no-model embedded-value transformation."""

    cell = candidate.cells[0]
    clean = str(cell_value(entry, cell))
    return SemanticVariant(
        entry_id=candidate.entry_id,
        cell=cell,
        error_type=ErrorType.EMBEDDED_VALUE,
        clean_value=clean,
        candidate_value=embedded_value(clean, seed=seed, candidate_id=candidate.candidate_id),
        generator_id="deterministic_embedded_wrapper_v1",
        semantic_validated=True,
        validation_evidence=(
            "mechanical containment contract: the unchanged atomic clean value is a "
            "literal substring wrapped by deterministic surrounding text"
        ),
    )


def apply_pilot_candidate(
    entry: dict[str, Any],
    candidate: AllocationCandidate,
    *,
    seed: int,
    semantic_pair: Mapping[str, Any] | None = None,
    semantic_collision_reference_entry: dict[str, Any] | None = None,
) -> tuple[dict[str, Any], tuple[ChangeRecord, ...]]:
    """Apply one allocated operation with deterministic per-candidate randomness."""

    error_type = candidate.key.error_type
    if error_type is ErrorType.MISFIELDED_VALUE:
        modified, changes = apply_misfielded_swap(
            entry,
            candidate.cells[0],
            candidate.cells[1],
            scope=candidate.key.scope.value,
            dependency_role=candidate.key.role,
        )
        return modified, tuple(changes)

    variant = None
    if error_type.value in SEMANTIC_LEDGER_TYPES:
        if semantic_pair is None:
            raise ValueError("synonym/abbreviation operation requires a frozen pair")
        variant = semantic_variant_from_pair(semantic_pair, candidate.cells[0])
    elif error_type is ErrorType.EMBEDDED_VALUE:
        variant = deterministic_embedded_variant(entry, candidate, seed=seed)
    rng = random.Random(stable_priority(seed, candidate.candidate_id))
    modified, change = apply_cell_corruption(
        entry,
        candidate.cells[0],
        error_type,
        rng=rng,
        variant=variant,
        semantic_collision_reference_entry=semantic_collision_reference_entry,
        scope=candidate.key.scope.value,
        dependency_role=candidate.key.role,
    )
    return modified, (change,)


def change_as_dict(change: ChangeRecord, *, operation_id: str, dataset: str) -> dict[str, Any]:
    return {
        "operation_id": operation_id,
        "dataset": dataset,
        "entry_id": change.entry_id,
        "table": change.cell.table,
        "column": change.cell.column,
        "row": change.cell.row,
        "error_type": change.error_type.value,
        "clean_value": change.clean_value,
        "corrupted_value": change.corrupted_value,
        "scope": change.scope,
        "dependency_role": change.dependency_role,
        "generator_id": change.generator_id,
    }

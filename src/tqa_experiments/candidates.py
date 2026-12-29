"""Candidate-opportunity accounting, separate from benchmark allocation."""

from __future__ import annotations

import hashlib
import heapq
import random
from dataclasses import dataclass
from typing import Any

from .cells import CellRef
from .corruptions import (
    CorruptionRejected,
    format_syntax_inconsistency,
    is_missing,
    typographical_candidate_eligible,
)
from .entries import iter_tables
from .profiling import (
    ColumnProfile,
    StructuralType,
    profile_entry,
    recognized_format,
)
from .semantic_eligibility import value_eligibility
from .taxonomy import ErrorType


@dataclass(frozen=True)
class CandidateInventory:
    """Eligible cells by type plus two-cell misfield operations.

    Synonym and abbreviation sets are provisional until a valid alternative is
    generated and passes the frozen-ledger screen.
    """

    cells_by_type: dict[ErrorType, frozenset[CellRef]]
    misfield_pairs: tuple[tuple[CellRef, CellRef], ...]
    provisional_types: frozenset[ErrorType]

    def eligible_union(self) -> frozenset[CellRef]:
        cells: set[CellRef] = set()
        for type_cells in self.cells_by_type.values():
            cells.update(type_cells)
        return frozenset(cells)


def _synonym_eligible(value: Any, profile: ColumnProfile) -> bool:
    return value_eligibility(value, profile, ErrorType.SYNONYMOUS_REPRESENTATION).eligible


def _abbreviation_eligible(value: Any, profile: ColumnProfile) -> bool:
    return value_eligibility(value, profile, ErrorType.ABBREVIATED_REPRESENTATION).eligible


def _embedded_eligible(value: Any, profile: ColumnProfile) -> bool:
    if is_missing(value) or profile.structural_type is StructuralType.FREE_TEXT:
        return False
    serialized = str(value).strip()
    return bool(serialized) and len(serialized) <= 80


def _format_corruptible(value: Any) -> bool:
    """Require the eligibility gate to produce an actual reversible alternative."""

    try:
        format_syntax_inconsistency(value, random.Random(0))
    except CorruptionRejected:
        return False
    return True


def candidate_inventory(
    entry: dict[str, Any],
    profiles: dict[tuple[str, str], ColumnProfile] | None = None,
    *,
    collect_misfield_pairs: bool = True,
    max_misfield_pairs: int | None = None,
    misfield_pair_seed: int = 0,
) -> CandidateInventory:
    if max_misfield_pairs is not None and max_misfield_pairs < 1:
        raise ValueError("max_misfield_pairs must be positive or None")
    profiles = profiles or profile_entry(entry)
    cells_by_type: dict[ErrorType, set[CellRef]] = {error_type: set() for error_type in ErrorType}
    misfield_pairs: list[tuple[CellRef, CellRef]] = []
    misfield_heap: list[tuple[int, tuple[str, str, int, str], tuple[CellRef, CellRef]]] = []

    for table_name, table in iter_tables(entry):
        columns = [str(column) for column in table["table_columns"]]
        for row_index, row in enumerate(table["table_content"]):
            for column_index, column in enumerate(columns):
                value = row[column_index]
                cell = CellRef(table_name, column, row_index)
                profile = profiles[(table_name, column)]
                if not is_missing(value):
                    cells_by_type[ErrorType.MISSING_VALUE].add(cell)
                if typographical_candidate_eligible(value) and profile.structural_type not in {
                    StructuralType.DATE,
                    StructuralType.IDENTIFIER,
                }:
                    cells_by_type[ErrorType.TYPOGRAPHICAL_CORRUPTION].add(cell)
                if recognized_format(
                    value, profile.semantic_type
                ) is not None and _format_corruptible(value):
                    cells_by_type[ErrorType.FORMAT_SYNTAX_INCONSISTENCY].add(cell)
                if _synonym_eligible(value, profile):
                    cells_by_type[ErrorType.SYNONYMOUS_REPRESENTATION].add(cell)
                if _abbreviation_eligible(value, profile):
                    cells_by_type[ErrorType.ABBREVIATED_REPRESENTATION].add(cell)
                if _embedded_eligible(value, profile):
                    cells_by_type[ErrorType.EMBEDDED_VALUE].add(cell)

            for first_index, first_column in enumerate(columns):
                first_profile = profiles[(table_name, first_column)]
                if first_profile.structural_type is StructuralType.IDENTIFIER:
                    continue
                for second_index in range(first_index + 1, len(columns)):
                    second_column = columns[second_index]
                    second_profile = profiles[(table_name, second_column)]
                    if second_profile.structural_type is StructuralType.IDENTIFIER:
                        continue
                    if first_profile.structural_type is second_profile.structural_type:
                        continue
                    first_value, second_value = row[first_index], row[second_index]
                    if (
                        is_missing(first_value)
                        or is_missing(second_value)
                        or first_value == second_value
                    ):
                        continue
                    first = CellRef(table_name, first_column, row_index)
                    second = CellRef(table_name, second_column, row_index)
                    if collect_misfield_pairs:
                        if max_misfield_pairs is None:
                            misfield_pairs.append((first, second))
                        else:
                            label = (
                                f"{misfield_pair_seed}:{table_name}:{row_index}:"
                                f"{first_column}:{second_column}"
                            )
                            priority = int.from_bytes(
                                hashlib.sha256(label.encode()).digest()[:8], "big"
                            )
                            tie = (table_name, first_column, row_index, second_column)
                            record = (-priority, tie, (first, second))
                            if len(misfield_heap) < max_misfield_pairs:
                                heapq.heappush(misfield_heap, record)
                            elif record > misfield_heap[0]:
                                heapq.heapreplace(misfield_heap, record)
                    if not collect_misfield_pairs or max_misfield_pairs is None:
                        cells_by_type[ErrorType.MISFIELDED_VALUE].update((first, second))

    if collect_misfield_pairs and max_misfield_pairs is not None:
        misfield_pairs = [pair for _priority, _tie, pair in sorted(misfield_heap, reverse=True)]
        for pair in misfield_pairs:
            cells_by_type[ErrorType.MISFIELDED_VALUE].update(pair)

    return CandidateInventory(
        cells_by_type={error_type: frozenset(cells) for error_type, cells in cells_by_type.items()},
        misfield_pairs=tuple(misfield_pairs),
        provisional_types=frozenset(
            {
                ErrorType.SYNONYMOUS_REPRESENTATION,
                ErrorType.ABBREVIATED_REPRESENTATION,
            }
        ),
    )

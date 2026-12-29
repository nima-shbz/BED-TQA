"""Rate accounting recovered from the historical benchmark injector."""

from __future__ import annotations

import math
from collections.abc import Iterable, Mapping
from typing import Any

from .cells import CellRef
from .entries import iter_tables


def entry_total_cells(entry: Mapping[str, Any]) -> int:
    """Count the materialized cells used by the historical density denominator."""

    return sum(
        len(table["table_columns"]) * len(table["table_content"])
        for _table_name, table in iter_tables(dict(entry))
    )


def proportional_type_target(
    total_cells: int,
    overall_density: float,
    applicable_type_count: int,
) -> int:
    """Historical per-entry base cap: max(1, round(density * cells / K))."""

    if total_cells < 0:
        raise ValueError("total_cells must be non-negative")
    if not 0 <= overall_density <= 1:
        raise ValueError("overall_density must be between zero and one")
    if applicable_type_count < 1:
        raise ValueError("applicable_type_count must be positive")
    return max(1, round(overall_density * total_cells / applicable_type_count))


def aggregate_proportional_target(
    entry_cell_counts: Iterable[int],
    overall_density: float,
    applicable_type_count: int,
) -> int:
    """Sum historical per-entry caps for one error type."""

    return sum(
        proportional_type_target(cells, overall_density, applicable_type_count)
        for cells in entry_cell_counts
    )


def total_cell_density(affected_cells: int, total_cells: int) -> float:
    if affected_cells < 0 or total_cells < 0:
        raise ValueError("cell counts must be non-negative")
    if affected_cells > total_cells:
        raise ValueError("affected cells cannot exceed total cells")
    return affected_cells / total_cells if total_cells else 0.0


def cells_in_scope(
    cells: Iterable[CellRef],
    scope_cells: set[tuple[str, str, int]],
) -> set[CellRef]:
    """Select CellRefs whose tuple coordinates occur in a provenance scope."""

    return {cell for cell in cells if cell.as_tuple() in scope_cells}


def semantic_answer_scope_target(
    per_type_quota: int,
    eligible_answer_scope_cells: int,
    conditional_fraction: float,
) -> int:
    """Conditional semantic target, capped by the equal-share type quota."""

    if per_type_quota < 0 or eligible_answer_scope_cells < 0:
        raise ValueError("cell counts must be non-negative")
    if not 0 <= conditional_fraction <= 1:
        raise ValueError("conditional_fraction must be between zero and one")
    return min(
        per_type_quota,
        math.ceil(conditional_fraction * eligible_answer_scope_cells),
    )


def equal_affected_cell_quota(
    total_cells: int,
    overall_density: float,
    applicable_type_count: int,
    *,
    require_even: bool = False,
) -> int:
    """Dataset-level equal-share quota, optionally lowered to an even mass."""

    if total_cells < 0:
        raise ValueError("total_cells must be non-negative")
    if not 0 <= overall_density <= 1:
        raise ValueError("overall_density must be between zero and one")
    if applicable_type_count < 1:
        raise ValueError("applicable_type_count must be positive")
    quota = round(overall_density * total_cells / applicable_type_count)
    return quota - quota % 2 if require_even else quota


def strict_balanced_cells(
    requested_per_type: int,
    realizable_by_type: Mapping[str, int],
) -> int:
    """Affected-cell upper bound with equal mass and no shortfall redistribution."""

    if requested_per_type < 0:
        raise ValueError("requested_per_type must be non-negative")
    if not realizable_by_type:
        raise ValueError("at least one type is required")
    if any(value < 0 for value in realizable_by_type.values()):
        raise ValueError("realizable capacity must be non-negative")
    per_type = min(requested_per_type, min(realizable_by_type.values()))
    return per_type * len(realizable_by_type)

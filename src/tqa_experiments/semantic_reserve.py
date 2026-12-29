"""Final acceptance checks for the frozen semantic corruption reserve."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any


def validate_final_semantic_reserve(
    summary: Mapping[str, Any],
    requirements: Mapping[str, Any],
    approved_deviations: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    """Validate that every capacity shortfall is explicitly approved.

    The function does not alter or rebalance the accepted semantic ledger. It
    converts an already reviewed capacity decision into a machine-checkable
    manifest so the downstream allocator cannot silently relax it.
    """

    coverage = {
        (str(row["error_type"]), str(row["scope"])): int(
            row["machine_validated_covered_cells"]
        )
        for row in summary["coverage_by_type_scope"]
    }
    goals = {
        "answer_supporting": int(
            requirements["capacity_goal_per_type"]["answer_supporting_valid_clean_cells"]
        ),
        "outside_answer_supporting": int(
            requirements["capacity_goal_per_type"][
                "outside_answer_supporting_valid_clean_cells"
            ]
        ),
    }
    deviations = {
        (str(row["error_type"]), str(row["scope"])): int(row["approved_shortfall_cells"])
        for row in approved_deviations
    }
    if any(value < 0 for value in deviations.values()):
        raise ValueError("approved shortfalls must be non-negative")

    rows: list[dict[str, Any]] = []
    unapproved: list[dict[str, Any]] = []
    for key in sorted(coverage):
        error_type, scope = key
        goal = goals[scope]
        actual = coverage[key]
        shortfall = max(goal - actual, 0)
        approved = deviations.get(key, 0)
        if shortfall != approved:
            unapproved.append(
                {
                    "error_type": error_type,
                    "scope": scope,
                    "goal_cells": goal,
                    "actual_cells": actual,
                    "observed_shortfall_cells": shortfall,
                    "approved_shortfall_cells": approved,
                }
            )
        pilot_need = goal // 4
        rows.append(
            {
                "error_type": error_type,
                "scope": scope,
                "goal_cells": goal,
                "actual_cells": actual,
                "surplus_cells": max(actual - goal, 0),
                "shortfall_cells": shortfall,
                "approved_shortfall_cells": approved,
                "pilot_selected_cell_need": pilot_need,
                "reserve_cells_after_pilot_selection": actual - pilot_need,
                "capacity_multiple_over_pilot_need": actual / pilot_need,
            }
        )

    unknown = sorted(set(deviations) - set(coverage))
    if unknown:
        raise ValueError(f"approved deviations reference unknown strata: {unknown!r}")
    if unapproved:
        raise ValueError(f"semantic capacity contains unapproved deviations: {unapproved!r}")

    return {
        "semantic_capacity_accepted": True,
        "coverage_by_type_scope": rows,
        "total_covered_cells": sum(coverage.values()),
        "total_approved_shortfall_cells": sum(deviations.values()),
        "no_ledger_rebalancing_performed": True,
        "additional_generation_required": False,
    }

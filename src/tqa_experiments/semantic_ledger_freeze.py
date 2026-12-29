"""Freeze a semantic candidate ledger from independent validation decisions."""

from __future__ import annotations

import math
from collections import Counter, defaultdict
from collections.abc import Mapping, Sequence
from typing import Any


def _unique_by(rows: Sequence[Mapping[str, Any]], key: str) -> dict[str, Mapping[str, Any]]:
    indexed: dict[str, Mapping[str, Any]] = {}
    for row in rows:
        value = str(row[key])
        if value in indexed:
            raise ValueError(f"duplicate {key}: {value}")
        indexed[value] = row
    return indexed


def freeze_machine_semantic_ledger(
    validated_rows: Sequence[Mapping[str, Any]],
    selected_cells: Sequence[Mapping[str, Any]],
    capacity_goal_per_type: Mapping[str, int],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, Any], dict[str, Any]]:
    """Apply the frozen independent-validator rule and summarize cell-level yield."""

    validated = _unique_by(validated_rows, "candidate_id")
    selected = _unique_by(selected_cells, "custom_id")
    validated_custom_ids = {
        str(row.get("generator_custom_id", row.get("custom_id")))
        for row in validated.values()
    }
    if not validated_custom_ids <= set(selected):
        extra = sorted(validated_custom_ids - set(selected))
        raise ValueError(f"validated cells are absent from selected-cell audit: {extra[:5]}")

    accepted_pairs: list[dict[str, Any]] = []
    for candidate_id in sorted(validated):
        row = dict(validated[candidate_id])
        if not bool(row["semantic_accepted"]):
            continue
        row.update(
            {
                "ledger_status": "accepted_primary_semantic_pair",
                "final_semantic_accepted": True,
                "final_semantic_decision_source": "independent_validator",
                "final_semantic_rule": (
                    "relation_valid AND direction_valid AND "
                    "predicted_type_equals_requested_type"
                ),
            }
        )
        accepted_pairs.append(row)

    by_cell: dict[str, list[Mapping[str, Any]]] = defaultdict(list)
    for row in validated.values():
        custom_id = str(row.get("generator_custom_id", row.get("custom_id")))
        by_cell[custom_id].append(row)

    cells: list[dict[str, Any]] = []
    for custom_id in sorted(selected):
        source = dict(selected[custom_id])
        candidates = by_cell.get(custom_id, [])
        accepted_ids = sorted(
            str(row["candidate_id"]) for row in candidates if row["semantic_accepted"]
        )
        if accepted_ids:
            status = "machine_validated_covered"
        elif candidates:
            status = "all_semantic_candidates_rejected"
        else:
            status = "no_candidate_reached_semantic_validation"
        cells.append(
            {
                **source,
                "candidate_pairs_reaching_semantic_validation": len(candidates),
                "accepted_candidate_ids": accepted_ids,
                "semantic_covered": bool(accepted_ids),
                "coverage_status": status,
            }
        )

    type_scope = Counter(
        (str(row["error_type"]), str(row["scope"]), "selected") for row in cells
    )
    dataset_type_scope = Counter(
        (
            str(row["dataset"]),
            str(row["error_type"]),
            str(row["scope"]),
            "selected",
        )
        for row in cells
    )
    for row in cells:
        if not row["semantic_covered"]:
            continue
        type_scope[(str(row["error_type"]), str(row["scope"]), "covered")] += 1
        dataset_type_scope[
            (
                str(row["dataset"]),
                str(row["error_type"]),
                str(row["scope"]),
                "covered",
            )
        ] += 1

    coverage_rows: list[dict[str, Any]] = []
    top_up_rows: list[dict[str, Any]] = []
    error_types = sorted({str(row["error_type"]) for row in cells})
    for error_type in error_types:
        for scope in ("answer_supporting", "outside_answer_supporting"):
            selected_count = type_scope[(error_type, scope, "selected")]
            covered = type_scope[(error_type, scope, "covered")]
            yield_rate = covered / selected_count if selected_count else 0.0
            goal_key = f"{scope}_valid_clean_cells"
            capacity_goal = int(capacity_goal_per_type[goal_key])
            accepted_shortfall = max(capacity_goal - covered, 0)
            estimated_generation_cells = (
                math.ceil(accepted_shortfall / yield_rate)
                if accepted_shortfall and yield_rate
                else 0
            )
            coverage_rows.append(
                {
                    "error_type": error_type,
                    "scope": scope,
                    "wave_a_selected_cells": selected_count,
                    "machine_validated_covered_cells": covered,
                    "observed_cell_yield": yield_rate,
                }
            )
            top_up_rows.append(
                {
                    "error_type": error_type,
                    "scope": scope,
                    "final_capacity_goal": capacity_goal,
                    "current_machine_validated_cells": covered,
                    "minimum_additional_accepted_cells": accepted_shortfall,
                    "observed_wave_a_cell_yield": yield_rate,
                    "point_estimate_additional_generation_cells": estimated_generation_cells,
                }
            )

    by_dataset = [
        {
            "dataset": key[0],
            "error_type": key[1],
            "scope": key[2],
            "wave_a_selected_cells": count,
            "machine_validated_covered_cells": dataset_type_scope[
                (key[0], key[1], key[2], "covered")
            ],
        }
        for key, count in sorted(dataset_type_scope.items())
        if key[3] == "selected"
    ]
    rejection_reasons = Counter(
        reason
        for row in validated.values()
        if not row["semantic_accepted"]
        for reason in row.get("semantic_rejection_reasons", [])
    )
    summary = {
        "schema_version": 1,
        "status": "wave_a_machine_semantic_ledger_frozen",
        "api_calls": 0,
        "decision_rule": (
            "relation_valid AND direction_valid AND predicted_type_equals_requested_type"
        ),
        "confidence_used_as_acceptance_threshold": False,
        "validated_candidate_pairs": len(validated),
        "accepted_candidate_pairs": len(accepted_pairs),
        "rejected_candidate_pairs": len(validated) - len(accepted_pairs),
        "accepted_pair_rate": len(accepted_pairs) / len(validated) if validated else 0.0,
        "selected_cells": len(selected),
        "cells_reaching_semantic_validation": len(by_cell),
        "machine_validated_covered_cells": sum(bool(row["semantic_covered"]) for row in cells),
        "uncovered_cells": sum(not bool(row["semantic_covered"]) for row in cells),
        "coverage_by_type_scope": coverage_rows,
        "coverage_by_dataset_type_scope": by_dataset,
        "rejection_reasons": dict(sorted(rejection_reasons.items())),
    }
    top_up = {
        "schema_version": 1,
        "status": "adaptive_top_up_planned_not_launched",
        "api_calls": 0,
        "basis": "independent-validator Wave A cell-level yield",
        "capacity_goal_per_type": dict(capacity_goal_per_type),
        "requirements": top_up_rows,
        "totals": {
            "minimum_additional_accepted_cells": sum(
                row["minimum_additional_accepted_cells"] for row in top_up_rows
            ),
            "point_estimate_additional_generation_cells": sum(
                row["point_estimate_additional_generation_cells"] for row in top_up_rows
            ),
        },
        "execution_rule": (
            "Run bounded adaptive waves, preserve strict eligibility and the frozen "
            "question-independent generation boundary, and recompute observed yield after "
            "each wave. Point estimates contain no safety margin and authorize no API calls."
        ),
    }
    return accepted_pairs, cells, summary, top_up

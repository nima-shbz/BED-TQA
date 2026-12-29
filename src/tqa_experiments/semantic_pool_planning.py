"""No-API selection and cost planning for a revised semantic candidate pool."""

from __future__ import annotations

import hashlib
import math
from collections import Counter, defaultdict
from collections.abc import Iterable, Mapping
from typing import Any


def _priority(seed: int, candidate_id: str) -> int:
    return int.from_bytes(
        hashlib.sha256(f"{seed}:{candidate_id}".encode()).digest()[:8], "big"
    )


def select_wave_candidates(
    candidates: Iterable[Mapping[str, Any]],
    *,
    datasets: Iterable[str],
    error_types: Iterable[str],
    target_per_dataset_type: int,
    distractor_per_dataset_type: int,
    seed: int,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Select a bounded semantic wave with role coverage and no cell reuse."""

    if min(target_per_dataset_type, distractor_per_dataset_type) < 0:
        raise ValueError("semantic sampling quotas must be non-negative")
    pools: dict[tuple[str, str, str], list[dict[str, Any]]] = defaultdict(list)
    allowed_datasets = tuple(datasets)
    allowed_types = tuple(error_types)
    for candidate in candidates:
        row = dict(candidate)
        if row.get("dataset") not in allowed_datasets:
            continue
        if row.get("error_type") not in allowed_types:
            continue
        pools[(row["dataset"], row["error_type"], row["scope"])].append(row)
    for rows in pools.values():
        rows.sort(key=lambda row: _priority(seed, str(row["candidate_id"])))

    selected: list[dict[str, Any]] = []
    underfill: list[dict[str, Any]] = []
    occupied: set[tuple[str, str, str, int]] = set()
    used_entry_types: set[tuple[str, str]] = set()
    used_values: set[tuple[str, str, str]] = set()

    def coordinate(row: Mapping[str, Any]) -> tuple[str, str, str, int]:
        cell = row["affected_cells"][0]
        return row["entry_id"], cell["table"], cell["column"], int(cell["row"])

    def eligible(row: Mapping[str, Any]) -> bool:
        value_key = (
            row["dataset"],
            row["error_type"],
            str(row["normalized_clean_value"]),
        ) if "normalized_clean_value" in row else None
        return (
            len(row["affected_cells"]) == 1
            and coordinate(row) not in occupied
            and (row["entry_id"], row["error_type"]) not in used_entry_types
            and (value_key is None or value_key not in used_values)
        )

    def accept(row: dict[str, Any]) -> None:
        selected.append(row)
        occupied.add(coordinate(row))
        used_entry_types.add((row["entry_id"], row["error_type"]))
        if "normalized_clean_value" in row:
            used_values.add(
                (
                    row["dataset"],
                    row["error_type"],
                    str(row["normalized_clean_value"]),
                )
            )

    for dataset in allowed_datasets:
        for error_type in allowed_types:
            target_pool = pools[(dataset, error_type, "answer_supporting")]
            chosen = 0
            roles = sorted({str(row["role"]) for row in target_pool})
            for role in roles:
                if chosen >= target_per_dataset_type:
                    break
                row = next(
                    (item for item in target_pool if item["role"] == role and eligible(item)),
                    None,
                )
                if row is not None:
                    accept(row)
                    chosen += 1
            for row in target_pool:
                if chosen >= target_per_dataset_type:
                    break
                if eligible(row):
                    accept(row)
                    chosen += 1
            if chosen < target_per_dataset_type:
                underfill.append(
                    {
                        "dataset": dataset,
                        "error_type": error_type,
                        "scope": "answer_supporting",
                        "requested": target_per_dataset_type,
                        "selected": chosen,
                    }
                )

            distractor_pool = pools[
                (dataset, error_type, "outside_answer_supporting")
            ]
            chosen = 0
            for row in distractor_pool:
                if chosen >= distractor_per_dataset_type:
                    break
                if eligible(row):
                    accept(row)
                    chosen += 1
            if chosen < distractor_per_dataset_type:
                underfill.append(
                    {
                        "dataset": dataset,
                        "error_type": error_type,
                        "scope": "outside_answer_supporting",
                        "requested": distractor_per_dataset_type,
                        "selected": chosen,
                    }
                )

    # Dataset-level shortfalls are redistributed globally. This follows the
    # benchmark's "where feasible" balance rule without broadening eligibility.
    underfill = []
    desired_by_scope = {
        "answer_supporting": len(allowed_datasets) * target_per_dataset_type,
        "outside_answer_supporting": len(allowed_datasets)
        * distractor_per_dataset_type,
    }
    for error_type in allowed_types:
        for scope_name, requested in desired_by_scope.items():
            current = sum(
                1
                for row in selected
                if row["error_type"] == error_type and row["scope"] == scope_name
            )
            pool = [
                row
                for dataset in allowed_datasets
                for row in pools[(dataset, error_type, scope_name)]
            ]
            while current < requested:
                dataset_counts = Counter(
                    row["dataset"]
                    for row in selected
                    if row["error_type"] == error_type and row["scope"] == scope_name
                )
                choices = [row for row in pool if eligible(row)]
                if not choices:
                    break
                choices.sort(
                    key=lambda row: (
                        dataset_counts[row["dataset"]],
                        _priority(seed, str(row["candidate_id"])),
                    )
                )
                accept(choices[0])
                current += 1
            if current < requested:
                underfill.append(
                    {
                        "dataset": "GLOBAL",
                        "error_type": error_type,
                        "scope": scope_name,
                        "requested": requested,
                        "selected": current,
                    }
                )
    return selected, underfill


def cost_scenarios(config: Mapping[str, Any], selected_cells: int) -> dict[str, Any]:
    generation = config["generation"]
    validation = config["semantic_validation"]
    variants = int(generation["variants_per_cell"])
    proposed_pairs = selected_cells * variants
    prior_rate = float(
        config["planning_prior"]["historical_mechanical_pair_acceptance_rate"]
    )
    expected_validation = math.ceil(proposed_pairs * prior_rate)

    def stage_cost(stage: Mapping[str, Any], requests: int, tier: str) -> float:
        prices = config["short_context_prices_usd_per_million_tokens"][tier][
            stage["model"]
        ]
        return requests * (
            int(stage["max_input_tokens"]) * float(prices["input"])
            + int(stage["max_output_tokens"]) * float(prices["output"])
        ) / 1_000_000

    scenarios = {}
    for tier in ("standard", "batch"):
        generation_cost = stage_cost(generation, selected_cells, tier)
        expected_validation_cost = stage_cost(validation, expected_validation, tier)
        maximum_validation_cost = stage_cost(validation, proposed_pairs, tier)
        scenarios[tier] = {
            "generation_requests": selected_cells,
            "generation_upper_bound_usd": round(generation_cost, 4),
            "validation_requests_planning_prior": expected_validation,
            "validation_prior_scenario_usd": round(expected_validation_cost, 4),
            "validation_requests_upper_bound": proposed_pairs,
            "validation_upper_bound_usd": round(maximum_validation_cost, 4),
            "combined_prior_scenario_usd": round(
                generation_cost + expected_validation_cost, 4
            ),
            "combined_upper_bound_usd": round(
                generation_cost + maximum_validation_cost, 4
            ),
        }
    return {
        "selected_clean_cells": selected_cells,
        "proposed_pairs_upper_bound": proposed_pairs,
        "difficulty_screening_requests": 0,
        "scenarios": scenarios,
    }


def summarize_selection(rows: Iterable[Mapping[str, Any]]) -> dict[str, Any]:
    selected = list(rows)
    counts = Counter(
        (row["dataset"], row["error_type"], row["scope"], row["role"])
        for row in selected
    )
    return {
        "selected_cells": len(selected),
        "distinct_entries": len({row["entry_id"] for row in selected}),
        "strata": [
            {
                "dataset": key[0],
                "error_type": key[1],
                "scope": key[2],
                "role": key[3],
                "cells": value,
            }
            for key, value in sorted(counts.items())
        ],
    }

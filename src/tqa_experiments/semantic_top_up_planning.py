"""Deterministic no-API planning for semantic-ledger top-up waves."""

from __future__ import annotations

import hashlib
import math
from collections import Counter
from collections.abc import Iterable, Mapping, Sequence
from typing import Any


def _priority(seed: int, candidate_id: str) -> int:
    return int.from_bytes(
        hashlib.sha256(f"{seed}:{candidate_id}".encode()).digest()[:8], "big"
    )


def _coordinate(row: Mapping[str, Any]) -> tuple[str, str, str, str, int]:
    cell = row["affected_cells"][0]
    return (
        str(row["dataset"]),
        str(row["entry_id"]),
        str(cell["table"]),
        str(cell["column"]),
        int(cell["row"]),
    )


def select_top_up_candidates(
    candidates: Iterable[Mapping[str, Any]],
    prior_cells: Sequence[Mapping[str, Any]],
    *,
    datasets: Sequence[str],
    quotas: Sequence[Mapping[str, Any]],
    seed: int,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, Any]]:
    """Select unused cells while preserving global entry, value, and coordinate rules."""

    allowed_datasets = set(datasets)
    prior = [dict(row) for row in prior_cells]
    used_coordinates = {_coordinate(row) for row in prior}
    used_entry_types = {
        (str(row["dataset"]), str(row["entry_id"]), str(row["error_type"]))
        for row in prior
    }
    used_values = {
        (
            str(row["dataset"]),
            str(row["error_type"]),
            str(row["normalized_clean_value"]),
        )
        for row in prior
    }
    selected: list[dict[str, Any]] = []
    underfill: list[dict[str, Any]] = []
    rejection_counts: Counter[str] = Counter()

    pools: dict[tuple[str, str], list[dict[str, Any]]] = {}
    for quota in quotas:
        key = (str(quota["error_type"]), str(quota["scope"]))
        if key in pools:
            raise ValueError(f"duplicate top-up quota: {key}")
        rows = [
            dict(row)
            for row in candidates
            if row.get("dataset") in allowed_datasets
            and row.get("error_type") == key[0]
            and row.get("scope") == key[1]
        ]
        rows.sort(key=lambda row: _priority(seed, str(row["candidate_id"])))
        pools[key] = rows

    def eligible(row: Mapping[str, Any], *, count_rejection: bool = False) -> bool:
        if len(row.get("affected_cells", ())) != 1:
            if count_rejection:
                rejection_counts["not_single_cell"] += 1
            return False
        coordinate = _coordinate(row)
        entry_type = (
            str(row["dataset"]),
            str(row["entry_id"]),
            str(row["error_type"]),
        )
        value_key = (
            str(row["dataset"]),
            str(row["error_type"]),
            str(row["normalized_clean_value"]),
        )
        if coordinate in used_coordinates:
            if count_rejection:
                rejection_counts["coordinate_already_used"] += 1
            return False
        if entry_type in used_entry_types:
            if count_rejection:
                rejection_counts["entry_type_already_used"] += 1
            return False
        if value_key in used_values:
            if count_rejection:
                rejection_counts["clean_value_already_used"] += 1
            return False
        return True

    def accept(row: dict[str, Any]) -> None:
        selected.append(row)
        used_coordinates.add(_coordinate(row))
        used_entry_types.add(
            (str(row["dataset"]), str(row["entry_id"]), str(row["error_type"]))
        )
        used_values.add(
            (
                str(row["dataset"]),
                str(row["error_type"]),
                str(row["normalized_clean_value"]),
            )
        )

    prior_dataset_counts = Counter(
        (str(row["error_type"]), str(row["scope"]), str(row["dataset"])) for row in prior
    )
    prior_role_counts = Counter(
        (str(row["error_type"]), str(row["scope"]), str(row["role"])) for row in prior
    )
    for quota in quotas:
        error_type = str(quota["error_type"])
        scope = str(quota["scope"])
        requested = int(quota["cells"])
        if requested < 0:
            raise ValueError("top-up quotas must be non-negative")
        pool = pools[(error_type, scope)]
        chosen = 0
        while chosen < requested:
            choices = [row for row in pool if eligible(row)]
            if not choices:
                break
            current_dataset_counts = Counter(
                str(row["dataset"])
                for row in selected
                if row["error_type"] == error_type and row["scope"] == scope
            )
            current_role_counts = Counter(
                str(row["role"])
                for row in selected
                if row["error_type"] == error_type and row["scope"] == scope
            )
            choices.sort(
                key=lambda row: (
                    prior_dataset_counts[(error_type, scope, str(row["dataset"]))]
                    + current_dataset_counts[str(row["dataset"])],
                    prior_role_counts[(error_type, scope, str(row["role"]))]
                    + current_role_counts[str(row["role"])],
                    _priority(seed, str(row["candidate_id"])),
                )
            )
            accept(choices[0])
            chosen += 1
        if chosen < requested:
            underfill.append(
                {
                    "error_type": error_type,
                    "scope": scope,
                    "requested": requested,
                    "selected": chosen,
                }
            )
        for row in pool:
            eligible(row, count_rejection=True)

    selected_ids = [str(row["candidate_id"]) for row in selected]
    if len(selected_ids) != len(set(selected_ids)):
        raise AssertionError("top-up selection contains duplicate candidate IDs")
    audit = {
        "prior_cells": len(prior),
        "selected_cells": len(selected),
        "coordinates_disjoint_from_prior": not any(
            _coordinate(row) in {_coordinate(prior_row) for prior_row in prior}
            for row in selected
        ),
        "entry_types_disjoint_from_prior": not any(
            (str(row["dataset"]), str(row["entry_id"]), str(row["error_type"]))
            in {
                (
                    str(prior_row["dataset"]),
                    str(prior_row["entry_id"]),
                    str(prior_row["error_type"]),
                )
                for prior_row in prior
            }
            for row in selected
        ),
        "normalized_values_disjoint_from_prior": not any(
            (
                str(row["dataset"]),
                str(row["error_type"]),
                str(row["normalized_clean_value"]),
            )
            in {
                (
                    str(prior_row["dataset"]),
                    str(prior_row["error_type"]),
                    str(prior_row["normalized_clean_value"]),
                )
                for prior_row in prior
            }
            for row in selected
        ),
        "selected_coordinates_unique": len({_coordinate(row) for row in selected})
        == len(selected),
        "selected_entry_types_unique": len(
            {
                (str(row["dataset"]), str(row["entry_id"]), str(row["error_type"]))
                for row in selected
            }
        )
        == len(selected),
        "selected_normalized_values_unique_within_dataset_type": len(
            {
                (
                    str(row["dataset"]),
                    str(row["error_type"]),
                    str(row["normalized_clean_value"]),
                )
                for row in selected
            }
        )
        == len(selected),
        "rejection_counts_after_selection": dict(sorted(rejection_counts.items())),
    }
    return selected, underfill, audit


def top_up_cost_scenarios(config: Mapping[str, Any], selected_cells: int) -> dict[str, Any]:
    """Estimate Wave B cost from frozen prices and observed Wave A request yield."""

    generation = config["generation"]
    validation = config["semantic_validation"]
    variants = int(generation["variants_per_cell"])
    proposed_pairs = selected_cells * variants
    planning_basis = config["planning_basis"]
    observed_mechanical_rate = float(
        planning_basis["observed_mechanical_pair_acceptance_rate"]
        if "observed_mechanical_pair_acceptance_rate" in planning_basis
        else planning_basis["wave_a_mechanical_pair_acceptance_rate"]
    )
    expected_validation_requests = math.ceil(proposed_pairs * observed_mechanical_rate)

    def stage_cost(stage: Mapping[str, Any], requests: int, tier: str) -> float:
        prices = config["short_context_prices_usd_per_million_tokens"][tier][
            stage["model"]
        ]
        return requests * (
            int(stage["max_input_tokens"]) * float(prices["input"])
            + int(stage["max_output_tokens"]) * float(prices["output"])
        ) / 1_000_000

    scenarios: dict[str, Any] = {}
    pricing_tiers = config.get(
        "pricing_tiers",
        tuple(config["short_context_prices_usd_per_million_tokens"]),
    )
    for tier in pricing_tiers:
        generation_upper = stage_cost(generation, selected_cells, tier)
        validation_expected = stage_cost(
            validation, expected_validation_requests, tier
        )
        validation_upper = stage_cost(validation, proposed_pairs, tier)
        scenarios[tier] = {
            "generation_requests": selected_cells,
            "generation_upper_bound_usd": round(generation_upper, 4),
            "validation_requests_observed_yield_estimate": expected_validation_requests,
            "validation_observed_yield_scenario_usd": round(validation_expected, 4),
            "validation_requests_upper_bound": proposed_pairs,
            "validation_upper_bound_usd": round(validation_upper, 4),
            "combined_observed_yield_scenario_usd": round(
                generation_upper + validation_expected, 4
            ),
            "combined_upper_bound_usd": round(
                generation_upper + validation_upper, 4
            ),
        }
    observed = (
        planning_basis["observed_costs_usd"]
        if "observed_costs_usd" in planning_basis
        else planning_basis["wave_a_observed_costs_usd"]
    )
    observed_generation_requests = int(
        planning_basis["observed_generation_requests"]
        if "observed_generation_requests" in planning_basis
        else planning_basis["wave_a_generation_requests"]
    )
    observed_validation_requests = int(
        planning_basis["observed_validation_requests"]
        if "observed_validation_requests" in planning_basis
        else planning_basis["wave_a_validation_requests"]
    )
    observed_run_rate = (
        selected_cells
        * float(observed["generation"])
        / observed_generation_requests
        + expected_validation_requests
        * float(observed["validation"])
        / observed_validation_requests
    )
    result = {
        "selected_clean_cells": selected_cells,
        "proposed_pairs_upper_bound": proposed_pairs,
        "expected_validation_requests": expected_validation_requests,
        "difficulty_screening_requests": 0,
        "scenarios": scenarios,
        "pricing_must_be_rechecked_before_submission": True,
    }
    estimate_key = (
        "observed_run_rate_point_estimate_usd"
        if "observed_generation_requests" in planning_basis
        else "observed_wave_a_run_rate_point_estimate_usd"
    )
    result[estimate_key] = round(observed_run_rate, 4)
    return result

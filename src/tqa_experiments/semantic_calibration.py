"""Preflight planning for development-only semantic candidate calibration.

This module deliberately does not submit model requests.  It validates the
calibration design and computes request/cost bounds before a separate runner is
allowed to use paid APIs.
"""

from __future__ import annotations

import argparse
import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping


@dataclass(frozen=True)
class TokenRate:
    input_usd_per_million: float
    output_usd_per_million: float

    def request_cost(self, input_tokens: int, output_tokens: int) -> float:
        if input_tokens < 0 or output_tokens < 0:
            raise ValueError("token counts cannot be negative")
        return (
            input_tokens * self.input_usd_per_million
            + output_tokens * self.output_usd_per_million
        ) / 1_000_000


@dataclass(frozen=True)
class StageEstimate:
    name: str
    model: str
    requests: int
    max_input_tokens: int
    max_output_tokens: int
    undiscounted_usd: float
    billed_upper_bound_usd: float


@dataclass(frozen=True)
class CalibrationEstimate:
    selected_cells: int
    proposed_pairs: int
    expected_valid_pairs: int
    maximum_valid_pairs: int
    expected_screen_requests: int
    maximum_screen_requests: int
    expected_billed_usd: float
    upper_bound_billed_usd: float
    hard_cost_cap_usd: float
    submission_enabled: bool
    stages_expected: tuple[StageEstimate, ...]
    stages_upper_bound: tuple[StageEstimate, ...]

    @property
    def may_submit(self) -> bool:
        return (
            self.submission_enabled
            and self.upper_bound_billed_usd <= self.hard_cost_cap_usd
        )

    def as_dict(self) -> dict[str, Any]:
        def stage(row: StageEstimate) -> dict[str, Any]:
            return {
                "stage": row.name,
                "model": row.model,
                "requests": row.requests,
                "max_input_tokens_per_request": row.max_input_tokens,
                "max_output_tokens_per_request": row.max_output_tokens,
                "undiscounted_usd": round(row.undiscounted_usd, 6),
                "billed_upper_bound_usd": round(row.billed_upper_bound_usd, 6),
            }

        return {
            "selected_cells": self.selected_cells,
            "proposed_pairs": self.proposed_pairs,
            "expected_valid_pairs": self.expected_valid_pairs,
            "maximum_valid_pairs": self.maximum_valid_pairs,
            "expected_screen_requests": self.expected_screen_requests,
            "maximum_screen_requests": self.maximum_screen_requests,
            "expected_billed_usd": round(self.expected_billed_usd, 6),
            "upper_bound_billed_usd": round(self.upper_bound_billed_usd, 6),
            "hard_cost_cap_usd": self.hard_cost_cap_usd,
            "submission_enabled": self.submission_enabled,
            "may_submit": self.may_submit,
            "stages_expected": [stage(row) for row in self.stages_expected],
            "stages_upper_bound": [stage(row) for row in self.stages_upper_bound],
        }


def _positive_int(value: Any, name: str) -> int:
    parsed = int(value)
    if parsed <= 0:
        raise ValueError(f"{name} must be positive")
    return parsed


def _stage_estimate(
    name: str,
    row: Mapping[str, Any],
    requests: int,
    billing_fraction: float,
) -> StageEstimate:
    max_input = _positive_int(row["max_input_tokens"], f"{name}.max_input_tokens")
    max_output = _positive_int(row["max_output_tokens"], f"{name}.max_output_tokens")
    rate = TokenRate(
        float(row["input_usd_per_million_tokens"])
        * max(float(row.get("cache_write_input_multiplier", 1.0)), 1.0),
        float(row["output_usd_per_million_tokens"]),
    )
    if rate.input_usd_per_million < 0 or rate.output_usd_per_million < 0:
        raise ValueError("model prices cannot be negative")
    undiscounted = requests * rate.request_cost(max_input, max_output)
    return StageEstimate(
        name=name,
        model=str(row["model"]),
        requests=requests,
        max_input_tokens=max_input,
        max_output_tokens=max_output,
        undiscounted_usd=undiscounted,
        billed_upper_bound_usd=undiscounted * billing_fraction,
    )


def estimate_calibration(config: Mapping[str, Any]) -> CalibrationEstimate:
    if int(config.get("schema_version", 0)) != 1:
        raise ValueError("unsupported semantic calibration schema")
    sampling = config["sampling"]
    partitions = sampling["source_partitions"]
    error_types = sampling["error_types"]
    per_scope = sampling["per_partition_per_type"]
    selected_per_partition_type = sum(_positive_int(value, f"sampling.{key}") for key, value in per_scope.items())
    selected_cells = len(partitions) * len(error_types) * selected_per_partition_type

    generation = config["generation"]
    validation = config["semantic_validation"]
    screening = config["difficulty_screening"]
    execution = config["execution"]
    if bool(validation.get("must_be_independent_of_generator")) and generation["model"] == validation["model"]:
        raise ValueError("semantic validator must use a model distinct from the generator")
    if bool(screening.get("primary_selection_may_use_screen_result")):
        raise ValueError("primary benchmark candidates cannot be selected on context-screen lift")

    variants_per_cell = _positive_int(generation["variants_per_cell"], "variants_per_cell")
    proposed_pairs = selected_cells * variants_per_cell
    acceptance_rate = float(screening["expected_semantic_acceptance_rate"])
    if not 0.0 <= acceptance_rate <= 1.0:
        raise ValueError("expected semantic acceptance rate must lie in [0,1]")
    expected_valid = math.ceil(proposed_pairs * acceptance_rate)
    context_modes = screening["context_modes"]
    if len(context_modes) != len(set(context_modes)) or not context_modes:
        raise ValueError("context modes must be non-empty and unique")
    expected_screens = expected_valid * len(context_modes)
    maximum_screens = proposed_pairs * len(context_modes)

    if bool(execution["batch"]):
        discount_fraction = float(execution["batch_discount_fraction"])
        if not 0.0 <= discount_fraction <= 1.0:
            raise ValueError("batch discount fraction must lie in [0,1]")
        billing_fraction = 1.0 - discount_fraction
    else:
        billing_fraction = 1.0

    expected_stages = (
        _stage_estimate("generation", generation, selected_cells, billing_fraction),
        _stage_estimate("semantic_validation", validation, proposed_pairs, billing_fraction),
        _stage_estimate("difficulty_screening", screening, expected_screens, billing_fraction),
    )
    upper_stages = (
        _stage_estimate("generation", generation, selected_cells, billing_fraction),
        _stage_estimate("semantic_validation", validation, proposed_pairs, billing_fraction),
        _stage_estimate("difficulty_screening", screening, maximum_screens, billing_fraction),
    )
    expected_cost = sum(stage.billed_upper_bound_usd for stage in expected_stages)
    upper_cost = sum(stage.billed_upper_bound_usd for stage in upper_stages)
    cap = float(execution["hard_cost_cap_usd"])
    if cap <= 0:
        raise ValueError("hard cost cap must be positive")
    if bool(execution.get("stop_if_preflight_upper_bound_exceeds_cap")) and upper_cost > cap:
        raise ValueError(
            f"preflight upper bound ${upper_cost:.2f} exceeds hard cap ${cap:.2f}"
        )
    return CalibrationEstimate(
        selected_cells=selected_cells,
        proposed_pairs=proposed_pairs,
        expected_valid_pairs=expected_valid,
        maximum_valid_pairs=proposed_pairs,
        expected_screen_requests=expected_screens,
        maximum_screen_requests=maximum_screens,
        expected_billed_usd=expected_cost,
        upper_bound_billed_usd=upper_cost,
        hard_cost_cap_usd=cap,
        submission_enabled=bool(execution["submission_enabled"]),
        stages_expected=expected_stages,
        stages_upper_bound=upper_stages,
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--config",
        type=Path,
        default=Path("configs/benchmark/semantic_calibration.json"),
    )
    arguments = parser.parse_args()
    config = json.loads(arguments.config.read_text())
    print(json.dumps(estimate_calibration(config).as_dict(), indent=2, sort_keys=True))


if __name__ == "__main__":
    main()

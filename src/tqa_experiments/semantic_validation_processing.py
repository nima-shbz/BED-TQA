"""Join independent semantic judgments to candidates and freeze validation decisions."""

from __future__ import annotations

import argparse
import json
import statistics
from collections import Counter, defaultdict
from collections.abc import Iterable, Mapping
from pathlib import Path
from typing import Any

from .semantic_costs import usage_cost


def validation_rejections(
    *,
    requested_type: str,
    relation_valid: bool,
    direction_valid: bool,
    predicted_type: str,
) -> tuple[str, ...]:
    """Return the frozen semantic rejection gates; confidence is deliberately absent."""
    reasons: list[str] = []
    if not relation_valid:
        reasons.append("semantic_relation_invalid")
    if not direction_valid:
        reasons.append("corruption_direction_invalid")
    if predicted_type != requested_type:
        reasons.append("predicted_type_mismatch")
    return tuple(reasons)


def _latest(rows: Iterable[Mapping[str, Any]]) -> dict[str, Mapping[str, Any]]:
    latest: dict[str, Mapping[str, Any]] = {}
    for row in rows:
        latest[str(row["custom_id"])] = row
    return latest


def _confidence_summary(values: list[float]) -> dict[str, Any]:
    if not values:
        return {"count": 0, "min": None, "mean": None, "median": None, "max": None}
    return {
        "count": len(values),
        "min": min(values),
        "mean": statistics.fmean(values),
        "median": statistics.median(values),
        "max": max(values),
        "bins": {
            "[0.00,0.50)": sum(value < 0.50 for value in values),
            "[0.50,0.75)": sum(0.50 <= value < 0.75 for value in values),
            "[0.75,0.90)": sum(0.75 <= value < 0.90 for value in values),
            "[0.90,1.00]": sum(value >= 0.90 for value in values),
        },
    }


def _spot_check_ids(
    rows: list[Mapping[str, Any]], minimum_per_partition_type: int
) -> tuple[set[str], dict[str, list[str]]]:
    """Select all disagreements plus low-confidence coverage without changing acceptance."""
    selected: set[str] = set()
    reasons: dict[str, list[str]] = defaultdict(list)
    grouped: dict[tuple[str, str], list[Mapping[str, Any]]] = defaultdict(list)
    for row in rows:
        candidate_id = str(row["candidate_id"])
        source_group = str(row.get("partition", row["dataset"]))
        grouped[(source_group, str(row["error_type"]))].append(row)
        if not row["semantic_accepted"]:
            selected.add(candidate_id)
            reasons[candidate_id].append("validator_disagreement")
    for group_rows in grouped.values():
        already = sum(str(row["candidate_id"]) in selected for row in group_rows)
        needed = max(minimum_per_partition_type - already, 0)
        unselected = [
            row for row in group_rows if str(row["candidate_id"]) not in selected
        ]
        unselected.sort(
            key=lambda row: (float(row["validator_confidence"]), str(row["candidate_id"]))
        )
        for row in unselected[:needed]:
            candidate_id = str(row["candidate_id"])
            selected.add(candidate_id)
            reasons[candidate_id].append("stratum_lowest_confidence_spot_check")
    return selected, dict(reasons)


def process_validation(
    results_path: Path,
    audit_path: Path,
    generation_summary_path: Path,
    *,
    minimum_spot_checks_per_partition_type: int = 5,
    config_path: Path | None = None,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    config = json.loads(config_path.read_text()) if config_path is not None else None
    result_rows = [json.loads(line) for line in results_path.read_text().splitlines() if line]
    audit_rows = [json.loads(line) for line in audit_path.read_text().splitlines() if line]
    latest = _latest(result_rows)
    audit = {str(row["candidate_id"]): row for row in audit_rows}
    if len(audit) != len(audit_rows):
        raise ValueError("validation audit contains duplicate candidate IDs")
    if set(latest) != set(audit):
        missing = sorted(set(audit) - set(latest))
        extra = sorted(set(latest) - set(audit))
        raise ValueError(f"validation coverage mismatch: missing={missing[:5]}, extra={extra[:5]}")
    unresolved = sorted(
        custom_id for custom_id, row in latest.items() if row.get("status") != "completed"
    )
    if unresolved:
        raise ValueError(f"validation contains unresolved request errors: {unresolved[:5]}")

    processed: list[dict[str, Any]] = []
    rejection_counts: Counter[str] = Counter()
    usage: Counter[str] = Counter()
    validation_cost = 0.0
    for custom_id in sorted(audit):
        source = audit[custom_id]
        result = latest[custom_id]
        parsed = result["parsed"]
        reasons = validation_rejections(
            requested_type=str(source["error_type"]),
            relation_valid=bool(parsed["relation_valid"]),
            direction_valid=bool(parsed["direction_valid"]),
            predicted_type=str(parsed["predicted_type"]),
        )
        rejection_counts.update(reasons)
        processed.append(
            {
                **source,
                "validator_model": result.get("model"),
                "validator_response_id": result.get("response_id"),
                "validator_store": result.get("store"),
                "validator_relation_valid": parsed["relation_valid"],
                "validator_direction_valid": parsed["direction_valid"],
                "validator_predicted_type": parsed["predicted_type"],
                "validator_confidence": parsed["confidence"],
                "validator_explanation": parsed["explanation"],
                "semantic_accepted": not reasons,
                "semantic_rejection_reasons": list(reasons),
            }
        )
        result_usage = result.get("usage") or {}
        usage["input_tokens"] += int(result_usage.get("input_tokens", 0))
        usage["output_tokens"] += int(result_usage.get("output_tokens", 0))
        input_details = result_usage.get("input_tokens_details") or {}
        output_details = result_usage.get("output_tokens_details") or {}
        usage["cached_tokens"] += int(input_details.get("cached_tokens", 0))
        usage["cache_write_tokens"] += int(input_details.get("cache_write_tokens", 0))
        usage["reasoning_tokens"] += int(output_details.get("reasoning_tokens", 0))
        validation_cost += (
            usage_cost(result_usage, config["semantic_validation"])
            if config is not None
            else float(result.get("conservative_cost_usd", 0))
        )

    spot_check_ids, spot_check_reasons = _spot_check_ids(
        processed, minimum_spot_checks_per_partition_type
    )
    for row in processed:
        candidate_id = str(row["candidate_id"])
        row["human_spot_check_required"] = candidate_id in spot_check_ids
        row["human_spot_check_reasons"] = spot_check_reasons.get(candidate_id, [])

    accepted = [row for row in processed if row["semantic_accepted"]]
    rejected = [row for row in processed if not row["semantic_accepted"]]
    strata = Counter(
        (
            str(row["dataset"]),
            str(row.get("partition", row["dataset"])),
            str(row["error_type"]),
            str(row["scope"]),
            str(row["role"]),
            "accepted" if row["semantic_accepted"] else "rejected",
        )
        for row in processed
    )
    by_cell: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in processed:
        cell_id = row.get("generator_custom_id", row.get("custom_id", row["candidate_id"]))
        by_cell[str(cell_id)].append(row)
    cell_strata: Counter[tuple[str, str, str, str]] = Counter()
    for rows in by_cell.values():
        source = rows[0]
        decision = (
            "has_semantically_accepted_pair"
            if any(row["semantic_accepted"] for row in rows)
            else "no_semantically_accepted_pair"
        )
        cell_strata[
            (
                str(source["dataset"]),
                str(source["error_type"]),
                str(source["scope"]),
                decision,
            )
        ] += 1
    generation_cost = float(
        json.loads(generation_summary_path.read_text())["conservative_generation_cost_usd"]
    )
    summary = {
        "schema_version": 1,
        "status": "independent_semantic_validation_complete",
        "validation_rule": (
            "relation_valid AND direction_valid AND predicted_type_equals_requested_type"
        ),
        "confidence_used_as_acceptance_threshold": False,
        "candidates_validated": len(processed),
        "semantically_accepted_pairs": len(accepted),
        "semantically_rejected_pairs": len(rejected),
        "semantic_acceptance_rate": len(accepted) / len(processed) if processed else 0.0,
        "cell_yield": {
            "cells_validated": len(by_cell),
            "cells_with_semantically_accepted_pair": sum(
                count
                for key, count in cell_strata.items()
                if key[3].startswith("has_")
            ),
            "cells_without_semantically_accepted_pair": sum(
                count
                for key, count in cell_strata.items()
                if key[3].startswith("no_")
            ),
            "strata": [
                {
                    "dataset": key[0],
                    "error_type": key[1],
                    "scope": key[2],
                    "decision": key[3],
                    "cells": count,
                }
                for key, count in sorted(cell_strata.items())
            ],
        },
        "rejection_reasons": dict(sorted(rejection_counts.items())),
        "confidence": {
            "all": _confidence_summary(
                [float(row["validator_confidence"]) for row in processed]
            ),
            "accepted": _confidence_summary(
                [float(row["validator_confidence"]) for row in accepted]
            ),
            "rejected": _confidence_summary(
                [float(row["validator_confidence"]) for row in rejected]
            ),
        },
        "usage": dict(usage),
        "conservative_validation_cost_usd": validation_cost,
        "conservative_generation_cost_usd": generation_cost,
        "conservative_cumulative_cost_usd": generation_cost + validation_cost,
        "human_spot_check": {
            "required": True,
            "minimum_per_partition_type": minimum_spot_checks_per_partition_type,
            "selected_candidates": len(spot_check_ids),
            "includes_all_validator_disagreements": all(
                str(row["candidate_id"]) in spot_check_ids for row in rejected
            ),
            "selection_does_not_change_automatic_acceptance": True,
        },
        "strata": [
            {
                "dataset": key[0],
                "partition": key[1],
                "error_type": key[2],
                "scope": key[3],
                "role": key[4],
                "decision": key[5],
                "count": count,
            }
            for key, count in sorted(strata.items())
        ],
    }
    return processed, summary


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--results", type=Path, required=True)
    parser.add_argument("--audit", type=Path, required=True)
    parser.add_argument("--generation-summary", type=Path, required=True)
    parser.add_argument("--config", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--summary", type=Path, required=True)
    parser.add_argument("--minimum-spot-checks", type=int, default=5)
    arguments = parser.parse_args()
    rows, summary = process_validation(
        arguments.results,
        arguments.audit,
        arguments.generation_summary,
        minimum_spot_checks_per_partition_type=arguments.minimum_spot_checks,
        config_path=arguments.config,
    )
    arguments.output.parent.mkdir(parents=True, exist_ok=True)
    arguments.output.write_text(
        "".join(
            json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n"
            for row in rows
        )
    )
    arguments.summary.parent.mkdir(parents=True, exist_ok=True)
    arguments.summary.write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n")
    print(json.dumps(summary, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()

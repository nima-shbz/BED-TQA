"""Join four-rung context screens and summarize semantic difficulty diagnostics."""

from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Iterable, Mapping

from .semantic_ledger import DifficultyStratum
from .semantic_costs import usage_cost
from .semantic_screening import CONTEXT_MODES


def _latest(rows: Iterable[Mapping[str, Any]]) -> dict[str, Mapping[str, Any]]:
    latest: dict[str, Mapping[str, Any]] = {}
    for row in rows:
        latest[str(row["custom_id"])] = row
    return latest


def is_resolved(screen: Mapping[str, Any]) -> bool:
    return bool(screen["identifies_relation"] and screen["identifies_erroneous_direction"])


def difficulty_stratum(screens: Mapping[str, Mapping[str, Any]]) -> str:
    data = screens["data_only"]
    full = screens["plan_columns_literals"]
    if is_resolved(data) and is_resolved(full):
        return DifficultyStratum.EASY_CONTEXT_INDEPENDENT.value
    if not data["identifies_erroneous_direction"] and is_resolved(full):
        return DifficultyStratum.HARD_CONTEXT_RESOLVABLE.value
    return DifficultyStratum.UNRESOLVED_OR_INVALID.value


def _screen_result(result: Mapping[str, Any], mode: str) -> dict[str, Any]:
    parsed = result["parsed"]
    return {
        "mode": mode,
        "identifies_relation": parsed["identifies_relation"],
        "identifies_erroneous_direction": parsed["identifies_erroneous_direction"],
        "resolved": is_resolved(parsed),
        "confidence": parsed["confidence"],
        "rationale": parsed["rationale"],
        "model_id": result["model"],
        "response_id": result["response_id"],
        "store": result["store"],
        "prompt_version": "semantic_difficulty_screen_v1",
    }


def process_screens(
    results_path: Path,
    audit_path: Path,
    candidates_path: Path,
    validation_summary_path: Path,
    config_path: Path | None = None,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    config = json.loads(config_path.read_text()) if config_path is not None else None
    result_rows = [json.loads(line) for line in results_path.read_text().splitlines() if line]
    audit_rows = [json.loads(line) for line in audit_path.read_text().splitlines() if line]
    candidate_rows = [
        json.loads(line) for line in candidates_path.read_text().splitlines() if line
    ]
    latest = _latest(result_rows)
    audit = {str(row["custom_id"]): row for row in audit_rows}
    if set(latest) != set(audit):
        raise ValueError("screen result coverage differs from the audited request set")
    unresolved_requests = sorted(
        custom_id for custom_id, row in latest.items() if row.get("status") != "completed"
    )
    if unresolved_requests:
        raise ValueError(f"screening contains unresolved requests: {unresolved_requests[:5]}")
    if any(row.get("store") is not False for row in latest.values()):
        raise ValueError("every screen response must record store=false")

    accepted_candidates = {
        str(row["candidate_id"]): row for row in candidate_rows if row["semantic_accepted"]
    }
    screens_by_candidate: dict[str, dict[str, dict[str, Any]]] = defaultdict(dict)
    usage: Counter[str] = Counter()
    screening_cost = 0.0
    for custom_id, source in audit.items():
        candidate_id = str(source["candidate_id"])
        mode = str(source["context_mode"])
        screens_by_candidate[candidate_id][mode] = _screen_result(latest[custom_id], mode)
        result_usage = latest[custom_id].get("usage") or {}
        input_details = result_usage.get("input_tokens_details") or {}
        output_details = result_usage.get("output_tokens_details") or {}
        usage["input_tokens"] += int(result_usage.get("input_tokens", 0))
        usage["output_tokens"] += int(result_usage.get("output_tokens", 0))
        usage["cached_tokens"] += int(input_details.get("cached_tokens", 0))
        usage["cache_write_tokens"] += int(input_details.get("cache_write_tokens", 0))
        usage["reasoning_tokens"] += int(output_details.get("reasoning_tokens", 0))
        screening_cost += (
            usage_cost(result_usage, config["difficulty_screening"])
            if config is not None
            else float(latest[custom_id].get("conservative_cost_usd", 0))
        )
    if set(screens_by_candidate) != set(accepted_candidates):
        raise ValueError("screened candidates differ from semantically accepted candidates")

    processed: list[dict[str, Any]] = []
    for candidate_id in sorted(accepted_candidates):
        by_mode = screens_by_candidate[candidate_id]
        if set(by_mode) != set(CONTEXT_MODES):
            raise ValueError(f"candidate {candidate_id} lacks a complete four-rung ladder")
        ordered = [by_mode[mode] for mode in CONTEXT_MODES]
        pattern = "->".join("1" if screen["resolved"] else "0" for screen in ordered)
        nonmonotonic = any(
            ordered[index]["resolved"] and not ordered[index + 1]["resolved"]
            for index in range(len(ordered) - 1)
        )
        stratum = difficulty_stratum(by_mode)
        processed.append(
            {
                **accepted_candidates[candidate_id],
                "screens": ordered,
                "resolution_pattern": pattern,
                "difficulty_stratum": stratum,
                "screen_nonmonotonic": nonmonotonic,
                "screen_human_review_required": (
                    nonmonotonic
                    or stratum == DifficultyStratum.HARD_CONTEXT_RESOLVABLE.value
                ),
                "difficulty_used_for_primary_selection": False,
            }
        )

    mode_counts: dict[str, Counter[str]] = {mode: Counter() for mode in CONTEXT_MODES}
    strata: Counter[str] = Counter()
    patterns: Counter[str] = Counter()
    detailed_strata: Counter[tuple[str, ...]] = Counter()
    for row in processed:
        strata[row["difficulty_stratum"]] += 1
        patterns[row["resolution_pattern"]] += 1
        for screen in row["screens"]:
            mode = screen["mode"]
            mode_counts[mode]["relation"] += int(screen["identifies_relation"])
            mode_counts[mode]["direction"] += int(screen["identifies_erroneous_direction"])
            mode_counts[mode]["resolved"] += int(screen["resolved"])
        detailed_strata[
            (
                str(row["dataset"]),
                str(row["partition"]),
                str(row["error_type"]),
                str(row["scope"]),
                str(row["role"]),
                str(row["difficulty_stratum"]),
            )
        ] += 1
    prior_spend = float(
        json.loads(validation_summary_path.read_text())["conservative_cumulative_cost_usd"]
    )
    summary = {
        "schema_version": 1,
        "status": "four_rung_context_screen_complete",
        "screened_candidate_pairs": len(processed),
        "requests_completed": len(latest),
        "primary_selection_uses_screen_results": False,
        "difficulty_strata": dict(sorted(strata.items())),
        "resolution_patterns": dict(sorted(patterns.items())),
        "nonmonotonic_candidates": sum(row["screen_nonmonotonic"] for row in processed),
        "context_lift_candidates": sum(
            row["difficulty_stratum"]
            == DifficultyStratum.HARD_CONTEXT_RESOLVABLE.value
            for row in processed
        ),
        "mode_summary": [
            {
                "mode": mode,
                "candidates": len(processed),
                "identifies_relation": mode_counts[mode]["relation"],
                "identifies_erroneous_direction": mode_counts[mode]["direction"],
                "resolved": mode_counts[mode]["resolved"],
                "resolved_rate": (
                    mode_counts[mode]["resolved"] / len(processed) if processed else 0.0
                ),
            }
            for mode in CONTEXT_MODES
        ],
        "usage": dict(usage),
        "conservative_screening_cost_usd": screening_cost,
        "conservative_prior_cost_usd": prior_spend,
        "conservative_cumulative_cost_usd": prior_spend + screening_cost,
        "strata": [
            {
                "dataset": key[0],
                "partition": key[1],
                "error_type": key[2],
                "scope": key[3],
                "role": key[4],
                "difficulty_stratum": key[5],
                "count": count,
            }
            for key, count in sorted(detailed_strata.items())
        ],
    }
    return processed, summary


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--results", type=Path, required=True)
    parser.add_argument("--audit", type=Path, required=True)
    parser.add_argument("--candidates", type=Path, required=True)
    parser.add_argument("--validation-summary", type=Path, required=True)
    parser.add_argument("--config", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--summary", type=Path, required=True)
    arguments = parser.parse_args()
    rows, summary = process_screens(
        arguments.results,
        arguments.audit,
        arguments.candidates,
        arguments.validation_summary,
        arguments.config,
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

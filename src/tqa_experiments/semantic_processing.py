"""Deterministic post-processing of generated semantic candidates."""

from __future__ import annotations

import argparse
import json
import re
from collections import Counter
from collections.abc import Iterable, Mapping
from pathlib import Path
from typing import Any

from .entries import entry_id, iter_tables
from .semantic_costs import usage_cost
from .taxonomy import ErrorType


def normalize(value: str) -> str:
    return re.sub(r"\s+", " ", value.strip().casefold())


def mechanical_rejections(
    *,
    clean_value: str,
    candidate_value: str,
    requested_type: str,
    proposed_type: str,
    existing_values: set[str],
    sibling_candidates: Iterable[str] = (),
) -> tuple[str, ...]:
    reasons: list[str] = []
    clean = normalize(clean_value)
    candidate = normalize(candidate_value)
    if not candidate:
        reasons.append("empty_candidate")
    if candidate == clean:
        reasons.append("unchanged_after_normalization")
    if candidate in existing_values:
        reasons.append("collision_with_clean_column")
    if proposed_type != requested_type:
        reasons.append("proposed_type_mismatch")
    if sum(normalize(value) == candidate for value in sibling_candidates) > 1:
        reasons.append("duplicate_within_request")
    ratio = len(candidate_value.strip()) / max(len(clean_value.strip()), 1)
    if requested_type == ErrorType.ABBREVIATED_REPRESENTATION.value:
        if ratio >= 0.75:
            reasons.append("abbreviation_not_meaningfully_shorter")
    elif requested_type == ErrorType.SYNONYMOUS_REPRESENTATION.value:
        if ratio < 0.75:
            reasons.append("synonym_is_abbreviation_like")
    else:
        reasons.append("unsupported_requested_type")
    return tuple(sorted(set(reasons)))


def _load_entries(path: Path) -> dict[str, Mapping[str, Any]]:
    return {entry_id(row): row for row in json.loads(path.read_text())}


def _column_values(entry: Mapping[str, Any], table_name: str, column_name: str) -> set[str]:
    for name, table in iter_tables(dict(entry)):
        if name != table_name:
            continue
        columns = [str(column) for column in table["table_columns"]]
        index = columns.index(column_name)
        return {normalize(str(row[index])) for row in table["table_content"]}
    raise KeyError(f"table {table_name!r} not found")


def process_generation(
    results_path: Path,
    audit_path: Path,
    root: Path,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    config = json.loads((root / "configs/benchmark/semantic_calibration.json").read_text())
    result_rows = [json.loads(line) for line in results_path.read_text().splitlines() if line]
    latest = {str(row["custom_id"]): row for row in result_rows}
    audit_rows = [json.loads(line) for line in audit_path.read_text().splitlines() if line]
    audit = {str(row["custom_id"]): row for row in audit_rows}
    if set(latest) != set(audit):
        raise ValueError("direct generation results do not cover the audited request set")
    if any(row.get("status") != "completed" for row in latest.values()):
        raise ValueError("generation contains unresolved request errors")
    entries_by_source: dict[str, dict[str, Mapping[str, Any]]] = {}
    processed: list[dict[str, Any]] = []
    rejection_counts: Counter[str] = Counter()
    usage: Counter[str] = Counter()
    cost = 0.0
    for custom_id in sorted(audit):
        source = audit[custom_id]
        result = latest[custom_id]
        source_path = str(source["source_path"])
        if source_path not in entries_by_source:
            entries_by_source[source_path] = _load_entries(root / source_path)
        entry = entries_by_source[source_path][str(source["entry_id"])]
        existing = _column_values(entry, str(source["table"]), str(source["column"]))
        candidates = result["parsed"]["candidates"]
        sibling_values = [str(candidate["candidate_value"]) for candidate in candidates]
        for index, candidate in enumerate(candidates):
            reasons = mechanical_rejections(
                clean_value=str(source["clean_value"]),
                candidate_value=str(candidate["candidate_value"]),
                requested_type=str(source["error_type"]),
                proposed_type=str(candidate["proposed_type"]),
                existing_values=existing,
                sibling_candidates=sibling_values,
            )
            rejection_counts.update(reasons)
            processed.append(
                {
                    **source,
                    "candidate_id": f"{custom_id}-c{index + 1}",
                    "generator_custom_id": custom_id,
                    "candidate_index": index,
                    "candidate_value": candidate["candidate_value"],
                    "generator_proposed_type": candidate["proposed_type"],
                    "generator_confidence": candidate["confidence"],
                    "generator_relation_explanation": candidate["relation_explanation"],
                    "generator_ambiguity": candidate["ambiguity"],
                    "mechanically_accepted": not reasons,
                    "mechanical_rejection_reasons": list(reasons),
                }
            )
        result_usage = result.get("usage") or {}
        usage["input_tokens"] += int(result_usage.get("input_tokens", 0))
        usage["output_tokens"] += int(result_usage.get("output_tokens", 0))
        usage["reasoning_tokens"] += int(
            (result_usage.get("output_tokens_details") or {}).get("reasoning_tokens", 0)
        )
        cost += usage_cost(result_usage, config["generation"])
    accepted = [row for row in processed if row["mechanically_accepted"]]
    strata = Counter(
        (
            row["partition"],
            row["error_type"],
            row["scope"],
            "accepted" if row["mechanically_accepted"] else "rejected",
        )
        for row in processed
    )
    summary = {
        "schema_version": 1,
        "status": "generation_complete_mechanical_audit_complete",
        "requests": len(latest),
        "proposed_pairs": len(processed),
        "mechanically_accepted_pairs": len(accepted),
        "mechanically_rejected_pairs": len(processed) - len(accepted),
        "rejection_reasons": dict(sorted(rejection_counts.items())),
        "usage": dict(usage),
        "conservative_generation_cost_usd": cost,
        "strata": [
            {
                "partition": key[0],
                "error_type": key[1],
                "scope": key[2],
                "decision": key[3],
                "count": value,
            }
            for key, value in sorted(strata.items())
        ],
    }
    return processed, summary


def process_materialized_generation(
    results_path: Path,
    audit_path: Path,
    requests_path: Path,
    pricing: Mapping[str, Any],
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Mechanically audit generation that was built from materialized inputs."""
    result_rows = [
        json.loads(line) for line in results_path.read_text().splitlines() if line
    ]
    latest = {str(row["custom_id"]): row for row in result_rows}
    audit_rows = [
        json.loads(line) for line in audit_path.read_text().splitlines() if line
    ]
    audits = {str(row["custom_id"]): row for row in audit_rows}
    request_rows = [
        json.loads(line) for line in requests_path.read_text().splitlines() if line
    ]
    requests = {str(row["custom_id"]): row for row in request_rows}
    if set(latest) != set(audits) or set(audits) != set(requests):
        raise ValueError("generation results, request audit, and requests must match")
    if any(row.get("status") != "completed" for row in latest.values()):
        raise ValueError("generation contains unresolved request errors")

    processed: list[dict[str, Any]] = []
    rejection_counts: Counter[str] = Counter()
    usage: Counter[str] = Counter()
    cost = 0.0
    for custom_id in sorted(audits):
        source = audits[custom_id]
        result = latest[custom_id]
        request = requests[custom_id]
        user_messages = [
            message
            for message in request["body"]["input"]
            if message.get("role") == "user"
        ]
        if len(user_messages) != 1:
            raise ValueError("generation request must contain one user payload")
        generator_payload = json.loads(user_messages[0]["content"])
        if normalize(str(generator_payload["clean_value"])) != normalize(
            str(source["clean_value"])
        ):
            raise ValueError("request clean value differs from request audit")
        existing = {
            normalize(str(value))
            for value in generator_payload["existing_column_values"]
        }
        candidates = result["parsed"]["candidates"]
        sibling_values = [str(candidate["candidate_value"]) for candidate in candidates]
        for index, candidate in enumerate(candidates):
            reasons = mechanical_rejections(
                clean_value=str(source["clean_value"]),
                candidate_value=str(candidate["candidate_value"]),
                requested_type=str(source["error_type"]),
                proposed_type=str(candidate["proposed_type"]),
                existing_values=existing,
                sibling_candidates=sibling_values,
            )
            rejection_counts.update(reasons)
            processed.append(
                {
                    **source,
                    "candidate_id": f"{custom_id}-c{index + 1}",
                    "generator_custom_id": custom_id,
                    "candidate_index": index,
                    "candidate_value": candidate["candidate_value"],
                    "generator_proposed_type": candidate["proposed_type"],
                    "generator_confidence": candidate["confidence"],
                    "generator_relation_explanation": candidate[
                        "relation_explanation"
                    ],
                    "generator_ambiguity": candidate["ambiguity"],
                    "mechanically_accepted": not reasons,
                    "mechanical_rejection_reasons": list(reasons),
                }
            )
        result_usage = result.get("usage") or {}
        usage["input_tokens"] += int(result_usage.get("input_tokens", 0))
        usage["output_tokens"] += int(result_usage.get("output_tokens", 0))
        usage["reasoning_tokens"] += int(
            (result_usage.get("output_tokens_details") or {}).get(
                "reasoning_tokens", 0
            )
        )
        cost += usage_cost(result_usage, pricing)

    accepted = [row for row in processed if row["mechanically_accepted"]]
    strata = Counter(
        (
            row["dataset"],
            row["error_type"],
            row["scope"],
            "accepted" if row["mechanically_accepted"] else "rejected",
        )
        for row in processed
    )
    summary = {
        "schema_version": 2,
        "status": "generation_complete_mechanical_audit_complete",
        "api_calls_in_processing": 0,
        "requests": len(latest),
        "proposed_pairs": len(processed),
        "mechanically_accepted_pairs": len(accepted),
        "mechanically_rejected_pairs": len(processed) - len(accepted),
        "rejection_reasons": dict(sorted(rejection_counts.items())),
        "usage": dict(usage),
        "conservative_generation_cost_usd": cost,
        "strata": [
            {
                "dataset": key[0],
                "error_type": key[1],
                "scope": key[2],
                "decision": key[3],
                "count": value,
            }
            for key, value in sorted(strata.items())
        ],
    }
    return processed, summary


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--results", type=Path, required=True)
    parser.add_argument("--audit", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--summary", type=Path, required=True)
    arguments = parser.parse_args()
    root = Path.cwd()
    rows, summary = process_generation(arguments.results, arguments.audit, root)
    arguments.output.parent.mkdir(parents=True, exist_ok=True)
    arguments.output.write_text(
        "".join(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n" for row in rows)
    )
    arguments.summary.parent.mkdir(parents=True, exist_ok=True)
    arguments.summary.write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n")
    print(json.dumps(summary, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()

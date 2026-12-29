"""Build the deterministic human-review queue for semantic calibration.

The queue keeps human labels empty and separates them from model judgments.  It is a
development artifact only: producing it cannot freeze a semantic ledger.
"""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path
from typing import Any, Iterable, Mapping


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text().splitlines() if line]


def _request_user_payload(row: Mapping[str, Any]) -> dict[str, Any]:
    inputs = row["body"]["input"]
    user_messages = [message for message in inputs if message.get("role") == "user"]
    if len(user_messages) != 1:
        raise ValueError(f"expected one user message in request {row['custom_id']}")
    return json.loads(user_messages[0]["content"])


def _index_unique(
    rows: Iterable[Mapping[str, Any]], key: str
) -> dict[str, Mapping[str, Any]]:
    indexed: dict[str, Mapping[str, Any]] = {}
    for row in rows:
        value = str(row[key])
        if value in indexed:
            raise ValueError(f"duplicate {key}: {value}")
        indexed[value] = row
    return indexed


def prepare_review_queue(
    validated_rows: list[Mapping[str, Any]],
    screened_rows: list[Mapping[str, Any]],
    validation_request_rows: list[Mapping[str, Any]],
    screening_request_rows: list[Mapping[str, Any]],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, Any]]:
    """Return blind review rows, machine-evidence rows, and a queue summary."""
    screened = _index_unique(screened_rows, "candidate_id")
    validation_requests = _index_unique(validation_request_rows, "custom_id")
    full_context_requests: dict[str, Mapping[str, Any]] = {}
    for request in screening_request_rows:
        custom_id = str(request["custom_id"])
        if custom_id.endswith("-screen-plan_columns_literals"):
            candidate_id = custom_id.removesuffix("-screen-plan_columns_literals")
            if candidate_id in full_context_requests:
                raise ValueError(f"duplicate full-context request for {candidate_id}")
            full_context_requests[candidate_id] = request

    queue: list[dict[str, Any]] = []
    evidence: list[dict[str, Any]] = []
    for validated in validated_rows:
        candidate_id = str(validated["candidate_id"])
        screen = screened.get(candidate_id)
        validation_flag = bool(validated["human_spot_check_required"])
        screen_flag = bool(screen and screen["screen_human_review_required"])
        if not (validation_flag or screen_flag):
            continue

        request = validation_requests.get(candidate_id)
        if request is None:
            raise ValueError(f"missing validation request for {candidate_id}")
        validation_payload = _request_user_payload(request)
        full_payload: dict[str, Any] = {}
        if screen_flag:
            full_request = full_context_requests.get(candidate_id)
            if full_request is None:
                raise ValueError(f"missing full-context request for {candidate_id}")
            full_payload = _request_user_payload(full_request)

        review_sources = []
        if validation_flag:
            review_sources.append("independent_validation")
        if screen_flag:
            review_sources.append("context_screen")
        review_reasons = list(validated.get("human_spot_check_reasons", []))
        if screen_flag:
            if screen["screen_nonmonotonic"]:
                review_reasons.append("screen_nonmonotonic")
            if screen["difficulty_stratum"] == "hard_context_resolvable":
                review_reasons.append("screen_context_lift")

        common = {
            "candidate_id": candidate_id,
            "review_sources": review_sources,
            "review_reasons": sorted(set(review_reasons)),
            "dataset": validated["dataset"],
            "partition": validated["partition"],
            "entry_id": validated["entry_id"],
            "table": validated["table"],
            "column": validated["column"],
            "row": validated["row"],
            "scope": validated["scope"],
            "role": validated["role"],
            "requested_error_type": validated["error_type"],
            "clean_value": validated["clean_value"],
            "candidate_value": validated["candidate_value"],
            "existing_column_values": validation_payload.get("existing_column_values", []),
            "schema_description": validation_payload.get("schema_description", {}),
            "question": full_payload.get("question"),
            "referenced_columns_and_roles": full_payload.get(
                "referenced_columns_and_roles", []
            ),
            "permitted_plan_literals": full_payload.get("permitted_plan_literals", []),
            "corrupted_row_context": full_payload.get("corrupted_row_context", {}),
        }
        queue.append(
            {
                **common,
                "review_status": "pending",
                "human_relation_judgment": "",
                "human_direction_judgment": "",
                "human_type_judgment": "",
                "human_context_mapping_judgment": "",
                "human_primary_ledger_judgment": "",
                "human_e5_judgment": "",
                "reviewer": "",
                "reviewed_at": "",
                "human_notes": "",
            }
        )
        evidence.append(
            {
                "candidate_id": candidate_id,
                "review_sources": review_sources,
                "validator_relation_valid": validated["validator_relation_valid"],
                "validator_direction_valid": validated["validator_direction_valid"],
                "validator_predicted_type": validated["validator_predicted_type"],
                "validator_confidence": validated["validator_confidence"],
                "validator_explanation": validated["validator_explanation"],
                "automatic_semantic_accepted": validated["semantic_accepted"],
                "automatic_rejection_reasons": validated["semantic_rejection_reasons"],
                "difficulty_stratum": screen.get("difficulty_stratum") if screen else None,
                "resolution_pattern": screen.get("resolution_pattern") if screen else None,
                "screen_nonmonotonic": screen.get("screen_nonmonotonic") if screen else None,
                "screens": screen.get("screens", []) if screen else [],
            }
        )

    queue.sort(key=lambda row: str(row["candidate_id"]))
    evidence.sort(key=lambda row: str(row["candidate_id"]))
    source_counts = Counter(source for row in queue for source in row["review_sources"])
    reason_counts = Counter(reason for row in queue for reason in row["review_reasons"])
    summary = {
        "schema_version": 1,
        "status": "human_review_pending",
        "ledger_frozen": False,
        "queue_candidates": len(queue),
        "review_source_counts": dict(sorted(source_counts.items())),
        "review_reason_counts": dict(sorted(reason_counts.items())),
        "review_rows_with_question_context": sum(bool(row["question"]) for row in queue),
        "human_labels_initialized_blank": all(
            not row[key]
            for row in queue
            for key in (
                "human_relation_judgment",
                "human_direction_judgment",
                "human_type_judgment",
                "human_context_mapping_judgment",
                "human_primary_ledger_judgment",
                "human_e5_judgment",
                "reviewer",
                "reviewed_at",
                "human_notes",
            )
        ),
        "machine_evidence_separated": True,
        "primary_selection_uses_screen_results": False,
    }
    return queue, evidence, summary


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--validated", type=Path, required=True)
    parser.add_argument("--screened", type=Path, required=True)
    parser.add_argument("--validation-requests", type=Path, required=True)
    parser.add_argument("--screening-requests", type=Path, required=True)
    parser.add_argument("--queue", type=Path, required=True)
    parser.add_argument("--evidence", type=Path, required=True)
    parser.add_argument("--summary", type=Path, required=True)
    arguments = parser.parse_args()
    queue, evidence, summary = prepare_review_queue(
        _read_jsonl(arguments.validated),
        _read_jsonl(arguments.screened),
        _read_jsonl(arguments.validation_requests),
        _read_jsonl(arguments.screening_requests),
    )
    arguments.queue.parent.mkdir(parents=True, exist_ok=True)
    arguments.queue.write_text(
        "".join(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n" for row in queue)
    )
    arguments.evidence.parent.mkdir(parents=True, exist_ok=True)
    arguments.evidence.write_text(
        "".join(
            json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n"
            for row in evidence
        )
    )
    arguments.summary.parent.mkdir(parents=True, exist_ok=True)
    arguments.summary.write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n")
    print(json.dumps(summary, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()

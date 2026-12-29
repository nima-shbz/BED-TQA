"""Conservative AI-assisted pre-adjudication of a frozen review queue.

This file records a review proposal, not a human label and not a ledger-freeze rule.
Ordinals are safe only because the source queue hash is pinned and checked first.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Iterable, Mapping


QUEUE_SHA256 = "0c8ac03a5783f0ddfde8ee4e6a2d70258d091dd0043ee47b595222f3861030a0"

# Clear equivalence and the requested transformation class.
VALID_ORDINALS = {
    1, 7, 8, 9, 10, 11, 12, 16, 17, 18, 19, 20, 24, 29, 30, 36, 37, 38,
    40, 41, 42, 43, 44, 45, 49, 50, 51, 52, 60, 76, 77, 82, 83, 84, 89,
    101, 105, 107, 108, 110, 111, 112, 115, 116, 117, 118, 119, 120, 125,
    126, 128, 129, 130, 134, 135, 136, 144, 145, 161, 163, 168, 178, 179,
    181, 189, 190, 191, 192, 193, 194, 195, 196, 200, 201, 205, 206, 207,
}

# The relation is plausible/valid, but the change is a format, code expansion, symbol,
# or other representation class rather than the requested synonym/abbreviation class.
TYPE_MISMATCH_ORDINALS = {
    2, 5, 31, 32, 33, 34, 35, 62, 63, 64, 69, 73, 74, 75, 78, 91, 92,
    93, 96, 97, 122, 131, 132, 133, 138, 139, 141, 142, 143, 154, 155,
    156, 165, 166, 169, 170, 180, 197, 198, 199, 208, 209, 210,
}

# Domain knowledge, local conventions, or entity identity are needed to decide safely.
UNSURE_ORDINALS = {
    6, 13, 14, 15, 21, 22, 23, 25, 26, 27, 28, 39, 46, 48, 54, 55,
    56, 61, 65, 66, 67, 68, 85, 86, 87, 88, 90, 94, 95, 102, 103, 106,
    109, 113, 121, 123, 137, 146, 147, 148, 151, 152, 153, 158, 159,
    171, 172, 176, 177, 182, 183, 184, 185, 186, 187, 188,
}

CONTEXT_COHERENT_IDS = {
    "semgen-v1-0024-c1",
    "semgen-v1-0024-c2",
    "semgen-v1-0072-c1",
    "semgen-v1-0084-c1",
    "semgen-v1-0121-c1",
    "semgen-v1-0121-c2",
    "semgen-v1-0121-c3",
    "semgen-v1-0126-c1",
    "semgen-v1-0126-c2",
    "semgen-v1-0127-c1",
    "semgen-v1-0129-c1",
    "semgen-v1-0129-c2",
    "semgen-v1-0129-c3",
    "semgen-v1-0135-c1",
    "semgen-v1-0135-c3",
    "semgen-v1-0145-c1",
    "semgen-v1-0171-c1",
}

CONTEXT_UNSURE_IDS = {
    "semgen-v1-0024-c3",
    "semgen-v1-0043-c1",
    "semgen-v1-0043-c2",
    "semgen-v1-0043-c3",
    "semgen-v1-0047-c3",
    "semgen-v1-0110-c1",
    "semgen-v1-0110-c2",
}


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text().splitlines() if line]


def _classification(ordinal: int) -> tuple[str, str, str, str, str]:
    if ordinal in VALID_ORDINALS:
        return (
            "Valid",
            "Valid",
            "requested",
            "Eligible",
            "clear_equivalence_and_requested_type",
        )
    if ordinal in TYPE_MISMATCH_ORDINALS:
        return (
            "Valid",
            "Valid",
            "Neither",
            "Exclude",
            "relation_plausible_but_wrong_error_class",
        )
    if ordinal in UNSURE_ORDINALS:
        return (
            "Unsure",
            "Unsure",
            "Unsure",
            "Hold",
            "domain_or_context_specific_confirmation_needed",
        )
    return (
        "Invalid",
        "Invalid",
        "Neither",
        "Exclude",
        "not_reliably_equivalent_or_not_a_meaningful_representation",
    )


def adjudicate(
    queue: list[Mapping[str, Any]], evidence: list[Mapping[str, Any]]
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, Any]]:
    if len(queue) != 210:
        raise ValueError(f"expected the pinned 210-row review queue, got {len(queue)}")
    evidence_by_id = {str(row["candidate_id"]): row for row in evidence}
    if len(evidence_by_id) != len(evidence):
        raise ValueError("duplicate candidate ID in machine evidence")

    decisions: list[dict[str, Any]] = []
    for ordinal, source in enumerate(queue, 1):
        candidate_id = str(source["candidate_id"])
        relation, direction, type_judgment, primary, rationale = _classification(ordinal)
        if type_judgment == "requested":
            type_judgment = str(source["requested_error_type"])
        context_selected = "context_screen" in source["review_sources"]
        if candidate_id in CONTEXT_COHERENT_IDS:
            context_judgment = "Coherent"
        elif candidate_id in CONTEXT_UNSURE_IDS:
            context_judgment = "Unsure"
        elif context_selected:
            context_judgment = "Not coherent"
        else:
            context_judgment = "Not applicable"
        e5_judgment = (
            "Eligible"
            if context_judgment == "Coherent" and primary == "Eligible"
            else "Hold"
            if context_selected
            and (
                context_judgment == "Unsure"
                or (context_judgment == "Coherent" and primary == "Hold")
            )
            else "Exclude"
            if context_selected
            else "Not applicable"
        )
        human_semantic_valid = relation == "Valid" and direction == "Valid" and (
            type_judgment == source["requested_error_type"]
        )
        machine = evidence_by_id[candidate_id]
        machine_semantic_valid = bool(machine["automatic_semantic_accepted"])
        decisions.append(
            {
                "candidate_id": candidate_id,
                "source_queue_ordinal": ordinal,
                "reviewer_kind": "ai_assisted_preliminary",
                "reviewer_model_family": "codex",
                "human_review_completed": False,
                "ai_relation_judgment": relation,
                "ai_direction_judgment": direction,
                "ai_type_judgment": type_judgment,
                "ai_primary_ledger_judgment": primary,
                "ai_context_mapping_judgment": context_judgment,
                "ai_e5_judgment": e5_judgment,
                "ai_rationale_category": rationale,
                "ai_semantic_valid": human_semantic_valid,
                "automatic_semantic_accepted": machine_semantic_valid,
                "ai_validator_agreement": human_semantic_valid == machine_semantic_valid,
                "ledger_frozen": False,
            }
        )

    # Human confirmation includes all AI holds, every AI/validator disagreement, every
    # proposed E5 case, every context-uncertain case, and deterministic coverage samples.
    confirmation_ids = {
        row["candidate_id"]
        for row in decisions
        if row["ai_primary_ledger_judgment"] == "Hold"
        or not row["ai_validator_agreement"]
        or row["ai_e5_judgment"] in {"Eligible", "Hold"}
    }
    grouped: dict[tuple[str, str, str, str], list[str]] = defaultdict(list)
    queue_by_id = {str(row["candidate_id"]): row for row in queue}
    decision_by_id = {str(row["candidate_id"]): row for row in decisions}
    for row in queue:
        decision = decision_by_id[str(row["candidate_id"])]
        grouped[
            (
                str(row["partition"]),
                str(row["requested_error_type"]),
                str(row["scope"]),
                str(decision["ai_primary_ledger_judgment"]),
            )
        ].append(str(row["candidate_id"]))
    for candidate_ids in grouped.values():
        confirmation_ids.update(sorted(candidate_ids)[:2])

    confirmation = []
    for candidate_id in sorted(confirmation_ids):
        source = queue_by_id[candidate_id]
        decision = decision_by_id[candidate_id]
        reasons = []
        if decision["ai_primary_ledger_judgment"] == "Hold":
            reasons.append("ai_unsure")
        if not decision["ai_validator_agreement"]:
            reasons.append("ai_validator_disagreement")
        if decision["ai_e5_judgment"] == "Eligible":
            reasons.append("proposed_e5_eligible")
        if decision["ai_e5_judgment"] == "Hold":
            reasons.append("context_mapping_unsure")
        if not reasons:
            reasons.append("deterministic_stratum_coverage")
        confirmation.append({**source, **decision, "confirmation_reasons": reasons})

    summary = {
        "schema_version": 1,
        "status": "ai_assisted_preliminary_review_complete_human_confirmation_pending",
        "reviewer_kind": "ai_assisted_preliminary",
        "human_review_completed": False,
        "ledger_frozen": False,
        "queue_candidates": len(decisions),
        "primary_judgments": dict(
            sorted(Counter(row["ai_primary_ledger_judgment"] for row in decisions).items())
        ),
        "relation_judgments": dict(
            sorted(Counter(row["ai_relation_judgment"] for row in decisions).items())
        ),
        "type_judgments": dict(
            sorted(Counter(row["ai_type_judgment"] for row in decisions).items())
        ),
        "context_judgments": dict(
            sorted(Counter(row["ai_context_mapping_judgment"] for row in decisions).items())
        ),
        "e5_judgments": dict(
            sorted(Counter(row["ai_e5_judgment"] for row in decisions).items())
        ),
        "ai_validator_agreements": sum(row["ai_validator_agreement"] for row in decisions),
        "ai_validator_disagreements": sum(
            not row["ai_validator_agreement"] for row in decisions
        ),
        "human_confirmation_candidates": len(confirmation),
        "selection_policy": (
            "all_ai_holds_plus_all_ai_validator_disagreements_plus_all_e5_proposals_"
            "and_context_holds_plus_two_deterministic_examples_per_available_"
            "partition_type_scope_primary_judgment_stratum"
        ),
    }
    return decisions, confirmation, summary


def _write_jsonl(path: Path, rows: Iterable[Mapping[str, Any]]) -> None:
    path.write_text(
        "".join(
            json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n"
            for row in rows
        )
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--queue", type=Path, required=True)
    parser.add_argument("--evidence", type=Path, required=True)
    parser.add_argument("--decisions", type=Path, required=True)
    parser.add_argument("--confirmation", type=Path, required=True)
    parser.add_argument("--summary", type=Path, required=True)
    arguments = parser.parse_args()
    if _sha256(arguments.queue) != QUEUE_SHA256:
        raise ValueError("review queue hash differs from the pinned adjudication source")
    decisions, confirmation, summary = adjudicate(
        _read_jsonl(arguments.queue), _read_jsonl(arguments.evidence)
    )
    arguments.decisions.parent.mkdir(parents=True, exist_ok=True)
    _write_jsonl(arguments.decisions, decisions)
    arguments.confirmation.parent.mkdir(parents=True, exist_ok=True)
    _write_jsonl(arguments.confirmation, confirmation)
    arguments.summary.parent.mkdir(parents=True, exist_ok=True)
    arguments.summary.write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n")
    print(json.dumps(summary, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()

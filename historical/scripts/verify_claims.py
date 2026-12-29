#!/usr/bin/env python3
"""Verify headline manuscript claims against frozen aggregate evidence."""

from __future__ import annotations

import csv
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def rows(relative: str) -> list[dict[str, str]]:
    with (ROOT / relative).open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def one(relative: str, **where: str) -> dict[str, str]:
    matches = [
        row for row in rows(relative)
        if all(str(row.get(key)) == str(value) for key, value in where.items())
    ]
    if len(matches) != 1:
        raise AssertionError(f"{relative}: expected one row for {where}, found {len(matches)}")
    return matches[0]


def close(actual: str | float, expected: float, label: str, tolerance: float = 5e-7) -> None:
    value = float(actual)
    if not math.isclose(value, expected, abs_tol=tolerance, rel_tol=0):
        raise AssertionError(f"{label}: expected {expected}, found {value}")


def main() -> None:
    primary = "evidence/rq1/rq1_primary_by_dataset_v1.csv"
    expected_rq1 = {
        "dirty_no_repair": 0.4513788549512808,
        "offline": 0.5141823630878366,
        "question_only": 0.6853730405840338,
        "online": 0.6862844825447098,
        "hybrid": 0.5863970566164309,
        "oracle_clean": 1.0,
    }
    for system, expected in expected_rq1.items():
        row = one(primary, system=system, dataset="Macro")
        close(row["estimate"], expected, f"RQ1 {system}")
        if int(row["n_rows"]) != 1572:
            raise AssertionError(f"RQ1 {system}: expected 1,572 conditions")

    support = "evidence/rq1/rq1_supporting_by_dataset_v1.csv"
    close(
        one(support, dataset="Macro", policy="online", metric="answer_scope_recall")["estimate"],
        0.5692198217986021,
        "RQ1 Online answer-scope recall",
    )
    close(
        one(support, dataset="Macro", policy="online", metric="scope_typed_f1")["estimate"],
        0.43227899364524686,
        "RQ1 Online typed F1",
    )

    budget = "evidence/rq2/rq2_budget_by_dataset_v1.csv"
    for label, policy, expected in (
        ("fixed_8", "question_only", 0.6585941711411321),
        ("fixed_8", "online", 0.6453674209422589),
        ("fixed_16", "question_only", 0.7488163046235512),
        ("fixed_16", "online", 0.7537615407223646),
        ("fixed_32", "online", 0.8043467781775617),
    ):
        row = one(
            budget,
            budget_label=label,
            dataset="Macro",
            policy=policy,
            metric="exact_answer_accuracy",
        )
        close(row["estimate"], expected, f"RQ2 {label} {policy}")

    context = "evidence/rq2/rq2_context_by_dataset_v1.csv"
    semantic_data = one(
        context,
        error_group="semantic",
        dataset="Macro",
        context="fixed_data_only",
        metric="exact_answer_accuracy",
    )
    semantic_literals = one(
        context,
        error_group="semantic",
        dataset="Macro",
        context="fixed_plan_literals",
        metric="exact_answer_accuracy",
    )
    close(
        float(semantic_literals["estimate"]) - float(semantic_data["estimate"]),
        0.0423263213960889,
        "RQ2 semantic literal gain",
    )

    cost = "evidence/rq3/rq3_default_cost_waste_v1.csv"
    offline = one(cost, dataset="Macro", policy="offline")
    online = one(cost, dataset="Macro", policy="online")
    close(offline["total_tokens"], 5772.910730946192, "RQ3 Offline tokens")
    close(online["total_tokens"], 3324.4786195947854, "RQ3 Online tokens")
    close(online["processing_waste"], 0.16562092322663183, "RQ3 Online processing waste")

    selector = one(
        "evidence/rq4/heldout_selector_summary_v1.csv",
        population="Dataset-macro surface",
    )
    if (int(selector["rules"]), int(selector["selected_rules"]), int(selector["abstained_rules"])) != (189, 141, 48):
        raise AssertionError("RQ4 expected 189 decisions, 141 selections, and 48 abstentions")
    close(selector["pareto_set_hit_rate_selected"], 1.0, "RQ4 Pareto hit rate")

    print("claim verification passed: RQ1–RQ4 headline values match frozen evidence")


if __name__ == "__main__":
    main()

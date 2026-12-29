from __future__ import annotations

from tqa_experiments.cells import CellRef, ChangeRecord
from tqa_experiments.conditions import FrozenCondition
from tqa_experiments.policy_evaluation import amortized_usage, answer_scores, evaluate_policy_run
from tqa_experiments.policy_types import (
    DetectionFinding,
    PolicyContext,
    PolicyName,
    PolicyRun,
    ProbeCallFailure,
    ProbeCandidate,
    ProbeKey,
    ProbeRecord,
    ProbeStatus,
    UsageRecord,
)
from tqa_experiments.taxonomy import ErrorType


def _entries() -> tuple[dict, dict]:
    clean = {
        "id_": "e",
        "Question": "value for A",
        "SQL": "SELECT v FROM t WHERE k = 'A'",
        "tables": {
            "table_names": ["t"],
            "tables": [{"table_columns": ["k", "v"], "table_content": [["A", 1], ["B", 2]]}],
        },
    }
    dirty = {
        **clean,
        "tables": {
            "table_names": ["t"],
            "tables": [{"table_columns": ["k", "v"], "table_content": [["X", 1], ["B", 2]]}],
        },
    }
    return clean, dirty


def _condition() -> FrozenCondition:
    clean, dirty = _entries()
    changed = CellRef("t", "k", 0)
    return FrozenCondition(
        "mixed:X:1:e",
        "mixed",
        "X",
        1,
        "e",
        "db",
        "small",
        clean,
        dirty,
        (ChangeRecord("e", changed, ErrorType.TYPOGRAPHICAL_CORRUPTION, "A", "X"),),
        frozenset({changed, CellRef("t", "k", 1), CellRef("t", "v", 0)}),
        {
            changed: frozenset({"gating"}),
            CellRef("t", "k", 1): frozenset({"gating"}),
            CellRef("t", "v", 0): frozenset({"output"}),
        },
        False,
    )


def _run(correct_type: bool = True) -> PolicyRun:
    detector = ErrorType.TYPOGRAPHICAL_CORRUPTION if correct_type else ErrorType.MISSING_VALUE
    candidate = ProbeCandidate(
        ProbeKey("db", "t", "k", detector),
        PolicyContext(PolicyName.OFFLINE),
        "test",
        True,
    )
    finding = DetectionFinding(CellRef("t", "k", 0), detector, 0.9, detector)
    record = ProbeRecord(
        candidate,
        ProbeStatus.EXECUTED,
        (finding,),
        UsageRecord(calls=1, total_tokens=100),
        (CellRef("t", "k", 0), CellRef("t", "k", 1)),
    )
    return PolicyRun(PolicyName.OFFLINE, "e", "db", 1, (candidate,), (record,), (finding,))


def test_oracle_repair_is_type_agnostic_but_typed_metrics_are_not() -> None:
    result = evaluate_policy_run(_condition(), _run(correct_type=False))
    assert result.exact_match
    assert result.tuple_f1 == 1.0
    assert result.table_wide_typed.tp == 0
    assert result.table_wide_typed.fp == 1
    assert result.answer_scope_recall == 1.0


def test_typed_metrics_and_waste_match_definitions() -> None:
    result = evaluate_policy_run(_condition(), _run(correct_type=True))
    assert result.table_wide_typed.f1 == 1.0
    assert result.scope_typed.f1 == 1.0
    assert result.probe_waste == 0.0
    assert result.processing_waste == 0.0
    assert result.processing_waste_cost_basis == "tokens"


def test_answer_scores_use_multiset_tuple_overlap() -> None:
    exact, f1 = answer_scores([[1], [2]], [[1], [3]])
    assert not exact
    assert f1 == 0.5


def test_offline_usage_is_amortized_once_not_twice() -> None:
    usage = amortized_usage(_run(), reuse=4)
    assert usage.calls == 0.25
    assert usage.total_tokens == 25


def test_evaluation_reports_caught_llm_failures_and_attempts() -> None:
    run = _run()
    failed = ProbeRecord(
        candidate=run.records[0].candidate,
        status=ProbeStatus.FAILED,
        usage=UsageRecord(calls=3, total_tokens=90),
        call_failures=(
            ProbeCallFailure(
                kind="json_parse_exhausted",
                message="invalid JSON",
                provider_attempts=3,
            ),
        ),
    )
    failed_run = PolicyRun(
        PolicyName.OFFLINE,
        "e",
        "db",
        1,
        run.proposed,
        (failed,),
        (),
    )

    result = evaluate_policy_run(_condition(), failed_run)

    assert result.failure_count == 1
    assert result.llm_failure_count == 1
    assert result.failed_provider_attempts == 3
    assert result.usage.calls == 3

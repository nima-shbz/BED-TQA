from __future__ import annotations

import pytest

from tqa_experiments.policy_types import (
    PolicyContext,
    PolicyName,
    PolicyRun,
    ProbeCandidate,
    ProbeKey,
    ProbeRecord,
    ProbeStatus,
)
from tqa_experiments.taxonomy import ErrorType


def _candidate(policy: PolicyName) -> ProbeCandidate:
    return ProbeCandidate(
        ProbeKey("db", "t", "c", ErrorType.MISSING_VALUE),
        PolicyContext(policy),
        "test",
        True,
    )


def test_offline_context_rejects_question_and_plan_evidence() -> None:
    with pytest.raises(ValueError):
        PolicyContext(PolicyName.OFFLINE, question="secret")
    with pytest.raises(ValueError):
        PolicyContext(PolicyName.OFFLINE, plan_fragment="SELECT c")


def test_question_only_context_rejects_plan_evidence() -> None:
    with pytest.raises(ValueError):
        PolicyContext(
            PolicyName.QUESTION_ONLY,
            question="which c",
            plan_fragment="WHERE c = 1",
        )
    with pytest.raises(ValueError):
        PolicyContext(PolicyName.QUESTION_ONLY, question="which c", literals=("1",))


def test_policy_run_enforces_shared_probe_budget() -> None:
    candidate = _candidate(PolicyName.OFFLINE)
    records = (
        ProbeRecord(candidate, ProbeStatus.EXECUTED),
        ProbeRecord(candidate, ProbeStatus.FAILED),
    )
    with pytest.raises(ValueError):
        PolicyRun(PolicyName.OFFLINE, "e", "db", 1, (candidate,), records, ())


def test_inapplicable_and_excluded_candidates_do_not_consume_budget() -> None:
    candidate = _candidate(PolicyName.OFFLINE)
    run = PolicyRun(
        PolicyName.OFFLINE,
        "e",
        "db",
        1,
        (candidate,),
        (
            ProbeRecord(candidate, ProbeStatus.INAPPLICABLE),
            ProbeRecord(candidate, ProbeStatus.BUDGET_EXCLUDED),
        ),
        (),
    )
    assert run.executed_probes == 0
    assert run.unused_budget == 1

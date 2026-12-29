"""Local regressions for the changing-source and policy evaluation paths."""

from copy import deepcopy
from dataclasses import replace

import pytest
from test_interleaved_online import candidate, entry
from test_policy_evaluation import _condition, _run

from tqa_experiments import experiment_runner
from tqa_experiments.dynamic import StatefulBank, run_stream
from tqa_experiments.plan_scope import SchemaLinkResult
from tqa_experiments.policy_evaluation import evaluate_policy_run
from tqa_experiments.policy_types import ProbeRecord, ProbeStatus
from tqa_experiments.taxonomy import ErrorType


class EmptyBank(StatefulBank):
    def applicability(self, *args, **kwargs):
        return True, "test"

    def run_probe(self, view, c):
        return ProbeRecord(c, ProbeStatus.EXECUTED)


def test_undefined_recall_is_excluded():
    case = replace(_condition(), answer_scope=frozenset())
    assert evaluate_policy_run(case, _run()).answer_scope_recall is None


def test_workload_cache():
    db = entry("SELECT x FROM t", {"t": (["x", "a"], [[1, 2]])})
    bank = StatefulBank()
    for kind, shared in (
        (ErrorType.MISSING_VALUE, True),
        (ErrorType.SYNONYMOUS_REPRESENTATION, False),
    ):
        c = candidate("x", kind=kind)
        q = replace(c, context=replace(c.context, question="new question"))
        assert (bank._cache_key(db, c) == bank._cache_key(db, q)) == shared
    other = deepcopy(db)
    other["tables"]["tables"][0]["table_content"][0][1] = 3
    assert bank._cache_key(other, candidate("x")) != bank._cache_key(db, candidate("x"))


@pytest.mark.parametrize("policy", ["offline", "online"])
def test_updates_change_only_arrival_times(policy):
    db = entry("SELECT x FROM t", {"t": (["x", "a"], [[i, 0] for i in range(9)])})
    orig = deepcopy(db)
    ops = [
        dict(
            operation_id=str(i),
            affected_cells=[
                dict(table="t", column="x", row=i, clean_value=i, corrupted_value=100 + i)
            ],
        )
        for i in range(6)
    ]
    states = []
    for when, counts in (("early", [0, 2, 0, 1]), ("late", [0, 0, 2, 1]), ("spread", [0, 1, 1, 1])):
        stream = list(
            run_stream(
                db,
                [db] * 4,
                ops,
                source="a",
                bank=EmptyBank(),
                policy=policy,
                interval=when,
                links=[SchemaLinkResult((), {})] * 4,
                budget=1,
            )
        )
        assert [r["updates"] for r in stream] == counts
        assert [r["actions"] for r in stream] == [
            int(i == 0 or n > 0 or policy == "online") for i, n in enumerate(counts)
        ]
        states.append(stream[-1]["state"]["tables"])
    assert states[0] == states[1] == states[2]
    assert db == orig


def test_three_policies_without_a_provider(monkeypatch):
    monkeypatch.setattr(experiment_runner, "SharedDetectorBank", lambda *a, **kw: EmptyBank())
    rows = experiment_runner.run_condition(
        _condition(),
        budget=1,
        detector_config=experiment_runner.DetectorBankConfig(),
        gateway_factory=lambda: None,
        schema_linker="lexical",
    )
    assert [row["policy"] for row in rows] == ["offline", "question_only", "online"]

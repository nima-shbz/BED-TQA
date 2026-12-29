"""Regressions for operator-local detection and cell mapping."""

import pytest

from tqa_experiments.cells import CellRef
from tqa_experiments.detector_bank import SharedDetectorBank
from tqa_experiments.entries import cell_value, set_cell_value
from tqa_experiments.execution import execute_reference
from tqa_experiments.interleaved_online import (
    InterleavedOnlinePolicy,
    IntermediateInputs,
    run_interleaved,
)
from tqa_experiments.policy_types import (
    DetectionFinding,
    PolicyContext,
    PolicyName,
    ProbeCandidate,
    ProbeKey,
    ProbeRecord,
    ProbeStatus,
)
from tqa_experiments.taxonomy import ErrorType


def entry(sql, tables):
    return {
        "id_": "t01",
        "SQL": sql,
        "Question": "sum",
        "answer": ["hidden"],
        "tables": {
            "table_names": list(tables),
            "tables": [{"table_columns": c, "table_content": r} for c, r in tables.values()],
        },
    }


def candidate(k, t="t", kind=ErrorType.MISSING_VALUE):
    return ProbeCandidate(ProbeKey("a", t, k, kind), PolicyContext(PolicyName.ONLINE), "", True)


class Bank(SharedDetectorBank):
    def __init__(self):
        super().__init__()
        self.seen = []

    def run_probe(self, view, c):
        assert "answer" not in view
        r = view["tables"]["tables"][0]
        idx = r["table_columns"].index(c.key.column)
        vals = [v[idx] for v in r["table_content"]]
        self.seen.append((c.key.column, vals))
        flags = tuple(
            DetectionFinding(
                CellRef(c.key.table, c.key.column, i), c.key.detector, 1, c.key.detector
            )
            for i, v in enumerate(vals)
            if v == "bad"
        )
        return ProbeRecord(c, ProbeStatus.EXECUTED, findings=flags)


def repair(state, flags):
    for v in flags:
        set_cell_value(state, v, {"g": "yes", "x": 100, "v": 100, "k": 2}[v.column])


def payroll():
    return entry(
        "SELECT SUM(x) FROM t WHERE g='yes'",
        {"t": (["g", "x"], [["no", 1], ["yes", 50], ["bad", "bad"], ["no", 1000]])},
    )


def test_repairs_change_next_input_and_base_row_mapping():
    e = payroll()
    b = Bank()
    r = run_interleaved(e, [candidate("x"), candidate("g")], b, 2, repair, mode="interleaved")
    assert b.seen == [("g", ["no", "yes", "bad", "no"]), ("x", [50, "bad"])]
    assert execute_reference(r.state) == [[150]] and "answer" not in r.state
    assert r.records[1].findings[0].cell == CellRef("t", "x", 2)
    assert cell_value(e, CellRef("t", "x", 2)) == "bad"
    assert [v["changed"] for v in r.events] == [1, 1]


def test_default_policy_and_caps():
    from tqa_experiments import NonInterleavedOnlinePolicy, OnlinePolicy

    assert OnlinePolicy is InterleavedOnlinePolicy
    assert OnlinePolicy is not NonInterleavedOnlinePolicy
    b = Bank()
    e = payroll()
    r = InterleavedOnlinePolicy(b).run(e, physical_source="a", question="sum", repair=repair)
    assert len(r.records) == 2
    assert all(c.candidate.context.policy == PolicyName.ONLINE for c in r.records)
    for cap in [0, 1]:
        r = run_interleaved(e, [candidate("x"), candidate("g")], Bank(), cap, repair)
        assert len(r.records) == cap
    with pytest.raises(ValueError):
        run_interleaved(e, [candidate("x")] * 2, b, 2, repair)


def test_join_repair_recomputes_contributors():
    e = entry(
        "SELECT SUM(b.v) FROM a JOIN b ON a.k=b.k",
        {"a": (["k"], [[1], [2]]), "b": (["k", "v"], [[1, 4], ["bad", 5], [9, 3]])},
    )
    b = Bank()
    r = run_interleaved(
        e, [candidate("v", "b"), candidate("k", "b")], b, 2, repair, mode="interleaved"
    )
    assert b.seen == [("k", [1, "bad", 9]), ("v", [4, 5])]
    assert execute_reference(r.state) == [[9]]


def test_empty_and_small_skip():
    e = payroll()
    e["SQL"] = "SELECT x FROM t WHERE g='absent'"
    r = run_interleaved(e, [candidate("x")], Bank(), 1, repair)
    assert not r.records and r.events[0]["active_rows"] == 0 and not r.events[0]["eligible"]
    r = run_interleaved(
        payroll(),
        [candidate("x", kind=ErrorType.FORMAT_SYNTAX_INCONSISTENCY)],
        Bank(),
        1,
        repair,
        mode="interleaved",
    )
    assert not r.records and r.events[0]["n"] == 1


def test_scope_ablations():
    b = Bank()
    run_interleaved(payroll(), [candidate("x"), candidate("g")], b, 2, repair, mode="full_current")
    assert len(b.seen[1][1]) == 4
    b = Bank()
    run_interleaved(payroll(), [candidate("x"), candidate("g")], b, 2, repair, mode="stage_fixed")
    assert b.seen[1][1] == [1, 50, "bad", 1000]


def test_active_default_keeps_evidence_and_repairs_only_live_rows():
    e = payroll()
    set_cell_value(e, CellRef("t", "x", 0), "bad")
    b = Bank()
    x, gate = candidate("x"), candidate("g")
    r = run_interleaved(e, [x, gate], b, 2, repair, priority={x.key: 0, gate.key: 1})
    assert b.seen[1] == ("x", ["bad", 50, "bad", 1000])
    assert r.events[1]["active_rows"] == 2
    assert r.events[1]["outside_findings"] == 1
    assert cell_value(r.state, CellRef("t", "x", 0)) == "bad"
    assert execute_reference(r.state) == [[150]]
    assert [f.cell for f in r.records[1].findings] == [CellRef("t", "x", 2)]


def test_active_join_uses_current_keys():
    e = entry(
        "SELECT SUM(b.v) FROM a JOIN b ON a.k=b.k",
        {"a": (["k"], [[1], [2]]), "b": (["k", "v"], [[1, 1], ["bad", "bad"], [4, "bad"]])},
    )
    b = Bank()
    r = run_interleaved(e, [candidate("v", "b"), candidate("k", "b")], b, 2, repair)
    assert b.seen[1] == ("v", [1, "bad", "bad"])
    assert execute_reference(r.state) == [[101]]
    assert cell_value(r.state, CellRef("b", "v", 2)) == "bad"


def test_active_scope_changes_on_same_cached_column():
    e = payroll()
    b = Bank()
    x = candidate("x")
    r = run_interleaved(e, [x], b, 1, repair)
    assert len(r.records) == 1 and not r.records[0].findings
    e["SQL"] = "SELECT x FROM t WHERE g='bad'"
    r = run_interleaved(e, [x], b, 1, repair)
    assert len(r.records[0].findings) == 1
    assert execute_reference(r.state) == [[100]]


def test_order_limit_and_groups():
    e = entry(
        "SELECT x FROM t WHERE g=1 ORDER BY k DESC LIMIT 1",
        {"t": (["g", "k", "x"], [[1, 5, 1], [2, 20, 3], [1, 8, 5]])},
    )
    q = IntermediateInputs(e)
    assert q.rows(e, candidate("k"))[0] == [0, 2]
    assert q.rows(e, candidate("x"))[0] == [2]
    e["SQL"] = "SELECT x FROM t GROUP BY g HAVING COUNT(*)>1"
    assert IntermediateInputs(e).rows(e, candidate("x"))[0] == [0, 2]


def test_nested_and_fallback():
    e = entry(
        "SELECT x FROM t WHERE k IN (SELECT k FROM u WHERE y=1)",
        {"t": (["k", "x"], [[1, 3], [2, 6]]), "u": (["k", "y"], [[1, 1], [2, 0]])},
    )
    q = IntermediateInputs(e)
    assert q.rows(e, candidate("x"))[0] == [0]
    assert q.order(candidate("y", "u")) < q.order(candidate("k"))
    e["SQL"] = "SELECT x FROM t WHERE k IN (SELECT k FROM u WHERE u.y=t.k)"
    assert IntermediateInputs(e).rows(e, candidate("k", "u"))[1]["fallback"]


def test_deferred_keeps_operator_input_rule_but_delays_repairs():
    actions = [candidate("g"), candidate("x")]
    now = run_interleaved(payroll(), actions, Bank(), 2, repair)
    later = run_interleaved(payroll(), actions, Bank(), 2, repair, mode="deferred")
    assert [r.candidate.key for r in now.records] == [r.candidate.key for r in later.records]
    assert cell_value(now.state, CellRef("t", "x", 2)) == 100
    assert cell_value(later.state, CellRef("t", "x", 2)) == "bad"
    assert cell_value(later.state, CellRef("t", "g", 2)) == "yes"


def test_plan_wide_reserves_checks_then_executes_in_operator_order():
    x, g = candidate("x"), candidate("g")
    priority = {x.key: 0, g.key: 1}

    def choose(n, global_order):
        execution = run_interleaved(
            payroll(), [x, g], Bank(), n, repair, priority=priority, plan_wide=global_order
        )
        return [r.candidate.key.column for r in execution.records]

    assert choose(1, False) == ["g"]
    assert choose(1, True) == ["x"]
    assert choose(2, True) == ["g", "x"]

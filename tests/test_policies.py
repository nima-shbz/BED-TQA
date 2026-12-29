from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field

from tqa_experiments.plan_scope import LexicalSchemaLinker, SchemaLinkResult
from tqa_experiments.policies import HybridPolicy, OfflinePolicy, BatchPolicy, QuestionOnlyPolicy
from tqa_experiments.policy_types import (
    ColumnRef,
    PolicyName,
    ProbeCandidate,
    ProbeRecord,
    ProbeStatus,
    UsageRecord,
)
from tqa_experiments.taxonomy import CONTEXT_SENSITIVE_TYPES, STRUCTURAL_TYPES


def _entry() -> dict:
    return {
        "id_": "e",
        "Question": "What name has id 1?",
        "SQL": "SELECT name FROM t WHERE id = 1",
        "tables": {
            "table_names": ["t"],
            "tables": [
                {
                    "table_columns": ["id", "name", "city"],
                    "table_content": [[1, "Alice", "NY"], [2, "Bob", "LA"]],
                }
            ],
        },
    }


@dataclass
class RecordingBank:
    seen: list[ProbeCandidate] = field(default_factory=list)

    def applicability(self, entry, table, column, detector):
        return True, "test"

    def run_probe(self, entry, candidate):
        self.seen.append(candidate)
        return ProbeRecord(candidate, ProbeStatus.EXECUTED)


def test_offline_never_receives_question_or_sql_and_obeys_budget() -> None:
    bank = RecordingBank()
    run = OfflinePolicy(bank, seed=7).run(_entry(), entry_id="e", physical_source="db", budget=3)
    assert run.executed_probes == 3
    assert all(record.candidate.context.policy is PolicyName.OFFLINE for record in run.records)
    assert all(record.candidate.context.question is None for record in run.records)
    assert all(record.candidate.context.plan_fragment is None for record in run.records)


def test_offline_allocation_is_invariant_to_question_and_sql() -> None:
    first = _entry()
    second = _entry()
    second["Question"] = "unrelated secret wording"
    second["SQL"] = "SELECT city FROM t"
    run_first = OfflinePolicy(RecordingBank(), seed=7).run(
        first, entry_id="e", physical_source="db", budget=5
    )
    run_second = OfflinePolicy(RecordingBank(), seed=7).run(
        second, entry_id="e", physical_source="db", budget=5
    )
    assert [record.candidate.key for record in run_first.records] == [
        record.candidate.key for record in run_second.records
    ]


def test_question_only_has_no_plan_or_literals() -> None:
    bank = RecordingBank()
    run = QuestionOnlyPolicy(bank, seed=7).run(
        _entry(), entry_id="e", physical_source="db", question="What name has id 1?", budget=4
    )
    assert run.executed_probes == 4
    assert all(candidate.context.policy is PolicyName.QUESTION_ONLY for candidate in run.proposed)
    assert all(candidate.context.plan_fragment is None for candidate in run.proposed)
    assert all(not candidate.context.literals for candidate in run.proposed)


def test_question_only_linker_cannot_receive_reference_sql() -> None:
    class BoundaryLinker:
        def link(self, question, entry):
            assert "SQL" not in entry
            assert "Question" not in entry
            return LexicalSchemaLinker().link(question, entry)

    QuestionOnlyPolicy(RecordingBank(), linker=BoundaryLinker()).run(
        _entry(), entry_id="e", physical_source="db", question="What name has id 1?", budget=1
    )


def test_batch_uses_only_plan_referenced_columns() -> None:
    bank = RecordingBank()
    run = BatchPolicy(bank, seed=7).run(
        _entry(), entry_id="e", physical_source="db", question="What name has id 1?", budget=99
    )
    assert {candidate.key.column for candidate in run.proposed} == {"id", "name"}
    assert "city" not in {candidate.key.column for candidate in run.proposed}


def test_batch_can_add_question_linker_evidence_without_expanding_plan_scope() -> None:
    class BoundaryLinker:
        def link(self, question, entry):
            assert "SQL" not in entry
            assert "Question" not in entry
            id_column = ColumnRef("t", "id")
            city_column = ColumnRef("t", "city")
            return SchemaLinkResult(
                (id_column, city_column),
                {id_column: 1.0, city_column: 0.5},
                {id_column: ("1",), city_column: ("NY",)},
                UsageRecord(calls=1),
            )

    run = BatchPolicy(
        RecordingBank(), seed=7, include_literals=True, question_linker=BoundaryLinker()
    ).run(_entry(), entry_id="e", physical_source="db", question="What name has id 1?", budget=99)

    assert {candidate.key.column for candidate in run.proposed} == {"id", "name"}
    id_contexts = [candidate.context for candidate in run.proposed if candidate.key.column == "id"]
    assert id_contexts
    assert all(context.question_value_mentions == ("1",) for context in id_contexts)
    assert all(context.literals == ("1",) for context in id_contexts)
    assert run.auxiliary_usage.calls == 1
    assert run.metadata["question_anchor_parity"] is True


def test_batch_v2_balances_detector_types_within_plan_role() -> None:
    entry = _entry()
    entry["SQL"] = "SELECT name, city FROM t"

    class OrderedLinker:
        def link(self, question, schema_entry):
            del question, schema_entry
            name = ColumnRef("t", "name")
            city = ColumnRef("t", "city")
            return SchemaLinkResult((name, city), {name: 1.0, city: 0.5})

    run = BatchPolicy(
        RecordingBank(),
        seed=7,
        question_linker=OrderedLinker(),
        allocation_version="v2_role_detector_fair",
    ).run(
        entry,
        entry_id="e",
        physical_source="db",
        question="Which name and city?",
        budget=8,
    )
    selected = [record for record in run.records if record.status is ProbeStatus.EXECUTED]
    counts = Counter(record.candidate.key.detector for record in selected)

    assert len(counts) == 7
    assert max(counts.values()) - min(counts.values()) == 1
    assert run.metadata["allocation_version"] == "v2_role_detector_fair"


def test_hybrid_v2_applies_balancing_only_to_semantic_branch() -> None:
    run = HybridPolicy(
        RecordingBank(),
        alpha=0.0,
        seed=7,
        allocation_version="v2_role_detector_fair",
    ).run(
        _entry(),
        entry_id="e",
        physical_source="db",
        question="What name has id 1?",
        budget=3,
    )
    selected = [record for record in run.records if record.status is ProbeStatus.EXECUTED]

    assert selected
    assert all(record.candidate.budget_partition == "semantic_online" for record in selected)
    assert len({record.candidate.key.detector for record in selected}) == 3
    assert run.metadata["structural_budget"] == 0
    assert run.metadata["allocation_version"] == "v2_role_detector_fair"


def test_hybrid_semantic_branch_can_receive_question_linker_evidence() -> None:
    class BoundaryLinker:
        def link(self, question, entry):
            ref = ColumnRef("t", "id")
            return SchemaLinkResult((ref,), {ref: 1.0}, {ref: ("1",)}, UsageRecord(calls=1))

    run = HybridPolicy(RecordingBank(), alpha=0.0, seed=7, question_linker=BoundaryLinker()).run(
        _entry(), entry_id="e", physical_source="db", question="What name has id 1?", budget=8
    )
    semantic = [
        candidate for candidate in run.proposed if candidate.budget_partition == "semantic_online"
    ]
    assert semantic
    assert any(candidate.context.question_value_mentions == ("1",) for candidate in semantic)
    assert run.auxiliary_usage.calls == 1
    assert run.metadata["question_anchor_parity"] is True


def test_plan_column_context_ablation_keeps_scope_but_removes_literals() -> None:
    full = BatchPolicy(RecordingBank(), seed=7, include_literals=True).run(
        _entry(), entry_id="e", physical_source="db", question="What name has id 1?", budget=99
    )
    no_literals = BatchPolicy(RecordingBank(), seed=7, include_literals=False).run(
        _entry(), entry_id="e", physical_source="db", question="What name has id 1?", budget=99
    )
    assert [candidate.key for candidate in full.proposed] == [
        candidate.key for candidate in no_literals.proposed
    ]
    assert any(candidate.context.literals for candidate in full.proposed)
    assert all(not candidate.context.literals for candidate in no_literals.proposed)
    assert no_literals.metadata["context_level"] == "plan_columns_without_literals"


def test_hybrid_routes_types_and_uses_fixed_nontransferable_split() -> None:
    bank = RecordingBank()
    run = HybridPolicy(bank, alpha=0.4, seed=7).run(
        _entry(), entry_id="e", physical_source="db", question="What name has id 1?", budget=5
    )
    assert run.metadata["structural_budget"] == 2
    assert run.metadata["semantic_budget"] == 3
    structural = [c for c in run.proposed if c.budget_partition == "structural_offline"]
    semantic = [c for c in run.proposed if c.budget_partition == "semantic_online"]
    assert {candidate.key.detector for candidate in structural} == set(STRUCTURAL_TYPES)
    assert {candidate.key.detector for candidate in semantic} == set(CONTEXT_SENSITIVE_TYPES)
    assert all(candidate.context.policy is PolicyName.OFFLINE for candidate in structural)
    assert all(candidate.context.policy is PolicyName.ONLINE for candidate in semantic)
    assert run.executed_probes == 5


def test_zero_budget_executes_nothing() -> None:
    run = BatchPolicy(RecordingBank()).run(
        _entry(), entry_id="e", physical_source="db", question="q", budget=0
    )
    assert run.executed_probes == 0
    assert run.unused_budget == 0

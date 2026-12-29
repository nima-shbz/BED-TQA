from __future__ import annotations

from tqa_experiments.detector_agents import (
    SYNTAX_THRESHOLDS,
    _redundant_zero_format_violators,
)
from tqa_experiments.detector_bank import DetectorBankConfig, SharedDetectorBank
from tqa_experiments.policy_types import (
    PlanRole,
    PolicyContext,
    PolicyName,
    ProbeCandidate,
    ProbeKey,
    ProbeStatus,
    UsageRecord,
)
from tqa_experiments.taxonomy import ALL_ERROR_TYPES, ErrorType


def _entry() -> dict:
    return {
        "id_": "e",
        "Question": "show names",
        "SQL": "SELECT name FROM t",
        "tables": {
            "table_names": ["t"],
            "tables": [
                {
                    "table_columns": ["name"],
                    "table_content": [["alpha"], ["alpha"], [""], ["alpha"], ["alpha"]],
                }
            ],
        },
    }


def test_active_bank_is_exactly_the_manuscript_seven() -> None:
    bank = SharedDetectorBank()
    assert set(bank.agents) == set(ALL_ERROR_TYPES)
    assert len(bank.agents) == 7
    assert "partially_empty_attribute" not in {
        agent.error_category for agent in bank.agents.values()
    }


def test_bulk_applicable_probe_count_matches_individual_gates() -> None:
    bank = SharedDetectorBank()
    entry = _entry()
    expected = sum(
        bank.applicability(entry, "t", "name", detector)[0] for detector in ALL_ERROR_TYPES
    )
    assert bank.full_applicable_probe_count(entry) == expected


def test_ported_missing_detector_preserves_deterministic_behavior() -> None:
    bank = SharedDetectorBank()
    candidate = ProbeCandidate(
        ProbeKey("db", "t", "name", ErrorType.MISSING_VALUE),
        PolicyContext(PolicyName.OFFLINE),
        "text column",
        True,
    )
    record = bank.run_probe(_entry(), candidate)
    assert record.status is ProbeStatus.EXECUTED
    assert [finding.cell.row for finding in record.findings] == [2]
    assert all(finding.error_type is ErrorType.MISSING_VALUE for finding in record.findings)
    assert record.usage.calls == 0


def test_cache_key_separates_forbidden_context_but_not_policy_label() -> None:
    bank = SharedDetectorBank()
    base = ProbeKey("db", "t", "name", ErrorType.MISSING_VALUE)
    offline = ProbeCandidate(base, PolicyContext(PolicyName.OFFLINE), "x", True)
    question = ProbeCandidate(
        base,
        PolicyContext(PolicyName.QUESTION_ONLY, question="show names"),
        "x",
        True,
    )
    assert bank._cache_key(_entry(), offline) != bank._cache_key(_entry(), question)


def test_row_chunking_preserves_one_probe_and_global_row_coordinates() -> None:
    entry = _entry()
    entry["tables"]["tables"][0]["table_content"] = [["alpha"] for _ in range(405)]
    entry["tables"]["tables"][0]["table_content"][202] = [""]
    bank = SharedDetectorBank(DetectorBankConfig(max_rows_per_chunk=200))
    candidate = ProbeCandidate(
        ProbeKey("db", "t", "name", ErrorType.MISSING_VALUE),
        PolicyContext(PolicyName.OFFLINE),
        "text column",
        True,
    )
    record = bank.run_probe(entry, candidate)
    assert record.consumes_budget
    assert tuple(map(len, record.processed_chunks)) == (200, 200, 5)
    assert len(record.chunk_usage) == 3
    assert [finding.cell.row for finding in record.findings] == [202]


def test_format_detector_flags_redundant_zero_extension_in_identifier_column() -> None:
    entry = _entry()
    entry["tables"]["tables"][0] = {
        "table_columns": ["id"],
        "table_content": [[1], [2], [3], [4], ["5.00"]],
    }
    bank = SharedDetectorBank()
    candidate = ProbeCandidate(
        ProbeKey("db", "t", "id", ErrorType.FORMAT_SYNTAX_INCONSISTENCY),
        PolicyContext(PolicyName.OFFLINE),
        "dominant numeric representation",
        True,
    )

    record = bank.run_probe(entry, candidate)

    assert record.status is ProbeStatus.EXECUTED
    assert record.usage.calls == 0
    assert [finding.cell.row for finding in record.findings] == [4]
    assert all(
        finding.error_type is ErrorType.FORMAT_SYNTAX_INCONSISTENCY for finding in record.findings
    )


def test_numeric_format_gate_abstains_without_dominant_precision() -> None:
    values = [(0, "1"), (1, "2.0"), (2, "3.00"), (3, "4.000")]

    assert _redundant_zero_format_violators(values, SYNTAX_THRESHOLDS) == []


class _ScriptedGateway:
    def __init__(self, responses: list[dict]) -> None:
        self.responses = list(responses)
        self.prompts: list[str] = []

    def complete_json(self, prompt, model, system, max_retries):
        self.prompts.append(prompt)
        return self.responses.pop(0), UsageRecord(calls=1)

    def embed(self, values, model):
        raise AssertionError("question-anchor tests must not request embeddings")


def _semantic_entry() -> dict:
    return {
        "id_": "semantic",
        "Question": "Other than friendly games, how many were played?",
        "SQL": "SELECT COUNT(*) FROM games WHERE game_type <> 'friendly'",
        "tables": {
            "table_names": ["games"],
            "tables": [
                {
                    "table_columns": ["game_type"],
                    "table_content": [
                        ["friendly"],
                        ["friendly"],
                        ["friendly"],
                        ["friendly"],
                        ["friendly"],
                        ["friendly"],
                        ["exhibition game"],
                        ["competitive"],
                    ],
                }
            ],
        },
    }


def _semantic_candidate(context: PolicyContext) -> ProbeCandidate:
    return ProbeCandidate(
        ProbeKey("db", "games", "game_type", ErrorType.SYNONYMOUS_REPRESENTATION),
        context,
        "semantic text column",
        True,
    )


def test_question_anchor_rejects_dominant_compatible_form() -> None:
    gateway = _ScriptedGateway(
        [
            {"match": "friendly", "canonical": "friendly games", "confidence": 0.95},
            {"groups": []},
        ]
    )
    bank = SharedDetectorBank(gateway=gateway)
    candidate = _semantic_candidate(
        PolicyContext(
            PolicyName.QUESTION_ONLY,
            question="Other than friendly games, how many were played?",
            question_value_mentions=("friendly games",),
        )
    )

    record = bank.run_probe(_semantic_entry(), candidate)

    assert record.findings == ()
    assert "Natural-language question mention" in gateway.prompts[0]
    assert "exact SQL literal" in gateway.prompts[0]
    assert "SQL filter value" not in gateway.prompts[0]


def test_question_anchor_flags_model_selected_minority_alternate_form() -> None:
    gateway = _ScriptedGateway(
        [{"match": "exhibition game", "canonical": "friendly", "confidence": 0.95}]
    )
    bank = SharedDetectorBank(gateway=gateway)
    candidate = _semantic_candidate(
        PolicyContext(
            PolicyName.QUESTION_ONLY,
            question="Other than friendly games, how many were played?",
            question_value_mentions=("friendly games",),
        )
    )

    record = bank.run_probe(_semantic_entry(), candidate)

    assert [finding.cell.row for finding in record.findings] == [6]
    assert "question mention 'friendly games'" in record.findings[0].description


def test_online_plan_literal_keeps_exact_sql_filter_path() -> None:
    gateway = _ScriptedGateway([{"match": "exhibition game", "confidence": 0.95}])
    bank = SharedDetectorBank(gateway=gateway)
    candidate = _semantic_candidate(
        PolicyContext(
            PolicyName.ONLINE,
            question="Other than friendly games, how many were played?",
            plan_fragment="WHERE game_type <> 'friendly'",
            plan_role=PlanRole.FILTER,
            literals=("friendly",),
        )
    )

    record = bank.run_probe(_semantic_entry(), candidate)

    assert [finding.cell.row for finding in record.findings] == [6]
    assert 'SQL filter value: "friendly"' in gateway.prompts[0]


def test_online_prefers_shared_question_anchor_when_both_sources_exist() -> None:
    gateway = _ScriptedGateway(
        [{"match": "exhibition game", "canonical": "friendly", "confidence": 0.95}]
    )
    bank = SharedDetectorBank(gateway=gateway)
    candidate = _semantic_candidate(
        PolicyContext(
            PolicyName.ONLINE,
            question="Other than friendly games, how many were played?",
            plan_fragment="WHERE game_type <> 'friendly'",
            plan_role=PlanRole.FILTER,
            literals=("friendly",),
            question_value_mentions=("friendly games",),
        )
    )

    record = bank.run_probe(_semantic_entry(), candidate)

    assert [finding.cell.row for finding in record.findings] == [6]
    assert "Natural-language question mention" in gateway.prompts[0]
    assert 'SQL filter value: "friendly"' not in gateway.prompts[0]

from __future__ import annotations

import sys
from types import SimpleNamespace

import pytest

from tqa_experiments.detector_bank import SharedDetectorBank
from tqa_experiments.detector_support import (
    LLMCallError,
    ProbeCallLedger,
    _llm_call_json,
    detector_call_context,
)
from tqa_experiments.llm_gateway import LiteLLMGateway, ProviderCallGuard
from tqa_experiments.policy_types import (
    PolicyContext,
    PolicyName,
    ProbeCandidate,
    ProbeKey,
    ProbeStatus,
    UsageRecord,
)
from tqa_experiments.taxonomy import ErrorType


def _guard() -> ProviderCallGuard:
    return ProviderCallGuard(
        allowed_chat_model="gpt-5-mini",
        allowed_embedding_model="text-embedding-3-small",
        chat_input_usd_per_million=0.25,
        chat_output_usd_per_million=2.0,
        embedding_input_usd_per_million=0.02,
        maximum_provider_calls=10,
        maximum_reserved_cost_usd=1.0,
    )


def _invalid_response() -> SimpleNamespace:
    usage = SimpleNamespace(
        prompt_tokens=10,
        completion_tokens=20,
        total_tokens=30,
        completion_tokens_details=SimpleNamespace(reasoning_tokens=20),
    )
    message = SimpleNamespace(content="")
    return SimpleNamespace(usage=usage, choices=[SimpleNamespace(message=message)])


def _valid_response() -> SimpleNamespace:
    response = _invalid_response()
    response.choices[0].message.content = '{"match": "exhibition game", "confidence": 0.73}'
    return response


def test_successful_json_call_records_hashed_request_and_parsed_response(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fake_litellm = SimpleNamespace(
        completion=lambda **kwargs: _valid_response(),
        completion_cost=lambda completion_response: 0.001,
    )
    monkeypatch.setitem(sys.modules, "litellm", fake_litellm)
    ledger = ProbeCallLedger()

    with detector_call_context(LiteLLMGateway(guard=_guard()), ledger):
        result = _llm_call_json("compare values", "gpt-5-mini", "return JSON")

    assert result == {"match": "exhibition game", "confidence": 0.73}
    assert len(ledger.traces) == 1
    trace = ledger.traces[0]
    assert trace.kind == "chat_json"
    assert trace.status == "success"
    assert len(trace.request_sha256) == 64
    assert trace.parsed_response == result
    assert trace.provider_attempts == 1


def test_exhausted_json_retries_retain_usage_and_use_minimal_reasoning(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    requests: list[dict] = []

    def completion(**kwargs: object) -> SimpleNamespace:
        requests.append(kwargs)
        return _invalid_response()

    fake_litellm = SimpleNamespace(
        completion=completion,
        completion_cost=lambda completion_response: 0.001,
    )
    monkeypatch.setitem(sys.modules, "litellm", fake_litellm)
    guard = _guard()
    gateway = LiteLLMGateway(max_completion_tokens=2048, guard=guard)
    ledger = ProbeCallLedger()

    with detector_call_context(gateway, ledger), pytest.raises(LLMCallError) as raised:
        _llm_call_json("return an object", "gpt-5-mini", max_retries=3)

    assert raised.value.kind == "json_parse_exhausted"
    assert raised.value.provider_attempts == 3
    assert raised.value.usage.calls == 3
    assert raised.value.usage.total_tokens == 90
    assert raised.value.usage.monetary_cost_usd == pytest.approx(0.003)
    assert ledger.usage == raised.value.usage
    assert len(ledger.failures) == 1
    assert ledger.failures[0].provider_attempts == 3
    assert len(ledger.traces) == 1
    assert ledger.traces[0].status == "json_parse_exhausted"
    assert ledger.traces[0].parsed_response is None
    assert guard.calls_reserved == 3
    assert len(requests) == 3
    assert all(request["reasoning_effort"] == "minimal" for request in requests)
    assert all(request["max_completion_tokens"] == 2048 for request in requests)


def test_gemini_38_uses_low_thinking_without_temperature(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    requests: list[dict] = []

    def completion(**kwargs: object) -> SimpleNamespace:
        requests.append(kwargs)
        return _valid_response()

    fake_litellm = SimpleNamespace(
        completion=completion,
        completion_cost=lambda completion_response: 0.001,
    )
    monkeypatch.setitem(sys.modules, "litellm", fake_litellm)
    gateway = LiteLLMGateway(max_completion_tokens=2048, reasoning_effort="low")

    result, _ = gateway.complete_json(
        "compare values",
        "vertex_ai/gemini-3.8-flash",
        "return JSON",
        max_retries=1,
    )

    assert result == {"match": "exhibition game", "confidence": 0.73}
    assert len(requests) == 1
    assert requests[0]["reasoning_effort"] == "low"
    assert requests[0]["max_tokens"] == 2048
    assert "temperature" not in requests[0]


def test_transient_vertex_429_retries_identical_request_with_bounded_backoff(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    requests: list[dict] = []
    sleeps: list[float] = []

    def completion(**kwargs: object) -> SimpleNamespace:
        requests.append(kwargs)
        if len(requests) < 3:
            raise RuntimeError('429 RESOURCE_EXHAUSTED {"code": 429}')
        return _valid_response()

    fake_litellm = SimpleNamespace(
        completion=completion,
        completion_cost=lambda completion_response: 0.001,
    )
    monkeypatch.setitem(sys.modules, "litellm", fake_litellm)
    monkeypatch.setattr("tqa_experiments.llm_gateway.time.sleep", sleeps.append)
    guard = ProviderCallGuard(
        allowed_chat_model="vertex_ai/gemini-3.8-flash",
        allowed_embedding_model="text-embedding-3-small",
        chat_input_usd_per_million=0.75,
        chat_output_usd_per_million=3.75,
        embedding_input_usd_per_million=0.02,
        maximum_provider_calls=10,
        maximum_reserved_cost_usd=1.0,
    )
    gateway = LiteLLMGateway(
        max_completion_tokens=2048,
        reasoning_effort="low",
        guard=guard,
    )

    result, usage = gateway.complete_json(
        "compare values",
        "vertex_ai/gemini-3.8-flash",
        "return JSON",
        max_retries=3,
    )

    assert result == {"match": "exhibition game", "confidence": 0.73}
    assert usage.calls == 1
    assert len(requests) == 3
    assert requests[0]["messages"] == requests[1]["messages"] == requests[2]["messages"]
    assert sleeps == [10.0, 30.0]
    assert guard.calls_reserved == 3


class _CaughtFailureGateway:
    def complete_json(
        self, prompt: str, model: str, system: str | None, max_retries: int
    ) -> tuple[object, UsageRecord]:
        raise LLMCallError(
            "invalid JSON",
            usage=UsageRecord(calls=3, prompt_tokens=30, completion_tokens=60, total_tokens=90),
            kind="json_parse_exhausted",
            provider_attempts=3,
        )

    def embed(self, values: list[str], model: str) -> tuple[list[list[float]], UsageRecord]:
        raise AssertionError("embedding is not expected")


class _CatchingInvestigator:
    def investigate(self, table: object, column: str, config: object) -> list[object]:
        try:
            _llm_call_json("return JSON", "gpt-5-mini", max_retries=3)
        except LLMCallError:
            return []
        raise AssertionError("the gateway must fail")


class _CaughtGuardFailureGateway:
    def complete_json(
        self, prompt: str, model: str, system: str | None, max_retries: int
    ) -> tuple[object, UsageRecord]:
        raise RuntimeError("reserved-cost ceiling reached")

    def embed(self, values: list[str], model: str) -> tuple[list[list[float]], UsageRecord]:
        raise AssertionError("embedding is not expected")


class _CatchingAnyFailureInvestigator:
    def investigate(self, table: object, column: str, config: object) -> list[object]:
        try:
            _llm_call_json("return JSON", "gpt-5-mini", max_retries=3)
        except Exception:
            return []
        raise AssertionError("the gateway must fail")


def test_caught_detector_call_failure_marks_probe_failed_and_keeps_usage() -> None:
    entry = {
        "id_": "e",
        "Question": "show names",
        "SQL": "SELECT name FROM t",
        "tables": {
            "table_names": ["t"],
            "tables": [
                {
                    "table_columns": ["name"],
                    "table_content": [["alpha"], ["alpha"], [""], ["alpha"]],
                }
            ],
        },
    }
    bank = SharedDetectorBank(gateway=_CaughtFailureGateway())
    bank.agents[ErrorType.MISSING_VALUE] = _CatchingInvestigator()
    candidate = ProbeCandidate(
        ProbeKey("db", "t", "name", ErrorType.MISSING_VALUE),
        PolicyContext(PolicyName.OFFLINE),
        "test",
        True,
    )

    record = bank.run_probe(entry, candidate)

    assert record.status is ProbeStatus.FAILED
    assert record.usage.calls == 3
    assert record.usage.total_tokens == 90
    assert len(record.call_failures) == 1
    assert record.call_failures[0].kind == "json_parse_exhausted"
    assert record.call_failures[0].provider_attempts == 3
    assert len(record.call_traces) == 1
    assert record.call_traces[0].status == "json_parse_exhausted"
    assert "json_parse_exhausted" in (record.error or "")


def test_caught_guard_failure_cannot_be_silently_treated_as_negative_finding() -> None:
    entry = {
        "id_": "e",
        "Question": "show names",
        "SQL": "SELECT name FROM t",
        "tables": {
            "table_names": ["t"],
            "tables": [
                {
                    "table_columns": ["name"],
                    "table_content": [["alpha"], ["alpha"], [""], ["alpha"]],
                }
            ],
        },
    }
    bank = SharedDetectorBank(gateway=_CaughtGuardFailureGateway())
    bank.agents[ErrorType.MISSING_VALUE] = _CatchingAnyFailureInvestigator()
    candidate = ProbeCandidate(
        ProbeKey("db", "t", "name", ErrorType.MISSING_VALUE),
        PolicyContext(PolicyName.OFFLINE),
        "test",
        True,
    )

    record = bank.run_probe(entry, candidate)

    assert record.status is ProbeStatus.FAILED
    assert record.usage.calls == 0
    assert len(record.call_failures) == 1
    assert record.call_failures[0].kind == "gateway_exception"
    assert record.call_failures[0].provider_attempts == 0
    assert len(record.call_traces) == 1
    assert record.call_traces[0].status == "gateway_exception"
    assert "reserved-cost ceiling reached" in (record.error or "")

"""Shared data types and an injectable, per-probe gateway for detector agents."""

from __future__ import annotations

import hashlib
import json
import re
import time
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field
from enum import StrEnum
from typing import Any, Protocol

from .policy_types import ProbeCallFailure, ProbeCallTrace, UsageRecord


class ColumnType(StrEnum):
    NUMERIC = "numeric"
    DATE = "date"
    STRING = "string"
    CATEGORICAL = "categorical"
    IDENTIFIER = "identifier"


class ColumnSemantics(StrEnum):
    NAME = "name"
    PHONE = "phone"
    DATE = "date"
    CODE = "code"
    DESCRIPTION = "description"
    ADDRESS = "address"
    AMOUNT = "amount"
    ID = "id"
    STATUS = "status"
    TIME = "time"
    GENERAL = "general"


@dataclass
class TableData:
    table_name: str
    columns: list[str]
    rows: list[list[Any]]
    entry_id: str


@dataclass
class ErrorFinding:
    table_name: str
    column: str | None
    description: str
    error_category: str
    suggested_fix: str
    row_indices: list[int] = field(default_factory=list)
    confidence: float | None = None


@dataclass(frozen=True)
class StepContext:
    question: str
    sql_fragment: str
    step_type: str
    filter_literals: dict[tuple[str, str], str]
    value_evidence_source: str = "plan_literal"


@dataclass
class DenoiseConfig:
    model_name: str = "gpt-5.4-mini-2026-03-17"
    max_preview_rows: int = 25
    max_retries: int = 3
    verbose: bool = False
    investigator_groups: list[str] | None = None
    step_context: StepContext | None = None
    investigator_categories: Any = None
    offline_question_aware: bool = False
    use_question_values: bool = True
    misfielded_llm: bool = True
    dedup_findings: bool = False
    aug_anchor_detection: bool = False
    aug_anchor_edit_max: int = 2
    aug_anchor_sem_threshold: float = 0.83
    aug_referential_flag: bool = False
    aug_embedding_consensus: bool = False
    aug_consensus_sem_threshold: float = 0.86
    aug_syntax_tau_override: float | None = None
    aug_value_corruption_min_freq_override: int | None = None
    oracle_er_mappings: Any = None
    oracle_er_reference: Any = None


ERROR_CATEGORIES = (
    "value_corruption",
    "syntax_violation",
    "missing_value",
    "misfielded_value",
    "entity_representation_synonym",
    "entity_representation_abbreviation",
    "entity_representation_embedded",
)


class LLMGateway(Protocol):
    def complete_json(
        self, prompt: str, model: str, system: str | None, max_retries: int
    ) -> tuple[Any, UsageRecord]: ...

    def embed(self, values: list[str], model: str) -> tuple[list[list[float]], UsageRecord]: ...


class LLMCallError(RuntimeError):
    """A provider call sequence failed after incurring zero or more metered calls."""

    def __init__(
        self,
        message: str,
        *,
        usage: UsageRecord,
        kind: str,
        provider_attempts: int,
    ) -> None:
        super().__init__(message)
        self.usage = usage
        self.kind = kind
        self.provider_attempts = provider_attempts


class DisabledLLMGateway:
    """Default gateway: deterministic stages run, but accidental paid calls fail closed."""

    def complete_json(
        self, prompt: str, model: str, system: str | None, max_retries: int
    ) -> tuple[Any, UsageRecord]:
        raise RuntimeError("no LLM gateway configured for this detector probe")

    def embed(self, values: list[str], model: str) -> tuple[list[list[float]], UsageRecord]:
        raise RuntimeError("no embedding gateway configured for this detector probe")


@dataclass
class ProbeCallLedger:
    usage: UsageRecord = field(default_factory=UsageRecord)
    failures: list[ProbeCallFailure] = field(default_factory=list)
    traces: list[ProbeCallTrace] = field(default_factory=list)

    def add(self, usage: UsageRecord) -> None:
        self.usage = self.usage + usage

    def record_failure(self, error: LLMCallError) -> None:
        self.failures.append(
            ProbeCallFailure(
                kind=error.kind,
                message=str(error),
                provider_attempts=error.provider_attempts,
            )
        )

    def record_trace(
        self,
        *,
        kind: str,
        request_material: str,
        status: str,
        usage: UsageRecord,
        provider_attempts: int,
        parsed_response: Any | None = None,
    ) -> None:
        self.traces.append(
            ProbeCallTrace(
                kind=kind,
                request_sha256=hashlib.sha256(request_material.encode("utf-8")).hexdigest(),
                status=status,
                usage=usage,
                provider_attempts=provider_attempts,
                parsed_response=parsed_response,
            )
        )


_GATEWAY: ContextVar[LLMGateway | None] = ContextVar("detector_gateway", default=None)
_PROMPT_SUFFIX: ContextVar[str] = ContextVar("probe_prompt_suffix", default="")
_LEDGER: ContextVar[ProbeCallLedger | None] = ContextVar("detector_ledger", default=None)


@contextmanager
def detector_call_context(
    gateway: LLMGateway, ledger: ProbeCallLedger, *, prompt_suffix: str = ""
) -> Iterator[None]:
    suffix_token = _PROMPT_SUFFIX.set(prompt_suffix)
    gateway_token = _GATEWAY.set(gateway)
    ledger_token = _LEDGER.set(ledger)
    try:
        yield
    finally:
        _LEDGER.reset(ledger_token)
        _PROMPT_SUFFIX.reset(suffix_token)
        _GATEWAY.reset(gateway_token)


def _llm_call_json(
    prompt: str,
    model: str,
    system: str | None = None,
    max_retries: int = 3,
) -> Any:
    # Include the actual evidence in both the request and its recorded fingerprint.
    prompt += _PROMPT_SUFFIX.get()
    gateway = _GATEWAY.get() or DisabledLLMGateway()
    ledger = _LEDGER.get()
    try:
        result, usage = gateway.complete_json(prompt, model, system, max_retries)
    except LLMCallError as error:
        if ledger is not None:
            ledger.add(error.usage)
            ledger.record_failure(error)
            ledger.record_trace(
                kind="chat_json",
                request_material=json.dumps(
                    {"prompt": prompt, "system": system, "model": model},
                    sort_keys=True,
                    ensure_ascii=False,
                ),
                status=error.kind,
                usage=error.usage,
                provider_attempts=error.provider_attempts,
            )
        raise
    except Exception as error:
        # Some failures happen before a provider attempt and therefore are not
        # LLMCallError instances.  The paid-run guard is the important example:
        # legacy detector agents catch that exception and return an empty result.
        # Persist it in the probe ledger first so the enclosing detector bank can
        # mark the probe failed instead of silently treating the empty fallback as
        # a valid negative finding.
        accounted = LLMCallError(
            f"{type(error).__name__}: {error}",
            usage=UsageRecord(),
            kind="gateway_exception",
            provider_attempts=0,
        )
        if ledger is not None:
            ledger.record_failure(accounted)
            ledger.record_trace(
                kind="chat_json",
                request_material=json.dumps(
                    {"prompt": prompt, "system": system, "model": model},
                    sort_keys=True,
                    ensure_ascii=False,
                ),
                status="gateway_exception",
                usage=accounted.usage,
                provider_attempts=0,
            )
        raise
    if ledger is not None:
        ledger.add(usage)
        ledger.record_trace(
            kind="chat_json",
            request_material=json.dumps(
                {"prompt": prompt, "system": system, "model": model},
                sort_keys=True,
                ensure_ascii=False,
            ),
            status="success",
            usage=usage,
            provider_attempts=max(1, int(usage.calls)),
            parsed_response=result,
        )
    return result


def get_embeddings(values: list[str], model: str) -> list[list[float]]:
    gateway = _GATEWAY.get() or DisabledLLMGateway()
    ledger = _LEDGER.get()
    try:
        result, usage = gateway.embed(values, model)
    except LLMCallError as error:
        if ledger is not None:
            ledger.add(error.usage)
            ledger.record_failure(error)
            ledger.record_trace(
                kind="embedding",
                request_material=json.dumps(
                    {"values": values, "model": model},
                    sort_keys=True,
                    ensure_ascii=False,
                ),
                status=error.kind,
                usage=error.usage,
                provider_attempts=error.provider_attempts,
            )
        raise
    except Exception as error:
        accounted = LLMCallError(
            f"{type(error).__name__}: {error}",
            usage=UsageRecord(),
            kind="gateway_exception",
            provider_attempts=0,
        )
        if ledger is not None:
            ledger.record_failure(accounted)
            ledger.record_trace(
                kind="embedding",
                request_material=json.dumps(
                    {"values": values, "model": model},
                    sort_keys=True,
                    ensure_ascii=False,
                ),
                status="gateway_exception",
                usage=accounted.usage,
                provider_attempts=0,
            )
        raise
    if ledger is not None:
        ledger.add(usage)
        ledger.record_trace(
            kind="embedding",
            request_material=json.dumps(
                {"values": values, "model": model},
                sort_keys=True,
                ensure_ascii=False,
            ),
            status="success",
            usage=usage,
            provider_attempts=max(1, int(usage.calls)),
            parsed_response={
                "vector_count": len(result),
                "dimensions": len(result[0]) if result else 0,
            },
        )
    return result


def cosine_similarity(first: list[float], second: list[float]) -> float:
    dot = sum(a * b for a, b in zip(first, second))
    norm_first = sum(a * a for a in first) ** 0.5
    norm_second = sum(b * b for b in second) ** 0.5
    return dot / (norm_first * norm_second) if norm_first and norm_second else 0.0


def _vlog(config: DenoiseConfig, header: str, body: str = "") -> None:
    if config.verbose:
        print(header)
        if body:
            print(body)


def extract_tables(entry: dict[str, Any]) -> list[TableData]:
    names = entry["tables"]["table_names"]
    return [
        TableData(
            table_name=str(name),
            columns=[str(column) for column in table["table_columns"]],
            rows=[list(row) for row in table["table_content"]],
            entry_id=str(entry["id_"]),
        )
        for name, table in zip(names, entry["tables"]["tables"], strict=True)
    ]


def _is_numeric(value: Any) -> bool:
    if isinstance(value, bool):
        return False
    try:
        float(str(value).replace(",", ""))
        return True
    except (TypeError, ValueError):
        return False


def _is_date(value: Any) -> bool:
    if not isinstance(value, str):
        return False
    from .corruptions import _parse_date

    return _parse_date(value) is not None


class _FallbackDateParser:
    """Small stdlib fallback used only when python-dateutil is unavailable."""

    @staticmethod
    def parse(value: str, *, fuzzy: bool = False, default: Any = None) -> Any:
        del fuzzy, default
        from datetime import datetime

        stripped = value.strip()
        formats = (
            "%Y-%m-%d",
            "%Y-%m-%d %H:%M:%S",
            "%m/%d/%Y",
            "%d/%m/%Y",
            "%Y/%m/%d",
            "%B %d, %Y",
            "%b %d, %Y",
        )
        for format_string in formats:
            try:
                return datetime.strptime(stripped, format_string)  # noqa: DTZ007
            except ValueError:
                continue
        try:
            return datetime.fromisoformat(stripped)
        except ValueError as error:
            raise ValueError(f"unsupported date {value!r}") from error


fallback_date_parser = _FallbackDateParser()


def detect_column_type(values: list[Any]) -> ColumnType:
    non_null = [value for value in values if value is not None and str(value).strip()]
    if not non_null:
        return ColumnType.STRING
    numeric_count = sum(_is_numeric(value) for value in non_null)
    if numeric_count / len(non_null) > 0.8:
        try:
            integers = [int(float(str(value).replace(",", ""))) for value in non_null]
            if len(integers) > 1 and len(set(integers)) == len(integers):
                return ColumnType.IDENTIFIER
        except (TypeError, ValueError):
            pass
        return ColumnType.NUMERIC
    if sum(_is_date(value) for value in non_null) / len(non_null) > 0.7:
        return ColumnType.DATE
    text = [str(value) for value in non_null]
    if len(set(text)) / len(text) < 0.3 and len(text) > 3:
        return ColumnType.CATEGORICAL
    if all(len(value) <= 2 for value in text) and len(set(text)) <= 10:
        return ColumnType.CATEGORICAL
    return ColumnType.STRING


def detect_column_semantics(
    column: str, values: list[Any], column_type: ColumnType
) -> ColumnSemantics:
    name = re.sub(r"([a-z])([A-Z])", r"\1 \2", column).replace("_", " ").casefold()
    if column_type is ColumnType.IDENTIFIER:
        return ColumnSemantics.ID
    if re.search(r"(^|\s)(id|key|number|num)(\s|$)", name) and column_type in {
        ColumnType.NUMERIC,
        ColumnType.IDENTIFIER,
    }:
        return ColumnSemantics.ID
    if column_type is ColumnType.DATE or re.search(r"date|timestamp|datetime", name):
        return ColumnSemantics.DATE
    if re.search(r"time|schedule|period|hour", name):
        return ColumnSemantics.TIME
    if re.search(r"phone|tel|fax|mobile|contact", name):
        return ColumnSemantics.PHONE
    if re.search(r"name|title|label", name) and column_type is ColumnType.STRING:
        return ColumnSemantics.NAME
    if re.search(r"address|addr|location|city|street", name):
        return ColumnSemantics.ADDRESS
    if re.search(r"amount|price|cost|balance|salary|value|credit|total|fee", name):
        return ColumnSemantics.AMOUNT
    if re.search(r"status|grade|result|decision|outcome|flag", name):
        return ColumnSemantics.STATUS
    if column_type is ColumnType.CATEGORICAL:
        return ColumnSemantics.STATUS
    if re.search(r"code|type|category|class|dept|section", name):
        return ColumnSemantics.CODE
    if re.search(r"desc|description|note|comment|remark|detail", name):
        return ColumnSemantics.DESCRIPTION
    return ColumnSemantics.GENERAL


class StaticJSONGateway:
    """Deterministic test gateway keyed by a caller-supplied response function."""

    def __init__(
        self,
        responder: Callable[[str, str | None], Any],
        *,
        embedding: Callable[[list[str]], list[list[float]]] | None = None,
    ) -> None:
        self.responder = responder
        self.embedding = embedding

    def complete_json(
        self, prompt: str, model: str, system: str | None, max_retries: int
    ) -> tuple[Any, UsageRecord]:
        started = time.perf_counter()
        result = self.responder(prompt, system)
        return result, UsageRecord(
            calls=1,
            prompt_tokens=max(1, len(prompt.split())),
            completion_tokens=max(1, len(json.dumps(result).split())),
            total_tokens=max(2, len(prompt.split()) + len(json.dumps(result).split())),
            latency_seconds=time.perf_counter() - started,
            model_id=model,
        )

    def embed(self, values: list[str], model: str) -> tuple[list[list[float]], UsageRecord]:
        if self.embedding is None:
            raise RuntimeError("static gateway has no embedding responder")
        started = time.perf_counter()
        result = self.embedding(values)
        return result, UsageRecord(
            calls=1,
            prompt_tokens=sum(max(1, len(value.split())) for value in values),
            total_tokens=sum(max(1, len(value.split())) for value in values),
            latency_seconds=time.perf_counter() - started,
            model_id=model,
        )

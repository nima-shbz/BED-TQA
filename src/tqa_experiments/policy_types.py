"""Shared types for budgeted detector policies."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from enum import StrEnum
from typing import Any

from .cells import CellRef
from .taxonomy import ErrorType


class PolicyName(StrEnum):
    OFFLINE = "offline"
    QUESTION_ONLY = "question_only"
    ONLINE = "online"
    HYBRID = "hybrid"


class PlanRole(StrEnum):
    JOIN = "join"
    FILTER = "filter"
    GROUP_AGGREGATE = "group_aggregate"
    ORDER = "order"
    PROJECTION = "projection"
    UNREFERENCED = "unreferenced"


ROLE_PRIORITY: Mapping[PlanRole, int] = {
    PlanRole.JOIN: 0,
    PlanRole.FILTER: 1,
    PlanRole.GROUP_AGGREGATE: 2,
    PlanRole.ORDER: 3,
    PlanRole.PROJECTION: 4,
    PlanRole.UNREFERENCED: 5,
}


class ProbeStatus(StrEnum):
    PROPOSED = "proposed"
    INAPPLICABLE = "inapplicable"
    SELECTED = "selected"
    EXECUTED = "executed"
    FAILED = "failed"
    BUDGET_EXCLUDED = "budget_excluded"


@dataclass(frozen=True, order=True)
class ColumnRef:
    table: str
    column: str

    def __post_init__(self) -> None:
        if not self.table or not self.column:
            raise ValueError("column coordinates must be non-empty")


@dataclass(frozen=True)
class PolicyContext:
    """Explicit context boundary passed to a detector.

    The complete benchmark entry is deliberately absent. This makes it impossible for
    an offline or question-only detector to read forbidden SQL fields accidentally.
    """

    policy: PolicyName
    question: str | None = None
    plan_fragment: str | None = None
    plan_role: PlanRole = PlanRole.UNREFERENCED
    literals: tuple[str, ...] = ()
    schema_links: tuple[ColumnRef, ...] = ()
    question_value_mentions: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if self.policy is PolicyName.OFFLINE and (
            self.question is not None
            or self.plan_fragment is not None
            or self.literals
            or self.schema_links
            or self.question_value_mentions
        ):
            raise ValueError("offline context cannot contain question or plan evidence")
        if self.policy is PolicyName.QUESTION_ONLY and (
            self.plan_fragment is not None or self.literals
        ):
            raise ValueError("question-only context cannot contain plan evidence")


@dataclass(frozen=True)
class ProbeKey:
    physical_source: str
    table: str
    column: str
    detector: ErrorType

    @property
    def column_ref(self) -> ColumnRef:
        return ColumnRef(self.table, self.column)


@dataclass(frozen=True)
class ProbeCandidate:
    key: ProbeKey
    context: PolicyContext
    applicability_reason: str
    applicable: bool
    column_rank: float = 0.0
    stable_tie_break: str = ""
    budget_partition: str = "shared"


@dataclass(frozen=True)
class UsageRecord:
    calls: float = 0.0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    reasoning_tokens: int = 0
    total_tokens: int = 0
    latency_seconds: float = 0.0
    monetary_cost_usd: float | None = None
    model_id: str | None = None

    def __add__(self, other: UsageRecord) -> UsageRecord:
        costs = (
            None
            if self.monetary_cost_usd is None and other.monetary_cost_usd is None
            else (self.monetary_cost_usd or 0.0) + (other.monetary_cost_usd or 0.0)
        )
        return UsageRecord(
            calls=self.calls + other.calls,
            prompt_tokens=self.prompt_tokens + other.prompt_tokens,
            completion_tokens=self.completion_tokens + other.completion_tokens,
            reasoning_tokens=self.reasoning_tokens + other.reasoning_tokens,
            total_tokens=self.total_tokens + other.total_tokens,
            latency_seconds=self.latency_seconds + other.latency_seconds,
            monetary_cost_usd=costs,
            model_id=self.model_id if self.model_id == other.model_id else None,
        )


@dataclass(frozen=True)
class ProbeCallFailure:
    """A provider-backed detector sub-call that did not yield a usable result."""

    kind: str
    message: str
    provider_attempts: int


@dataclass(frozen=True)
class ProbeCallTrace:
    """Auditable provider sub-call attached to exactly one detector probe."""

    kind: str
    request_sha256: str
    status: str
    usage: UsageRecord
    provider_attempts: int
    parsed_response: Any | None = None


@dataclass(frozen=True)
class DetectionFinding:
    cell: CellRef
    error_type: ErrorType
    confidence: float
    detector: ErrorType
    description: str = ""

    def __post_init__(self) -> None:
        if not 0.0 <= self.confidence <= 1.0:
            raise ValueError("finding confidence must be in [0, 1]")


@dataclass(frozen=True)
class ProbeRecord:
    candidate: ProbeCandidate
    status: ProbeStatus
    findings: tuple[DetectionFinding, ...] = ()
    usage: UsageRecord = UsageRecord()
    processed_cells: tuple[CellRef, ...] = ()
    processed_chunks: tuple[tuple[int, ...], ...] = ()
    chunk_usage: tuple[UsageRecord, ...] = ()
    cache_key: str | None = None
    cache_hit: bool = False
    error: str | None = None
    call_failures: tuple[ProbeCallFailure, ...] = ()
    call_traces: tuple[ProbeCallTrace, ...] = ()

    @property
    def consumes_budget(self) -> bool:
        return self.status in {ProbeStatus.EXECUTED, ProbeStatus.FAILED}


@dataclass(frozen=True)
class PolicyRun:
    policy: PolicyName
    entry_id: str
    physical_source: str
    budget: int
    proposed: tuple[ProbeCandidate, ...]
    records: tuple[ProbeRecord, ...]
    findings: tuple[DetectionFinding, ...]
    budget_split_alpha: float | None = None
    auxiliary_usage: UsageRecord = UsageRecord()
    metadata: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        used = sum(record.consumes_budget for record in self.records)
        if used > self.budget:
            raise ValueError(f"policy executed {used} probes under budget {self.budget}")

    @property
    def executed_probes(self) -> int:
        return sum(record.consumes_budget for record in self.records)

    @property
    def unused_budget(self) -> int:
        return self.budget - self.executed_probes

    @property
    def usage(self) -> UsageRecord:
        total = self.auxiliary_usage
        for record in self.records:
            total += record.usage
        return total

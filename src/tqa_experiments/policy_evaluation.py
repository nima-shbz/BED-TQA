"""Common oracle-repair and policy-evaluation metrics."""

from __future__ import annotations

from collections import Counter
from collections.abc import Iterable
from dataclasses import asdict, dataclass
from typing import Any

from .cells import CellRef
from .execution import execute_reference
from .oracle import restore_cells
from .conditions import FrozenCondition
from .policy_types import PolicyRun, ProbeRecord, ProbeStatus, UsageRecord
from .taxonomy import ALL_ERROR_TYPES


@dataclass(frozen=True)
class PRF:
    tp: int
    fp: int
    fn: int
    precision: float
    recall: float
    f1: float


def _prf(predicted: set[Any], truth: set[Any]) -> PRF:
    tp = len(predicted & truth)
    fp = len(predicted - truth)
    fn = len(truth - predicted)
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return PRF(tp, fp, fn, precision, recall, f1)


def _normalized_row(row: Iterable[Any]) -> tuple[str, ...]:
    values = []
    for value in row:
        if value is None:
            values.append("<null>")
            continue
        text = str(value).strip()
        try:
            number = float(text)
            text = str(int(number)) if number.is_integer() else f"{number:.12g}"
        except (TypeError, ValueError):
            pass
        values.append(text.casefold())
    return tuple(values)


def answer_scores(predicted: list[list[Any]], truth: list[list[Any]]) -> tuple[bool, float]:
    predicted_rows = Counter(_normalized_row(row) for row in predicted)
    truth_rows = Counter(_normalized_row(row) for row in truth)
    overlap = sum((predicted_rows & truth_rows).values())
    predicted_count = sum(predicted_rows.values())
    truth_count = sum(truth_rows.values())
    precision = overlap / predicted_count if predicted_count else float(not truth_count)
    recall = overlap / truth_count if truth_count else float(not predicted_count)
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return predicted_rows == truth_rows, f1


def _record_cost(record: ProbeRecord) -> tuple[float, str]:
    if record.usage.total_tokens > 0:
        return float(record.usage.total_tokens), "tokens"
    if record.usage.calls > 0:
        return float(record.usage.calls), "calls"
    return 1.0, "logical_probe"


def _processing_waste(records: Iterable[ProbeRecord], scope: set[CellRef]) -> tuple[float, str]:
    numerator = 0.0
    denominator = 0.0
    bases: set[str] = set()
    for record in records:
        if record.status not in {ProbeStatus.EXECUTED, ProbeStatus.FAILED}:
            continue
        if record.chunk_usage and any(
            usage.total_tokens > 0 or usage.calls > 0 for usage in record.chunk_usage
        ):
            for rows, usage in zip(record.processed_chunks, record.chunk_usage, strict=True):
                chunk_cells = {
                    CellRef(
                        record.candidate.key.table,
                        record.candidate.key.column,
                        row,
                    )
                    for row in rows
                }
                cost = float(usage.total_tokens or usage.calls)
                if not cost or not chunk_cells:
                    continue
                basis = "tokens" if usage.total_tokens else "calls"
                bases.add(basis)
                numerator += cost * len(chunk_cells - scope) / len(chunk_cells)
                denominator += cost
            continue
        cells = set(record.processed_cells)
        if not cells:
            continue
        cost, basis = _record_cost(record)
        bases.add(basis)
        numerator += cost * len(cells - scope) / len(cells)
        denominator += cost
    basis_label = next(iter(bases)) if len(bases) == 1 else "mixed"
    return (numerator / denominator if denominator else 0.0), basis_label


@dataclass(frozen=True)
class PolicyEvaluation:
    suite_id: str
    policy: str
    budget: int
    executed_probes: int
    unused_budget: int
    exact_match: bool
    tuple_f1: float
    table_wide_typed: PRF
    scope_typed: PRF
    per_type_table_wide: dict[str, PRF]
    per_type_scope: dict[str, PRF]
    macro_typed_f1: float
    macro_applicable_typed_f1: float
    answer_scope_recall: float | None
    dependency_role_recall: dict[str, float]
    probe_waste: float
    processing_waste: float
    processing_waste_cost_basis: str
    finding_waste: float
    repaired_corrupted_cells: int
    usage: UsageRecord
    failure_count: int
    llm_failure_count: int
    failed_provider_attempts: int
    cache_hit_count: int
    budget_partition_usage: dict[str, UsageRecord]
    probe_allocation_by_role: dict[str, int]
    probe_allocation_by_detector: dict[str, int]
    probe_allocation_by_partition: dict[str, int]

    def as_dict(self) -> dict[str, Any]:
        return asdict(self)


def evaluate_policy_run(condition: FrozenCondition, run: PolicyRun) -> PolicyEvaluation:
    if run.entry_id != condition.entry_id or run.physical_source != condition.physical_source:
        raise ValueError("policy run and benchmark condition do not identify the same source")
    predicted_typed = {(finding.cell, finding.error_type) for finding in run.findings}
    truth_typed = {(change.cell, change.error_type) for change in condition.changes}
    scope = set(condition.answer_scope)
    scope_predicted = {pair for pair in predicted_typed if pair[0] in scope}
    scope_truth = {pair for pair in truth_typed if pair[0] in scope}
    table_wide = _prf(predicted_typed, truth_typed)
    scope_metrics = _prf(scope_predicted, scope_truth)

    per_type_table: dict[str, PRF] = {}
    per_type_scope: dict[str, PRF] = {}
    for error_type in ALL_ERROR_TYPES:
        predicted = {cell for cell, label in predicted_typed if label is error_type}
        truth = {cell for cell, label in truth_typed if label is error_type}
        per_type_table[error_type.value] = _prf(predicted, truth)
        per_type_scope[error_type.value] = _prf(predicted & scope, truth & scope)
    macro_f1 = sum(metric.f1 for metric in per_type_table.values()) / len(ALL_ERROR_TYPES)
    applicable_types = condition.applicable_error_types or ALL_ERROR_TYPES
    macro_applicable_f1 = sum(
        per_type_table[error_type.value].f1 for error_type in applicable_types
    ) / len(applicable_types)

    flagged = {finding.cell for finding in run.findings}
    repaired, repaired_cells = restore_cells(condition.dirty_entry, condition.clean_entry, flagged)
    predicted_answer = execute_reference(repaired)
    clean_answer = execute_reference(condition.clean_entry)
    exact, tuple_f1 = answer_scores(predicted_answer, clean_answer)

    truth_cells = {change.cell for change in condition.changes}
    scoped_truth_cells = truth_cells & scope
    answer_scope_recall = (
        len(flagged & scoped_truth_cells) / len(scoped_truth_cells) if scoped_truth_cells else None
    )
    role_recall: dict[str, float] = {}
    for role in ("gating", "value", "output"):
        role_truth = {
            change.cell
            for change in condition.changes
            if role in condition.scope_roles.get(change.cell, frozenset())
        }
        role_recall[role] = len(flagged & role_truth) / len(role_truth) if role_truth else 1.0

    executed = [
        record
        for record in run.records
        if record.status in {ProbeStatus.EXECUTED, ProbeStatus.FAILED}
    ]
    wasted_probes = sum(
        not any(
            cell.table == record.candidate.key.table and cell.column == record.candidate.key.column
            for cell in scope
        )
        for record in executed
    )
    probe_waste = wasted_probes / len(executed) if executed else 0.0
    processing_waste, cost_basis = _processing_waste(executed, scope)
    finding_waste = len(flagged - scope) / len(flagged) if flagged else 0.0

    partition_usage: dict[str, UsageRecord] = {}
    for record in executed:
        partition = record.candidate.budget_partition
        partition_usage[partition] = partition_usage.get(partition, UsageRecord()) + record.usage
    role_allocation = Counter(record.candidate.context.plan_role.value for record in executed)
    detector_allocation = Counter(record.candidate.key.detector.value for record in executed)
    partition_allocation = Counter(record.candidate.budget_partition for record in executed)
    return PolicyEvaluation(
        suite_id=condition.suite_id,
        policy=run.policy.value,
        budget=run.budget,
        executed_probes=run.executed_probes,
        unused_budget=run.unused_budget,
        exact_match=exact,
        tuple_f1=tuple_f1,
        table_wide_typed=table_wide,
        scope_typed=scope_metrics,
        per_type_table_wide=per_type_table,
        per_type_scope=per_type_scope,
        macro_typed_f1=macro_f1,
        macro_applicable_typed_f1=macro_applicable_f1,
        answer_scope_recall=answer_scope_recall,
        dependency_role_recall=role_recall,
        probe_waste=probe_waste,
        processing_waste=processing_waste,
        processing_waste_cost_basis=cost_basis,
        finding_waste=finding_waste,
        repaired_corrupted_cells=len(repaired_cells & truth_cells),
        usage=run.usage,
        failure_count=sum(record.status is ProbeStatus.FAILED for record in run.records),
        llm_failure_count=sum(len(record.call_failures) for record in run.records),
        failed_provider_attempts=sum(
            failure.provider_attempts
            for record in run.records
            for failure in record.call_failures
        ),
        cache_hit_count=sum(record.cache_hit for record in run.records),
        budget_partition_usage=partition_usage,
        probe_allocation_by_role=dict(sorted(role_allocation.items())),
        probe_allocation_by_detector=dict(sorted(detector_allocation.items())),
        probe_allocation_by_partition=dict(sorted(partition_allocation.items())),
    )


def amortized_usage(run: PolicyRun, reuse: int) -> UsageRecord:
    """Return per-query usage at workload reuse factor ``A``."""

    if reuse < 1:
        raise ValueError("reuse must be at least one")
    if run.policy.value == "offline":
        return _scale_usage(run.usage, 1 / reuse)
    if run.policy.value != "hybrid":
        return run.usage
    offline = UsageRecord()
    online = run.auxiliary_usage
    for record in run.records:
        if record.candidate.budget_partition == "structural_offline":
            offline += record.usage
        else:
            online += record.usage
    return _scale_usage(offline, 1 / reuse) + online


def _scale_usage(usage: UsageRecord, factor: float) -> UsageRecord:
    return UsageRecord(
        calls=usage.calls * factor,
        prompt_tokens=round(usage.prompt_tokens * factor),
        completion_tokens=round(usage.completion_tokens * factor),
        reasoning_tokens=round(usage.reasoning_tokens * factor),
        total_tokens=round(usage.total_tokens * factor),
        latency_seconds=usage.latency_seconds * factor,
        monetary_cost_usd=(
            usage.monetary_cost_usd * factor if usage.monetary_cost_usd is not None else None
        ),
        model_id=usage.model_id,
    )

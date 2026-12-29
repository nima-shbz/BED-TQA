"""Nested-budget replay and unique realized-cost accounting."""

from __future__ import annotations

import hashlib
import json
import math
from collections import Counter
from collections.abc import Iterable, Mapping
from dataclasses import asdict, dataclass, replace
from typing import Any

from .policy_types import (
    PolicyName,
    PolicyRun,
    ProbeRecord,
    ProbeStatus,
    UsageRecord,
)


def _record_identity(record: ProbeRecord) -> str:
    if record.cache_key:
        return record.cache_key
    candidate = record.candidate
    payload = {
        "source": candidate.key.physical_source,
        "table": candidate.key.table,
        "column": candidate.key.column,
        "detector": candidate.key.detector.value,
        "context": asdict(candidate.context),
    }
    return hashlib.sha256(
        json.dumps(payload, sort_keys=True, default=str).encode()
    ).hexdigest()


def _executed(records: Iterable[ProbeRecord]) -> list[ProbeRecord]:
    return [
        record
        for record in records
        if record.status in {ProbeStatus.EXECUTED, ProbeStatus.FAILED}
    ]


def _partition_caps(run: PolicyRun, budget: int) -> Mapping[str, int]:
    if run.policy is not PolicyName.HYBRID:
        return {"__all__": budget}
    if run.budget_split_alpha is None:
        raise ValueError("hybrid run has no alpha")
    structural = math.floor(run.budget_split_alpha * budget)
    return {
        "structural_offline": structural,
        "semantic_online": budget - structural,
    }


def truncate_policy_run(run: PolicyRun, budget: int) -> PolicyRun:
    """Derive a smaller nested budget without executing a detector again."""

    if budget < 0 or budget > run.budget:
        raise ValueError(f"nested budget must be in [0, {run.budget}]")
    caps = _partition_caps(run, budget)
    selected: list[ProbeRecord] = []
    counts: Counter[str] = Counter()
    for record in _executed(run.records):
        partition = (
            record.candidate.budget_partition
            if run.policy is PolicyName.HYBRID
            else "__all__"
        )
        if counts[partition] >= caps[partition]:
            continue
        selected.append(record)
        counts[partition] += 1
    selected_keys = {record.candidate.key for record in selected}
    original_by_key = {record.candidate.key: record for record in run.records}
    records: list[ProbeRecord] = []
    for candidate in run.proposed:
        original = original_by_key.get(candidate.key)
        if not candidate.applicable:
            records.append(
                original
                if original is not None
                else ProbeRecord(candidate, ProbeStatus.INAPPLICABLE)
            )
        elif candidate.key not in selected_keys:
            records.append(ProbeRecord(candidate, ProbeStatus.BUDGET_EXCLUDED))
    records.extend(selected)
    metadata = dict(run.metadata)
    if run.policy is PolicyName.HYBRID:
        metadata.update(
            {
                "structural_budget": caps["structural_offline"],
                "semantic_budget": caps["semantic_online"],
            }
        )
    return replace(
        run,
        budget=budget,
        records=tuple(records),
        findings=tuple(finding for record in selected for finding in record.findings),
        metadata=metadata,
    )


@dataclass(frozen=True)
class UniqueUsage:
    usage: UsageRecord
    usage_by_partition: Mapping[str, UsageRecord]
    unique_probes: int
    duplicate_probe_records: int
    auxiliary_runs: int

    def as_dict(self) -> dict[str, Any]:
        return {
            "usage": asdict(self.usage),
            "usage_by_partition": {
                key: asdict(value) for key, value in sorted(self.usage_by_partition.items())
            },
            "unique_probes": self.unique_probes,
            "duplicate_probe_records": self.duplicate_probe_records,
            "auxiliary_runs": self.auxiliary_runs,
        }


def unique_realized_usage(runs: Iterable[PolicyRun]) -> UniqueUsage:
    """Sum each provider-backed probe once, even when a workload cache reuses it."""

    total = UsageRecord()
    by_partition: dict[str, UsageRecord] = {}
    seen: set[str] = set()
    duplicates = 0
    auxiliary_runs = 0
    for run in runs:
        if run.auxiliary_usage != UsageRecord():
            total += run.auxiliary_usage
            by_partition["auxiliary"] = (
                by_partition.get("auxiliary", UsageRecord()) + run.auxiliary_usage
            )
            auxiliary_runs += 1
        for record in _executed(run.records):
            identity = _record_identity(record)
            if identity in seen:
                duplicates += 1
                continue
            seen.add(identity)
            total += record.usage
            partition = record.candidate.budget_partition
            by_partition[partition] = (
                by_partition.get(partition, UsageRecord()) + record.usage
            )
    return UniqueUsage(total, by_partition, len(seen), duplicates, auxiliary_runs)


def per_query_usage(usage: UsageRecord, reuse: int) -> dict[str, Any]:
    if reuse < 1:
        raise ValueError("reuse must be positive")
    return {
        "calls": usage.calls / reuse,
        "prompt_tokens": usage.prompt_tokens / reuse,
        "completion_tokens": usage.completion_tokens / reuse,
        "reasoning_tokens": usage.reasoning_tokens / reuse,
        "total_tokens": usage.total_tokens / reuse,
        "latency_seconds": usage.latency_seconds / reuse,
        "monetary_cost_usd": (
            usage.monetary_cost_usd / reuse
            if usage.monetary_cost_usd is not None
            else None
        ),
        "model_id": usage.model_id,
    }

#!/usr/bin/env python3
"""Compare policy probe allocation without making provider calls."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

from tqa_experiments.benchmark import FrozenBenchmark
from tqa_experiments.policies import OfflinePolicy, OnlinePolicy, QuestionOnlyPolicy
from tqa_experiments.policy_types import (
    PolicyRun,
    ProbeCandidate,
    ProbeRecord,
    ProbeStatus,
)

HERE = Path(__file__).resolve().parent


@dataclass
class RecordingBank:
    """A policy-compatible bank that records selected probes without detection calls."""

    seen: list[ProbeCandidate] = field(default_factory=list)

    def applicability(self, entry, table, column, detector):  # noqa: ANN001
        del entry, table, column, detector
        return True, "synthetic_example"

    def run_probe(self, entry, candidate):  # noqa: ANN001
        del entry
        self.seen.append(candidate)
        return ProbeRecord(candidate, ProbeStatus.EXECUTED)


def load_entry() -> dict:
    benchmark = FrozenBenchmark(HERE / "mini_benchmark")
    return benchmark.load(benchmark.suite_ids("mixed")[0]).dirty_entry


def run_policy_demo(entry: dict | None = None) -> dict[str, PolicyRun]:
    """Run all policies with the same database-column budget."""

    entry = entry or load_entry()
    budget = sum(len(table["table_columns"]) for table in entry["tables"]["tables"])
    common = {
        "entry_id": entry["id_"],
        "physical_source": "synthetic-db",
        "budget": budget,
    }
    policies = {
        "offline": OfflinePolicy(RecordingBank()),
        "question_only": QuestionOnlyPolicy(RecordingBank()),
        "online": OnlinePolicy(RecordingBank()),
    }
    runs: dict[str, PolicyRun] = {}
    for name, policy in policies.items():
        runs[name] = (
            policy.run(entry, **common)
            if name == "offline"
            else policy.run(
                entry,
                question=entry["Question"],
                **({"repair": lambda state, flags: None} if name == "online" else {}),
                **common,
            )
        )
    return runs


def selected_probe_rows(run: PolicyRun) -> list[dict[str, str]]:
    """Return compact, serializable details for probes that consumed budget."""

    return [
        {
            "table": record.candidate.key.table,
            "column": record.candidate.key.column,
            "detector": record.candidate.key.detector.value,
            "plan_role": record.candidate.context.plan_role.value,
        }
        for record in run.records
        if record.status is ProbeStatus.EXECUTED
    ]


def main() -> None:
    runs = run_policy_demo()
    for name, run in runs.items():
        probes = selected_probe_rows(run)
        print(f"\n{name}: {run.executed_probes}/{run.budget} probes")
        for probe in probes:
            print(
                f"- {probe['table']}.{probe['column']} / {probe['detector']} "
                f"(role={probe['plan_role']})"
            )


if __name__ == "__main__":
    main()

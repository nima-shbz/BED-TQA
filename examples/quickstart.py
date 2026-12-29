#!/usr/bin/env python3
"""No-network demonstration of corruption, restoration, and policy allocation."""

from __future__ import annotations

import json
import random
from dataclasses import dataclass, field
from pathlib import Path

from tqa_experiments.cells import CellRef
from tqa_experiments.corruptions import apply_cell_corruption
from tqa_experiments.oracle import restore_ground_truth, validate_change_records
from tqa_experiments.policies import OfflinePolicy, OnlinePolicy, QuestionOnlyPolicy
from tqa_experiments.policy_types import ProbeCandidate, ProbeRecord, ProbeStatus
from tqa_experiments.taxonomy import ErrorType

ROOT = Path(__file__).resolve().parent


@dataclass
class RecordingBank:
    """Policy-compatible detector bank that records probes without provider calls."""

    seen: list[ProbeCandidate] = field(default_factory=list)

    def applicability(self, entry, table, column, detector):  # noqa: ANN001
        del entry, table, column, detector
        return True, "quickstart"

    def run_probe(self, entry, candidate):  # noqa: ANN001
        del entry
        self.seen.append(candidate)
        return ProbeRecord(candidate, ProbeStatus.EXECUTED)


def load_entry() -> dict:
    return json.loads((ROOT / "sample_entry.json").read_text(encoding="utf-8"))


def selected_columns(run) -> list[str]:  # noqa: ANN001
    return sorted(
        {
            record.candidate.key.column
            for record in run.records
            if record.status is ProbeStatus.EXECUTED
        }
    )


def main() -> None:
    clean = load_entry()
    dirty, change = apply_cell_corruption(
        clean,
        CellRef("customers", "city", 1),
        ErrorType.TYPOGRAPHICAL_CORRUPTION,
        rng=random.Random(1701),
    )
    validate_change_records(clean, dirty, [change])
    restored, restored_cells = restore_ground_truth(dirty, clean, [change])
    assert restored == clean
    assert restored_cells == frozenset({change.cell})

    columns = sum(len(table["table_columns"]) for table in clean["tables"]["tables"])
    question = clean["Question"]
    common = {
        "entry_id": clean["id_"],
        "physical_source": "synthetic-db",
        "budget": columns,
    }
    policies = {
        "offline": OfflinePolicy(RecordingBank()),
        "question_only": QuestionOnlyPolicy(RecordingBank()),
        "online": OnlinePolicy(RecordingBank()),
    }

    print(f"clean value: {change.clean_value!r}")
    print(f"corrupted value: {change.corrupted_value!r}")
    print(f"oracle restoration verified: {restored == clean}")
    print(f"shared probe budget: {columns}\n")

    for name, policy in policies.items():
        if name == "offline":
            run = policy.run(dirty, **common)
        else:
            run = policy.run(
                dirty,
                question=question,
                **({"repair": lambda state, flags: None} if name == "online" else {}),
                **common,
            )
        print(f"{name:13s} executed={run.executed_probes} columns={selected_columns(run)}")


if __name__ == "__main__":
    main()

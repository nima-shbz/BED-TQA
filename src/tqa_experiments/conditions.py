"""Read-only loader for frozen benchmark artifacts."""

from __future__ import annotations

import copy
import json
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

from .cells import CellRef, ChangeRecord
from .entries import set_cell_value
from .oracle import validate_change_records
from .provenance import Scope, compute_answer_scope
from .taxonomy import ErrorType

SuiteKind = Literal["mixed", "single_error"]


def _jsonl(path: Path) -> list[dict[str, Any]]:
    with path.open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def _change(row: dict[str, Any]) -> ChangeRecord:
    return ChangeRecord(
        entry_id=str(row["entry_id"]),
        cell=CellRef(str(row["table"]), str(row["column"]), int(row["row"])),
        error_type=ErrorType(str(row["error_type"])),
        clean_value=row["clean_value"],
        corrupted_value=row["corrupted_value"],
        scope=row.get("scope"),
        dependency_role=row.get("dependency_role"),
        generator_id=row.get("generator_id"),
    )


@dataclass(frozen=True)
class FrozenCondition:
    suite_id: str
    suite_kind: SuiteKind
    dataset: str
    benchmark_seed: int
    entry_id: str
    physical_source: str
    scale: str
    clean_entry: dict[str, Any]
    dirty_entry: dict[str, Any]
    changes: tuple[ChangeRecord, ...]
    answer_scope: frozenset[CellRef]
    scope_roles: dict[CellRef, frozenset[str]]
    clean_control: bool
    single_error_type: ErrorType | None = None
    total_cells: int = 0
    applicable_error_types: tuple[ErrorType, ...] = ()


class FrozenBenchmark:
    """Indexes manifests once and materializes conditions without changing artifacts."""

    def __init__(self, root: str | Path) -> None:
        self.root = Path(root)
        required = {
            "clean_entries.jsonl",
            "clean_master_manifest.jsonl",
            "mixed_suite_manifest.jsonl",
            "mixed_change_log.jsonl",
            "single_error_suite_manifest.jsonl",
            "single_error_change_log.jsonl",
        }
        missing = sorted(name for name in required if not (self.root / name).is_file())
        if missing:
            raise FileNotFoundError(f"incomplete frozen benchmark: {missing}")

        clean_rows = _jsonl(self.root / "clean_entries.jsonl")
        self._clean = {
            (str(row["dataset"]), str(row["entry_id"])): row["entry"] for row in clean_rows
        }
        master_rows = _jsonl(self.root / "clean_master_manifest.jsonl")
        self._master = {
            (str(row["dataset"]), int(row["benchmark_seed"]), str(row["entry_id"])): row
            for row in master_rows
        }
        self._manifests = {
            "mixed": _jsonl(self.root / "mixed_suite_manifest.jsonl"),
            "single_error": _jsonl(self.root / "single_error_suite_manifest.jsonl"),
        }
        self._changes: dict[SuiteKind, dict[tuple[str, str], list[dict[str, Any]]]] = {}
        for kind, filename in (
            ("mixed", "mixed_change_log.jsonl"),
            ("single_error", "single_error_change_log.jsonl"),
        ):
            by_operation: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
            for row in _jsonl(self.root / filename):
                operation_id = str(row["operation_id"])
                key = (str(row["suite_id"]), operation_id)
                by_operation[key].append(row)
            self._changes[kind] = dict(by_operation)

    def manifests(self, suite_kind: SuiteKind) -> tuple[dict[str, Any], ...]:
        return tuple(self._manifests[suite_kind])

    def suite_ids(self, suite_kind: SuiteKind) -> tuple[str, ...]:
        return tuple(str(row["suite_id"]) for row in self._manifests[suite_kind])

    def load(self, suite_id: str, *, validate: bool = True) -> FrozenCondition:
        rows = [
            (kind, row)
            for kind, manifests in self._manifests.items()
            for row in manifests
            if row["suite_id"] == suite_id
        ]
        if len(rows) != 1:
            raise KeyError(f"expected one manifest for {suite_id!r}, found {len(rows)}")
        kind, manifest = rows[0]
        dataset = str(manifest["dataset"])
        seed = int(manifest["benchmark_seed"])
        item_id = str(manifest["entry_id"])
        clean = copy.deepcopy(self._clean[(dataset, item_id)])
        dirty = copy.deepcopy(clean)
        changes = tuple(
            _change(row)
            for operation_id in manifest["operation_ids"]
            for row in self._changes[kind][(suite_id, str(operation_id))]
        )
        for change in changes:
            set_cell_value(dirty, change.cell, change.corrupted_value)
        if validate:
            validate_change_records(clean, dirty, changes)
        raw_scope: Scope = compute_answer_scope(clean, validate=validate)
        all_scope = frozenset(CellRef(*cell) for cell in raw_scope.all_cells())
        roles = {CellRef(*cell): raw_scope.roles_for(cell) for cell in raw_scope.all_cells()}
        master = self._master[(dataset, seed, item_id)]
        single_type = manifest.get("error_type")
        return FrozenCondition(
            suite_id=suite_id,
            suite_kind=kind,
            dataset=dataset,
            benchmark_seed=seed,
            entry_id=item_id,
            physical_source=str(master["physical_source"]),
            scale=str(master["scale"]),
            clean_entry=clean,
            dirty_entry=dirty,
            changes=changes,
            answer_scope=all_scope,
            scope_roles=roles,
            clean_control=bool(manifest["clean_control"]),
            single_error_type=ErrorType(single_type) if single_type else None,
            total_cells=int(master["total_cells"]),
            applicable_error_types=tuple(
                ErrorType(value) for value in master["applicable_error_types"]
            ),
        )

    def counts(self) -> dict[str, Any]:
        by_dataset: dict[str, int] = defaultdict(int)
        for dataset, _ in self._clean:
            by_dataset[dataset] += 1
        return {
            "clean_entries": len(self._clean),
            "clean_entries_by_dataset": dict(sorted(by_dataset.items())),
            "mixed_conditions": len(self._manifests["mixed"]),
            "single_error_conditions": len(self._manifests["single_error"]),
        }

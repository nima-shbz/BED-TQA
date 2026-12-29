"""Deterministic, bounded-memory sampling for semantic calibration."""

from __future__ import annotations

import argparse
import hashlib
import heapq
import json
import re
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, Mapping

from .candidates import candidate_inventory
from .cells import CellRef
from .entries import cell_value, entry_id
from .profiling import profile_entry
from .screening import ScopeTimeout, validated_scope
from .taxonomy import ErrorType


SEMANTIC_TYPES = (
    ErrorType.SYNONYMOUS_REPRESENTATION,
    ErrorType.ABBREVIATED_REPRESENTATION,
)


@dataclass(frozen=True)
class SamplingCandidate:
    source_path: str
    dataset: str
    partition: str
    entry_id: str
    cell: CellRef
    error_type: ErrorType
    clean_value: str
    scope: str
    role: str | None
    structural_type: str
    semantic_type: str
    priority: int

    @property
    def normalized_clean_value(self) -> str:
        return re.sub(r"\s+", " ", self.clean_value.strip().casefold())

    def as_dict(self) -> dict[str, Any]:
        return {
            "source_path": self.source_path,
            "dataset": self.dataset,
            "partition": self.partition,
            "entry_id": self.entry_id,
            "table": self.cell.table,
            "column": self.cell.column,
            "row": self.cell.row,
            "error_type": self.error_type.value,
            "clean_value": self.clean_value,
            "scope": self.scope,
            "role": self.role,
            "structural_type": self.structural_type,
            "semantic_type": self.semantic_type,
        }


def _priority(seed: int, *parts: object) -> int:
    material = "\x1f".join((str(seed), *(str(part) for part in parts)))
    return int.from_bytes(hashlib.sha256(material.encode()).digest(), "big")


def _exclusion_key(error: Exception) -> str:
    if isinstance(error, ScopeTimeout):
        return "timeout"
    message = str(error)
    if "disagrees with SQLite" in message:
        return "interpreter_answer_disagreement"
    if "derived table" in message:
        return "derived_table"
    if "SELECT list" in message:
        return "subquery_in_select_list"
    if "no base table" in message:
        return "no_base_table"
    return type(error).__name__


def _push_pool(
    pools: dict[tuple[str, str, str | None], list[tuple[int, int, SamplingCandidate]]],
    key: tuple[str, str, str | None],
    candidate: SamplingCandidate,
    limit: int,
    serial: int,
) -> None:
    heap = pools.setdefault(key, [])
    item = (-candidate.priority, serial, candidate)
    if len(heap) < limit:
        heapq.heappush(heap, item)
    elif candidate.priority < -heap[0][0]:
        heapq.heapreplace(heap, item)


def collect_partition_pool(
    entries: Iterable[dict[str, Any]],
    *,
    source_path: str,
    dataset: str,
    partition: str,
    seed: int,
    pool_limit: int,
    timeout_seconds: float,
) -> tuple[dict[tuple[str, str, str | None], list[SamplingCandidate]], dict[str, Any]]:
    raw_pools: dict[
        tuple[str, str, str | None], list[tuple[int, int, SamplingCandidate]]
    ] = {}
    counts: Counter[tuple[str, str, str | None]] = Counter()
    exclusions: Counter[str] = Counter()
    retained_entries = 0
    serial = 0
    for entry in entries:
        try:
            scope = validated_scope(entry, timeout_seconds)
        except Exception as error:
            exclusions[_exclusion_key(error)] += 1
            continue
        retained_entries += 1
        profiles = profile_entry(entry)
        inventory = candidate_inventory(entry, profiles, collect_misfield_pairs=False)
        scope_cells = scope.all_cells()
        current_entry_id = entry_id(entry)
        for error_type in SEMANTIC_TYPES:
            for cell in inventory.cells_by_type[error_type]:
                cell_tuple = cell.as_tuple()
                if cell_tuple in scope_cells:
                    scope_name = "answer_supporting"
                    role = scope.primary_role(cell_tuple)
                    if role is None:
                        raise AssertionError(f"scope cell lacks a dependency role: {cell}")
                else:
                    scope_name = "distractor"
                    role = None
                profile = profiles[(cell.table, cell.column)]
                clean = str(cell_value(entry, cell))
                candidate = SamplingCandidate(
                    source_path=source_path,
                    dataset=dataset,
                    partition=partition,
                    entry_id=current_entry_id,
                    cell=cell,
                    error_type=error_type,
                    clean_value=clean,
                    scope=scope_name,
                    role=role,
                    structural_type=profile.structural_type.value,
                    semantic_type=profile.semantic_type.value,
                    priority=_priority(
                        seed,
                        partition,
                        error_type.value,
                        current_entry_id,
                        cell.table,
                        cell.column,
                        cell.row,
                    ),
                )
                key = (error_type.value, scope_name, role)
                counts[key] += 1
                _push_pool(raw_pools, key, candidate, pool_limit, serial)
                serial += 1
    pools = {
        key: sorted((item[2] for item in heap), key=lambda row: row.priority)
        for key, heap in raw_pools.items()
    }
    report = {
        "retained_entries": retained_entries,
        "excluded_entries": dict(sorted(exclusions.items())),
        "opportunities": [
            {
                "error_type": key[0],
                "scope": key[1],
                "role": key[2],
                "count": value,
                "bounded_pool_count": len(pools[key]),
            }
            for key, value in sorted(counts.items(), key=lambda item: str(item[0]))
        ],
    }
    return pools, report


def _choose(
    candidates: Iterable[SamplingCandidate],
    quota: int,
    used_entries: set[str],
    used_values: set[str],
) -> list[SamplingCandidate]:
    selected: list[SamplingCandidate] = []
    for candidate in sorted(candidates, key=lambda row: row.priority):
        if len(selected) >= quota:
            break
        if candidate.entry_id in used_entries:
            continue
        if candidate.normalized_clean_value in used_values:
            continue
        selected.append(candidate)
        used_entries.add(candidate.entry_id)
        used_values.add(candidate.normalized_clean_value)
    return selected


def select_partition(
    pools: Mapping[tuple[str, str, str | None], list[SamplingCandidate]],
    *,
    target_quota: int,
    distractor_quota: int,
) -> tuple[list[SamplingCandidate], list[dict[str, Any]]]:
    selected: list[SamplingCandidate] = []
    underfill: list[dict[str, Any]] = []
    for error_type in SEMANTIC_TYPES:
        used_entries: set[str] = set()
        used_values: set[str] = set()
        type_name = error_type.value
        target: list[SamplingCandidate] = []
        role_names = sorted(
            {
                key[2]
                for key in pools
                if key[0] == type_name and key[1] == "answer_supporting" and key[2]
            }
        )
        # Guarantee role coverage when the quota permits it, then fill by seeded priority.
        for role in role_names[:target_quota]:
            target.extend(
                _choose(
                    pools.get((type_name, "answer_supporting", role), ()),
                    1,
                    used_entries,
                    used_values,
                )
            )
        target_candidates = [
            candidate
            for key, rows in pools.items()
            if key[0] == type_name and key[1] == "answer_supporting"
            for candidate in rows
        ]
        target.extend(
            _choose(
                target_candidates,
                target_quota - len(target),
                used_entries,
                used_values,
            )
        )
        distractor = _choose(
            pools.get((type_name, "distractor", None), ()),
            distractor_quota,
            used_entries,
            used_values,
        )
        selected.extend(target)
        selected.extend(distractor)
        for scope_name, requested, realized in (
            ("answer_supporting", target_quota, len(target)),
            ("distractor", distractor_quota, len(distractor)),
        ):
            if realized < requested:
                underfill.append(
                    {
                        "error_type": type_name,
                        "scope": scope_name,
                        "requested": requested,
                        "realized": realized,
                    }
                )
    return selected, underfill


def build_sample(config: Mapping[str, Any], root: Path) -> dict[str, Any]:
    sampling = config["sampling"]
    seed = int(sampling["seed"])
    target_quota = int(sampling["per_partition_per_type"]["answer_supporting"])
    distractor_quota = int(sampling["per_partition_per_type"]["distractor"])
    multiplier = int(sampling["candidate_pool_multiplier"])
    if min(target_quota, distractor_quota, multiplier) <= 0:
        raise ValueError("sampling quotas and pool multiplier must be positive")
    pool_limit = (target_quota + distractor_quota) * multiplier
    selected: list[SamplingCandidate] = []
    partition_reports: list[dict[str, Any]] = []
    all_underfill: list[dict[str, Any]] = []
    for source in sampling["source_partitions"]:
        path = root / str(source["path"])
        entries = json.loads(path.read_text())
        pools, report = collect_partition_pool(
            entries,
            source_path=str(source["path"]),
            dataset=str(source["dataset"]),
            partition=str(source["partition"]),
            seed=seed,
            pool_limit=pool_limit,
            timeout_seconds=float(sampling["scope_timeout_seconds"]),
        )
        partition_selected, underfill = select_partition(
            pools,
            target_quota=target_quota,
            distractor_quota=distractor_quota,
        )
        selected.extend(partition_selected)
        for row in underfill:
            all_underfill.append({"partition": source["partition"], **row})
        report.update(
            {
                "dataset": source["dataset"],
                "partition": source["partition"],
                "source_path": source["path"],
                "selected": len(partition_selected),
            }
        )
        partition_reports.append(report)
    selected.sort(
        key=lambda row: (
            row.partition,
            row.error_type.value,
            row.scope,
            row.priority,
        )
    )
    return {
        "schema_version": 1,
        "status": "development_sample_frozen_no_model_calls",
        "seed": seed,
        "generator_information_boundary": {
            "included": [
                "dataset domain",
                "table name",
                "column name",
                "schema description",
                "clean value",
                "collision-check column values",
            ],
            "withheld": list(sampling["generator_must_not_receive"]),
        },
        "selected_count": len(selected),
        "underfill": all_underfill,
        "partition_reports": partition_reports,
        "selected_cells": [row.as_dict() for row in selected],
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--config",
        type=Path,
        default=Path("configs/benchmark/semantic_calibration.json"),
    )
    parser.add_argument("--output", type=Path, required=True)
    arguments = parser.parse_args()
    config_path = arguments.config.resolve()
    root = config_path.parents[2]
    config = json.loads(config_path.read_text())
    result = build_sample(config, root)
    arguments.output.parent.mkdir(parents=True, exist_ok=True)
    arguments.output.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    print(json.dumps({key: result[key] for key in ("status", "selected_count", "underfill")}, indent=2))


if __name__ == "__main__":
    main()

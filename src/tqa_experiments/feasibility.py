"""Deterministic candidate-opportunity census for benchmark planning."""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path
from typing import Any, Iterable

from .candidates import candidate_inventory
from .profiling import profile_entry
from .screening import ScopeTimeout, validated_scope
from .taxonomy import ErrorType


def _exclusion_key(error: Exception) -> str:
    message = str(error)
    if isinstance(error, ScopeTimeout):
        return "timeout"
    if "disagrees with SQLite" in message:
        return "interpreter_answer_disagreement"
    if "derived table" in message:
        return "derived_table"
    if "SELECT list" in message:
        return "subquery_in_select_list"
    if "no base table" in message:
        return "no_base_table"
    return type(error).__name__


def census_entries(
    entries: Iterable[dict[str, Any]],
    *,
    source_name: str,
    timeout_seconds: float = 2.0,
) -> dict[str, Any]:
    entries = list(entries)
    retained = 0
    exclusions: Counter[str] = Counter()
    eligible: Counter[str] = Counter()
    target: Counter[str] = Counter()
    distractor: Counter[str] = Counter()
    entries_with_target: Counter[str] = Counter()
    roles = {error_type.value: Counter() for error_type in ErrorType}
    union_eligible = 0
    union_target = 0

    for entry in entries:
        try:
            scope = validated_scope(entry, timeout_seconds)
        except Exception as error:
            exclusions[_exclusion_key(error)] += 1
            continue
        retained += 1
        inventory = candidate_inventory(
            entry,
            profile_entry(entry),
            collect_misfield_pairs=False,
        )
        scope_cells = scope.all_cells()
        entry_eligible: set = set()
        entry_target: set = set()
        for error_type, cells in inventory.cells_by_type.items():
            key = error_type.value
            inside = {cell for cell in cells if cell.as_tuple() in scope_cells}
            eligible[key] += len(cells)
            target[key] += len(inside)
            distractor[key] += len(cells) - len(inside)
            if inside:
                entries_with_target[key] += 1
            for cell in inside:
                primary_role = scope.primary_role(cell.as_tuple())
                if primary_role is None:
                    raise AssertionError(f"scope cell lacks dependency role: {cell}")
                roles[key][primary_role] += 1
            entry_eligible.update(cells)
            entry_target.update(inside)
        union_eligible += len(entry_eligible)
        union_target += len(entry_target)

    provisional = {
        ErrorType.SYNONYMOUS_REPRESENTATION,
        ErrorType.ABBREVIATED_REPRESENTATION,
    }
    return {
        "source": source_name,
        "candidate_entries": len(entries),
        "provenance_retained": retained,
        "excluded": dict(sorted(exclusions.items())),
        "eligible_union_cells_preliminary": union_eligible,
        "target_union_cells_preliminary": union_target,
        "types": {
            error_type.value: {
                "eligible_cells": eligible[error_type.value],
                "target_cells": target[error_type.value],
                "distractor_cells": distractor[error_type.value],
                "entries_with_target_opportunity": entries_with_target[error_type.value],
                "target_primary_roles": dict(sorted(roles[error_type.value].items())),
                "provisional": error_type in provisional,
            }
            for error_type in ErrorType
        },
    }


def census_file(path: Path, timeout_seconds: float = 2.0) -> dict[str, Any]:
    entries = json.loads(path.read_text())
    return census_entries(
        entries,
        source_name=path.name,
        timeout_seconds=timeout_seconds,
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("paths", nargs="+", type=Path)
    parser.add_argument("--timeout-seconds", type=float, default=2.0)
    arguments = parser.parse_args()
    report = {
        "schema_version": 1,
        "status": "pre_semantic_generation_feasibility",
        "scope_timeout_seconds": arguments.timeout_seconds,
        "sources": [
            census_file(path, arguments.timeout_seconds)
            for path in arguments.paths
        ],
        "caveats": [
            "Synonym and abbreviation counts are provisional structural opportunities, not validated ledger candidates.",
            "The final density denominator must be recomputed after semantic generation and all validation gates.",
            "The pre-existing representation-inconsistency screen is still pending.",
        ],
    }
    print(json.dumps(report, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()

"""Replay a frozen allocation using verified clean entries and local operations."""

from __future__ import annotations

import hashlib
import random
from collections import defaultdict

from .corruption_pilot import embedded_value, stable_priority
from .corruptions import format_syntax_inconsistency, missing_value, typographical_corruption
from .reconstruction import digest
from .semantic_replay import render
from .taxonomy import ALL_ERROR_TYPES, STRUCTURAL_TYPES, ErrorType

_SEEDED = {
    ErrorType.MISSING_VALUE: (missing_value, "missing_sentinel_v1"),
    ErrorType.TYPOGRAPHICAL_CORRUPTION: (typographical_corruption, "character_typo_v1"),
    ErrorType.FORMAT_SYNTAX_INCONSISTENCY: (format_syntax_inconsistency, "date_phone_reformat_v1"),
}
_ROLES = {"out_of_scope", "gating", "output", "value"}


def case_id(suite_id: str) -> str:
    """Match the measurement scripts' distinct namespaces for the two suites."""
    if suite_id.startswith("single:"):
        suite_id = "section7_rq1_single_error_policy_v1:" + suite_id
    return hashlib.sha256(suite_id.encode()).hexdigest()[:15]


def _changed_values(kind, values, args, seed, operation_id, rules):
    if kind == ErrorType.MISFIELDED_VALUE:
        return values[::-1], "same_row_swap_v1"
    value = values[0]
    if kind in _SEEDED:
        generate, label = _SEEDED[kind]
        rng = random.Random(stable_priority(seed, operation_id))
        return [generate(value, rng)], label
    if kind == ErrorType.EMBEDDED_VALUE:
        return [
            embedded_value(str(value), seed=seed, candidate_id=operation_id)
        ], "deterministic_embedded_wrapper_v1"
    family, index = args
    return [render(str(value), family, index, rules)], f"semantic_replay_v1:{family}:{index}"


def replay(dataset, entry, case, rules):
    """Recreate cell records without modifying the clean entry or rerunning selection."""
    seed, identifier = case["seed"], entry["id_"]
    changes, checks, seen = [], [], set()
    tables = entry["tables"]
    for error_type, table_id, row, col, role, *args in case["operations"]:
        kind = ErrorType(error_type)
        cells = [(col, role)]
        if kind == ErrorType.MISFIELDED_VALUE:
            partner, second_role = args
            cells.append((partner, second_role))
        if min(table_id, row, *(c for c, _ in cells)) < 0:
            raise ValueError("Negative cell index")
        table = tables["tables"][table_id]
        name = tables["table_names"][table_id]
        columns = [table["table_columns"][c] for c, _ in cells]
        coords = ";".join(f"{name}:{column}:{row}" for column in columns)
        key = f"{dataset}:{seed}:{identifier}:{error_type}:{coords}"
        operation = "rate-v2:" + hashlib.sha256(key.encode()).hexdigest()[:20]
        values = [table["table_content"][row][c] for c, _ in cells]
        modified, generator = _changed_values(kind, values, args, seed, operation, rules)
        for i, ((c, role), column, old, new) in enumerate(
            zip(cells, columns, values, modified, strict=True)
        ):
            address = (table_id, row, c)
            if role not in _ROLES or address in seen or old == new:
                raise ValueError(f"Invalid or duplicate change for {identifier} at {address}")
            seen.add(address)
            scope = "outside_answer_supporting" if role == "out_of_scope" else "answer_supporting"
            label = generator if len(cells) == 1 else f"{generator}:{columns[1 - i]}"
            changes.append(
                {
                    "operation_id": operation,
                    "table": name,
                    "row": row,
                    "column": column,
                    "error_type": error_type,
                    "scope": scope,
                    "dependency_role": role,
                    "clean_value": old,
                    "corrupted_value": new,
                    "generator_id": label,
                }
            )
            checks.append([operation, name, row, column, error_type, scope, role, old, new])
    if digest(checks) != case["sha256"]:
        raise ValueError(f"Change digest mismatch for {dataset} {identifier} at seed {seed}")
    return changes


def suites(dataset, entry, scale, case, changes):
    """Group each swap once and retain zero-change controls in both suites."""
    identifier = entry["id_"]
    if dataset == "BIRD":
        source = identifier.split("_", 2)[2]
    elif dataset == "MMQA":
        source = identifier.split("_")[-1]
    else:
        source = entry["_source"]["table_id"]
    types = [t.value for t in ALL_ERROR_TYPES if dataset != "BIRD" or t in STRUCTURAL_TYPES]
    seed = case["seed"]
    base = {"schema_version": 2, "dataset": dataset, "entry_id": identifier, "benchmark_seed": seed}
    total = sum(
        len(t["table_columns"]) * len(t["table_content"]) for t in entry["tables"]["tables"]
    )
    master = dict(
        **base,
        physical_source=source,
        scale=scale,
        total_cells=total,
        clean_answer_sha256=digest(entry["answer"]),
        applicable_error_types=types,
    )
    grouped = defaultdict(list)
    for change in changes:
        if change["error_type"] not in types:
            raise ValueError(f"Unsupported error type for {dataset}")
        grouped[change["error_type"]].append(change)
    records = []
    for error in [None, *types]:
        rows = changes if error is None else grouped[error]
        name = "mixed" if error is None else "single_error"
        sid = (
            f"mixed:{dataset}:{seed}:{identifier}"
            if error is None
            else f"single:{dataset}:{seed}:{error}:{identifier}"
        )
        ops = list(dict.fromkeys(r["operation_id"] for r in rows))
        manifest = dict(
            **base, suite_id=sid, operation_ids=ops, corrupted=bool(ops), clean_control=not ops
        )
        if error is not None:
            manifest["error_type"] = error
        shared = dict(
            **base,
            suite_id=sid,
            suite_kind=name,
            condition=error or "balanced_all_applicable_types",
        )
        records.append((name, manifest, [shared | r for r in rows]))
    return master, records

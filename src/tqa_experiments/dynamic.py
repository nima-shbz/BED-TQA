"""Run one changing database through either policy using caller-supplied inputs."""

import copy
import hashlib
import json
from dataclasses import asdict

from .cells import CellRef
from .detector_bank import SharedDetectorBank
from .entries import cell_value, iter_tables, set_cell_value
from .interleaved_online import run_interleaved
from .oracle import restore_cells
from .policies import (
    _candidate,
    _columns,
    _data_only_column_scores,
    _execute_selection,
    _online_candidates,
    analyze_reference_plan,
)
from .policy_types import PolicyContext, PolicyName
from .taxonomy import ALL_ERROR_TYPES, STRUCTURAL_TYPES


class StatefulBank(SharedDetectorBank):
    """Reuse only identical detector inputs, including the full table and swap partners."""

    def _cache_key(self, entry, candidate):
        table = next(value for name, value in iter_tables(entry) if name == candidate.key.table)
        payload = {
            "source": candidate.key.physical_source,
            "table": candidate.key.table,
            "column": candidate.key.column,
            "detector": candidate.key.detector.value,
            "table_columns": table["table_columns"],
            "table_rows": table["table_content"],
            "settings": asdict(self.config),
            "context": None
            if candidate.key.detector in STRUCTURAL_TYPES
            else asdict(candidate.context),
        }
        return hashlib.sha256(
            json.dumps(payload, sort_keys=True, ensure_ascii=False, default=str).encode()
        ).hexdigest()


def digest(value):
    return hashlib.sha256(
        json.dumps(value, sort_keys=True, ensure_ascii=False).encode()
    ).hexdigest()


def stage_operations(operations, n_questions):
    """Half of operations initially, remainder in n_questions-1 disjoint batches.

    Atomic operations (including swaps) never split. No outcome information is used.
    """
    ordered = sorted(operations, key=lambda op: digest(["arrival-v1", op["operation_id"]]))
    cut = (len(ordered) + 1) // 2
    remaining = ordered[cut:]
    batches = [
        remaining[
            i * len(remaining) // (n_questions - 1) : (i + 1) * len(remaining) // (n_questions - 1)
        ]
        for i in range(n_questions - 1)
    ]
    return ordered[:cut], batches


def apply_operations(entry, operations, check_clean=False):
    changed = set()
    for op in operations:
        for item in op["affected_cells"]:
            cell = CellRef(item["table"], item["column"], item["row"])
            if check_clean:
                if cell_value(entry, cell) != item["clean_value"]:
                    raise ValueError("update does not match its clean input")
            if cell_value(entry, cell) != item["corrupted_value"]:
                changed.add(cell.table)
            set_cell_value(entry, cell, item["corrupted_value"])
    return changed


def schedule(position, interval, batches):
    if position == 1:
        return []
    i = position - 2
    if interval == "spread":
        return batches[i]
    start = 2 * (i // 2)
    last = min(start + 1, len(batches) - 1)
    chosen = {"early": start, "late": last}[interval]
    return [op for batch in batches[start : last + 1] for op in batch] if i == chosen else []


def query_entry(query, source):
    entry = dict(query, tables=copy.deepcopy(source["tables"]))
    for key in ["_column_affinities", "_column_labels"]:
        if key in source:
            entry[key] = copy.deepcopy(source[key])
    return entry


def offline_refresh(bank, entry, physical_source, budget, affected_tables):
    scores = _data_only_column_scores(entry)
    proposed = tuple(
        _candidate(
            bank,
            entry,
            physical_source,
            col,
            error_type,
            PolicyContext(PolicyName.OFFLINE),
            score=scores[col],
            seed=42,
            partition="incremental_offline",
        )
        for col in _columns(entry)
        if col.table in affected_tables
        for error_type in ALL_ERROR_TYPES
    )
    return _execute_selection(
        bank, entry, proposed, budget, lambda row: (-row.column_rank, row.stable_tie_break)
    )


def run_stream(clean, queries, operations, *, source, bank, policy, interval, links, budget):
    """Use a fresh StatefulBank per stream. Links are frozen SchemaLinkResult objects.

    Queries contain the SQL and question. Each operation has an operation_id and
    affected_cells with table, column, row, clean_value, and corrupted_value.
    Nothing mutates the supplied clean database or the caller's query objects.
    """
    if policy not in ("offline", "online") or interval not in ("early", "late", "spread"):
        raise ValueError("unknown policy or update schedule")
    if len(queries) < 2 or len(links) != len(queries) or budget < 0:
        raise ValueError("provide at least two queries, matching links and a nonnegative budget")
    if not isinstance(bank, StatefulBank):
        raise TypeError("a table-aware StatefulBank is required")
    if len({op["operation_id"] for op in operations}) != len(operations):
        raise ValueError("duplicate update identity")
    initial, batches = stage_operations(operations, len(queries))
    state = copy.deepcopy(clean)
    apply_operations(state, initial, True)

    def repair(cur, flags):
        for cell in flags:
            set_cell_value(cur, cell, cell_value(clean, cell))

    for i, (q, link) in enumerate(zip(queries, links, strict=True), 1):
        arrivals = schedule(i, interval, batches)
        changed = apply_operations(state, arrivals, True)
        current = query_entry(q, state)
        if policy == "offline":
            tables = {n for n, _ in iter_tables(current)} if i == 1 else changed
            rec = offline_refresh(bank, current, source, budget, tables) if tables else ()
            records = [r for r in rec if r.consumes_budget]
            state, _ = restore_cells(current, clean, {f.cell for r in records for f in r.findings})
            link_tokens = 0
        else:
            candidates = _online_candidates(
                bank,
                current,
                source,
                current["Question"],
                analyze_reference_plan(current),
                ALL_ERROR_TYPES,
                seed=42,
                policy=PolicyName.ONLINE,
                partition="online",
                include_literals=True,
                question_links=link,
            )
            result = run_interleaved(current, candidates, bank, budget, repair)
            state, records = result.state, result.records
            link_tokens = link.usage.total_tokens
        if any(r.call_failures or r.error for r in records):
            raise RuntimeError("incomplete detection")
        yield dict(
            position=i,
            updates=len(arrivals),
            state=copy.deepcopy(state),
            actions=len(records),
            hits=sum(r.cache_hit for r in records),
            tokens=link_tokens + sum(r.usage.total_tokens for r in records if not r.cache_hit),
        )

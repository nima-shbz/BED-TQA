"""Source-entry screening and query-structure characterization."""

from __future__ import annotations

import signal
from dataclasses import asdict, dataclass
from typing import Any

import sqlglot
from sqlglot import expressions as exp

from .entries import entry_id, iter_tables
from .execution import QueryExecutionError, execute_reference
from .provenance import Unsupported, compute_answer_scope


class ScopeTimeout(TimeoutError):
    pass


@dataclass(frozen=True)
class QueryFeatures:
    join_count: int
    has_aggregation: bool
    nested_query_count: int
    has_anti_join: bool
    operator_count: int


@dataclass(frozen=True)
class SourceScreen:
    entry_id: str
    format_valid: bool
    clean_query_executable: bool
    provenance_validated: bool
    exclusion_reason: str | None
    preexisting_representation_scan: str
    query_features: QueryFeatures | None

    def as_dict(self) -> dict[str, Any]:
        return asdict(self)


def query_features(sql: str) -> QueryFeatures:
    tree = sqlglot.parse_one(sql, dialect="sqlite")
    selects = list(tree.find_all(exp.Select))
    has_not_in = any(
        isinstance(node, exp.Not) and isinstance(node.this, exp.In)
        for node in tree.walk()
    )
    return QueryFeatures(
        join_count=sum(1 for _ in tree.find_all(exp.Join)),
        has_aggregation=any(True for _ in tree.find_all(exp.AggFunc)),
        nested_query_count=max(0, len(selects) - 1),
        has_anti_join=(
            any(True for _ in tree.find_all(exp.Except))
            or has_not_in
        ),
        operator_count=sum(1 for _ in tree.walk()),
    )


def _timeout_handler(_signum, _frame):
    raise ScopeTimeout("provenance interpreter exceeded its per-entry limit")


def validated_scope(entry: dict[str, Any], timeout_seconds: float = 2.0):
    """Compute a validated scope under a per-entry wall-clock guard."""
    previous_handler = signal.signal(signal.SIGALRM, _timeout_handler)
    try:
        signal.setitimer(signal.ITIMER_REAL, timeout_seconds)
        return compute_answer_scope(entry)
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
        signal.signal(signal.SIGALRM, previous_handler)


def screen_entry(entry: dict[str, Any], scope_timeout_seconds: float = 2.0) -> SourceScreen:
    try:
        identifier = entry_id(entry)
        tuple(iter_tables(entry))
    except Exception as error:
        return SourceScreen(
            entry_id=str(entry.get("id_", "<invalid>")),
            format_valid=False,
            clean_query_executable=False,
            provenance_validated=False,
            exclusion_reason=f"entry_format:{error}",
            preexisting_representation_scan="pending",
            query_features=None,
        )

    sql = entry.get("SQL")
    try:
        features = query_features(sql)
    except Exception as error:
        return SourceScreen(
            entry_id=identifier,
            format_valid=True,
            clean_query_executable=False,
            provenance_validated=False,
            exclusion_reason=f"sql_parse:{error}",
            preexisting_representation_scan="pending",
            query_features=None,
        )

    try:
        execute_reference(entry)
    except QueryExecutionError as error:
        return SourceScreen(
            entry_id=identifier,
            format_valid=True,
            clean_query_executable=False,
            provenance_validated=False,
            exclusion_reason=f"clean_execution:{error}",
            preexisting_representation_scan="pending",
            query_features=features,
        )

    try:
        validated_scope(entry, scope_timeout_seconds)
    except (Unsupported, ScopeTimeout) as error:
        return SourceScreen(
            entry_id=identifier,
            format_valid=True,
            clean_query_executable=True,
            provenance_validated=False,
            exclusion_reason=f"provenance:{error}",
            preexisting_representation_scan="pending",
            query_features=features,
        )
    return SourceScreen(
        entry_id=identifier,
        format_valid=True,
        clean_query_executable=True,
        provenance_validated=True,
        exclusion_reason=None,
        preexisting_representation_scan="pending",
        query_features=features,
    )

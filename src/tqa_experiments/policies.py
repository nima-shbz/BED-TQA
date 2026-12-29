"""ACL policies and explicit controls for earlier schedules."""

from __future__ import annotations

import hashlib
import math
import re
from collections import Counter, defaultdict
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field
from typing import Any

from sqlglot import Dialect, exp, parse_one

from .detector_bank import SharedDetectorBank
from .entries import iter_tables
from .plan_scope import (
    LexicalSchemaLinker,
    PlanAnalysis,
    SchemaLinker,
    SchemaLinkResult,
    analyze_reference_plan,
    analyze_reference_plan_v2,
)
from .policy_types import (
    ROLE_PRIORITY,
    ColumnRef,
    PolicyContext,
    PolicyName,
    PolicyRun,
    ProbeCandidate,
    ProbeKey,
    ProbeRecord,
    ProbeStatus,
    UsageRecord,
)
from .taxonomy import (
    ALL_ERROR_TYPES,
    CONTEXT_SENSITIVE_TYPES,
    STRUCTURAL_TYPES,
    ErrorType,
)

FIXED_SCOPE_CONTEXT_LEVELS = (
    "fixed_data_only",
    "fixed_question_masked",
    "fixed_plan_redacted",
    "fixed_plan_literals",
)
LITERAL_MASK = "[VALUE]"


def _columns(entry: dict[str, Any]) -> tuple[ColumnRef, ...]:
    return tuple(
        ColumnRef(table_name, str(column))
        for table_name, table in iter_tables(entry)
        for column in table["table_columns"]
    )


def _schema_only_entry(entry: dict[str, Any]) -> dict[str, Any]:
    """Expose schema/data to a linker without carrying question or reference SQL."""

    return {
        "id_": entry.get("id_"),
        "tables": entry["tables"],
        "foreign_keys": entry.get("foreign_keys", []),
        "primary_keys": entry.get("primary_keys", []),
    }


def _stable_tie(seed: int, key: ProbeKey) -> str:
    material = f"{seed}:{key.physical_source}:{key.table}:{key.column}:{key.detector.value}"
    return hashlib.sha256(material.encode()).hexdigest()


def _value_shape(value: Any) -> str:
    text = "" if value is None else str(value).strip()
    if not text:
        return "missing"
    if re.fullmatch(r"[-+]?\d+(?:\.\d+)?", text):
        return "number"
    return re.sub(r"[A-Za-z]", "A", re.sub(r"\d", "9", text))[:40]


def _data_only_column_scores(entry: dict[str, Any]) -> dict[ColumnRef, float]:
    """Data-only anomaly score; it never reads question, SQL, or corruption labels."""

    scores: dict[ColumnRef, float] = {}
    for table_name, table in iter_tables(entry):
        rows = table["table_content"]
        for column_index, raw_column in enumerate(table["table_columns"]):
            column = str(raw_column)
            values = [row[column_index] for row in rows]
            if not values:
                scores[ColumnRef(table_name, column)] = 0.0
                continue
            serialized = ["" if value is None else str(value).strip() for value in values]
            frequencies = Counter(serialized)
            missing = sum(not value for value in serialized) / len(serialized)
            singleton = sum(count == 1 for count in frequencies.values()) / max(len(frequencies), 1)
            shapes = Counter(_value_shape(value) for value in values)
            dominant_shape = max(shapes.values()) / len(values)
            shape_anomaly = 1.0 - dominant_shape
            scores[ColumnRef(table_name, column)] = missing + singleton + shape_anomaly
    return scores


def _candidate(
    bank: SharedDetectorBank,
    entry: dict[str, Any],
    physical_source: str,
    column: ColumnRef,
    detector: ErrorType,
    context: PolicyContext,
    *,
    score: float,
    seed: int,
    partition: str,
) -> ProbeCandidate:
    applicable, reason = bank.applicability(entry, column.table, column.column, detector)
    key = ProbeKey(physical_source, column.table, column.column, detector)
    return ProbeCandidate(
        key=key,
        context=context,
        applicability_reason=reason,
        applicable=applicable,
        column_rank=score,
        stable_tie_break=_stable_tie(seed, key),
        budget_partition=partition,
    )


def mask_literal_values(text: str, literals: Iterable[str]) -> str:
    """Mask plan-derived literal values without using corruption or answer truth."""

    masked = text
    ordered = sorted(
        {str(value).strip() for value in literals if str(value).strip()},
        key=lambda value: (-len(value), value.casefold()),
    )
    for value in ordered:
        escaped = re.escape(value)
        prefix = r"(?<!\w)" if value[0].isalnum() else ""
        suffix = r"(?!\w)" if value[-1].isalnum() else ""
        masked = re.sub(prefix + escaped + suffix, LITERAL_MASK, masked, flags=re.IGNORECASE)
    return masked


def _fixed_scope_sql(entry: dict[str, Any]) -> str:
    """Normalize SQLite's double-quoted string fallback only in the context ablation.

    An unqualified quoted predicate operand may be a string if it does not
    name a field. Keep actual identifiers and aliases intact. The original
    executable query and all other experiments are left unchanged.
    """
    sql = str(entry.get("SQL") or "")
    if '"' not in sql:
        return sql
    schema = {c.column.casefold() for c in _columns(entry)}
    quoted = [
        token
        for token in Dialect.get_or_raise("sqlite").tokenize(sql)
        if token.token_type.name == "IDENTIFIER"
        and sql[token.start] == '"'
        and token.text.casefold() not in schema
    ]
    if not quoted:
        return sql
    tree = parse_one(sql, dialect="sqlite")
    aliases = {node.alias.casefold() for node in tree.find_all(exp.Alias)}
    operands = {
        col.this.meta.get("start")
        for col in tree.find_all(exp.Column)
        if not col.table
        and col.name.casefold() not in aliases
        and isinstance(col.parent, exp.Predicate)
    }
    for token in reversed(quoted):
        if token.start in operands:
            value = exp.Literal.string(token.text).sql(dialect="sqlite")
            sql = sql[: token.start] + value + sql[token.end + 1 :]
    return sql


def _literal_spans(sql: str) -> list[tuple[int, int, str]]:
    """Also cover literals in nested expressions and predicates with no column link."""
    return [
        (t.start, t.end + 1, t.text)
        for t in Dialect.get_or_raise("sqlite").tokenize(sql)
        if t.token_type.name in {"STRING", "NUMBER", "HEX_STRING", "BIT_STRING", "NATIONAL_STRING"}
    ]


def _redact_fragment(fragment: str) -> str:
    for start, stop, _ in reversed(_literal_spans(fragment)):
        fragment = fragment[:start] + LITERAL_MASK + fragment[stop:]
    return fragment


def fixed_plan_context_candidates(
    bank: SharedDetectorBank,
    entry: dict[str, Any],
    physical_source: str,
    question: str,
    analysis: PlanAnalysis,
    detectors: Iterable[ErrorType],
    *,
    context_level: str,
    seed: int,
) -> tuple[ProbeCandidate, ...]:
    """Build one fixed plan-column candidate set under a nested information boundary."""

    if context_level not in FIXED_SCOPE_CONTEXT_LEVELS:
        raise ValueError(f"unknown fixed-scope context level {context_level!r}")
    sql = _fixed_scope_sql(entry)
    if sql != entry.get("SQL"):
        normalized = analyze_reference_plan({**entry, "SQL": sql})
        if normalized.referenced_columns != analysis.referenced_columns:
            raise ValueError("SQLite literal normalization changed the candidate columns")
        analysis = normalized
    all_literals = tuple(
        sorted(
            {literal for values in analysis.literals.values() for literal in values if literal},
            key=lambda value: (-len(value), value.casefold()),
        )
    )
    # Match actual SQLite constants, including escaped strings and BETWEEN bounds.
    values = {text for _, _, text in _literal_spans(sql)}
    values.update(all_literals)
    masked_question = mask_literal_values(question, values | {v.strip("%") for v in values})

    def context(column: ColumnRef) -> PolicyContext:
        if context_level == "fixed_data_only":
            return PolicyContext(PolicyName.ONLINE)
        if context_level == "fixed_question_masked":
            return PolicyContext(PolicyName.ONLINE, question=masked_question)
        fragment = "\n".join(analysis.fragments.get(column, ()))
        redacted_fragment = _redact_fragment(fragment)
        return PolicyContext(
            PolicyName.ONLINE,
            question=masked_question,
            plan_fragment=redacted_fragment or None,
            plan_role=analysis.primary_role(column),
            literals=(
                analysis.literals.get(column, ()) if context_level == "fixed_plan_literals" else ()
            ),
        )

    return tuple(
        _candidate(
            bank,
            entry,
            physical_source,
            column,
            detector,
            context(column),
            score=0.0,
            seed=seed,
            partition="e2_v2_fixed_plan_scope",
        )
        for column in sorted(analysis.referenced_columns)
        for detector in detectors
    )


def _execute_selection(
    bank: SharedDetectorBank,
    entry: dict[str, Any],
    proposed: Sequence[ProbeCandidate],
    budget: int,
    order_key: Any,
) -> tuple[ProbeRecord, ...]:
    if budget < 0:
        raise ValueError("probe budget must be non-negative")
    applicable = sorted((row for row in proposed if row.applicable), key=order_key)
    selected = {row.key for row in applicable[:budget]}
    records: list[ProbeRecord] = []
    for row in proposed:
        if not row.applicable:
            records.append(ProbeRecord(row, ProbeStatus.INAPPLICABLE))
        elif row.key not in selected:
            records.append(ProbeRecord(row, ProbeStatus.BUDGET_EXCLUDED))
    for row in applicable[:budget]:
        records.append(bank.run_probe(entry, row))
    return tuple(records)


def _execute_preordered_selection(
    bank: SharedDetectorBank,
    entry: dict[str, Any],
    proposed: Sequence[ProbeCandidate],
    budget: int,
    ordered_applicable: Sequence[ProbeCandidate],
) -> tuple[ProbeRecord, ...]:
    """Execute an already ordered, applicable candidate sequence."""

    if budget < 0:
        raise ValueError("probe budget must be non-negative")
    if any(not row.applicable for row in ordered_applicable):
        raise ValueError("preordered selection contains an inapplicable candidate")
    if len({row.key for row in ordered_applicable}) != len(ordered_applicable):
        raise ValueError("preordered selection contains duplicate probe keys")
    selected_rows = tuple(ordered_applicable[:budget])
    selected = {row.key for row in selected_rows}
    records: list[ProbeRecord] = []
    for row in proposed:
        if not row.applicable:
            records.append(ProbeRecord(row, ProbeStatus.INAPPLICABLE))
        elif row.key not in selected:
            records.append(ProbeRecord(row, ProbeStatus.BUDGET_EXCLUDED))
    records.extend(bank.run_probe(entry, row) for row in selected_rows)
    return tuple(records)


def _findings(records: Iterable[ProbeRecord]) -> tuple:
    return tuple(finding for record in records for finding in record.findings)


@dataclass
class OfflinePolicy:
    bank: SharedDetectorBank
    seed: int = 42

    def run(
        self,
        entry: dict[str, Any],
        *,
        entry_id: str,
        physical_source: str,
        budget: int,
    ) -> PolicyRun:
        scores = _data_only_column_scores(entry)
        proposed = tuple(
            _candidate(
                self.bank,
                entry,
                physical_source,
                column,
                detector,
                PolicyContext(PolicyName.OFFLINE),
                score=scores[column],
                seed=self.seed,
                partition="offline",
            )
            for column in _columns(entry)
            for detector in ALL_ERROR_TYPES
        )
        records = _execute_selection(
            self.bank,
            entry,
            proposed,
            budget,
            lambda row: (-row.column_rank, row.stable_tie_break),
        )
        return PolicyRun(
            PolicyName.OFFLINE,
            entry_id,
            physical_source,
            budget,
            proposed,
            records,
            _findings(records),
            metadata={"ranking": "data_only_column_anomaly_v1"},
        )


@dataclass
class QuestionOnlyPolicy:
    bank: SharedDetectorBank
    linker: SchemaLinker = field(default_factory=LexicalSchemaLinker)
    seed: int = 42

    def run(
        self,
        entry: dict[str, Any],
        *,
        entry_id: str,
        physical_source: str,
        question: str,
        budget: int,
    ) -> PolicyRun:
        links = self.linker.link(question, _schema_only_entry(entry))
        proposed = tuple(
            _candidate(
                self.bank,
                entry,
                physical_source,
                column,
                detector,
                PolicyContext(
                    PolicyName.QUESTION_ONLY,
                    question=question,
                    schema_links=links.columns,
                    question_value_mentions=links.value_mentions.get(column, ()),
                ),
                score=links.scores[column],
                seed=self.seed,
                partition="question_only",
            )
            for column in links.columns
            for detector in ALL_ERROR_TYPES
        )
        records = _execute_selection(
            self.bank,
            entry,
            proposed,
            budget,
            lambda row: (-row.column_rank, row.stable_tie_break),
        )
        return PolicyRun(
            PolicyName.QUESTION_ONLY,
            entry_id,
            physical_source,
            budget,
            proposed,
            records,
            _findings(records),
            auxiliary_usage=links.usage,
            metadata={"schema_linker": type(self.linker).__name__},
        )


def _online_candidates(
    bank: SharedDetectorBank,
    entry: dict[str, Any],
    physical_source: str,
    question: str,
    analysis: PlanAnalysis,
    detectors: Iterable[ErrorType],
    *,
    seed: int,
    policy: PolicyName,
    partition: str,
    include_literals: bool = True,
    question_links: SchemaLinkResult | None = None,
) -> tuple[ProbeCandidate, ...]:
    links = question_links or SchemaLinkResult((), {})
    return tuple(
        _candidate(
            bank,
            entry,
            physical_source,
            column,
            detector,
            PolicyContext(
                policy,
                question=question,
                plan_fragment="\n".join(analysis.fragments.get(column, ())) or None,
                plan_role=analysis.primary_role(column),
                literals=analysis.literals.get(column, ()) if include_literals else (),
                schema_links=links.columns,
                question_value_mentions=links.value_mentions.get(column, ()),
            ),
            score=float(-ROLE_PRIORITY[analysis.primary_role(column)]),
            seed=seed,
            partition=partition,
        )
        for column in sorted(analysis.referenced_columns)
        for detector in detectors
    )


def _online_order(row: ProbeCandidate) -> tuple[int, str]:
    return ROLE_PRIORITY[row.context.plan_role], row.stable_tie_break


def _question_link_rank(row: ProbeCandidate) -> int:
    """Rank a plan column by the question linker's ordered, label-free output."""

    column = row.key.column_ref
    try:
        return row.context.schema_links.index(column)
    except ValueError:
        return len(row.context.schema_links)


def _role_detector_fair_order(
    proposed: Sequence[ProbeCandidate],
) -> tuple[ProbeCandidate, ...]:
    """Balance detector types within each plan role before taking second probes.

    Roles retain the manuscript's gating-first order. Within one role, each
    applicable detector receives one candidate before any detector receives a
    second candidate. Detector order is determined only by the frozen stable
    tie-break; columns within a detector use question-link rank and then the
    same stable tie-break. No corruption label or outcome enters the order.
    """

    applicable = [row for row in proposed if row.applicable]
    ordered: list[ProbeCandidate] = []
    for role in sorted(ROLE_PRIORITY, key=ROLE_PRIORITY.__getitem__):
        role_rows = [row for row in applicable if row.context.plan_role is role]
        queues: dict[ErrorType, list[ProbeCandidate]] = defaultdict(list)
        for row in role_rows:
            queues[row.key.detector].append(row)
        for queue in queues.values():
            queue.sort(key=lambda row: (_question_link_rank(row), row.stable_tie_break))
        detectors = sorted(
            queues,
            key=lambda detector: min(row.stable_tie_break for row in queues[detector]),
        )
        while any(queues.values()):
            for detector in detectors:
                if queues[detector]:
                    ordered.append(queues[detector].pop(0))
    return tuple(ordered)


@dataclass
class BatchPolicy:
    """Run all selected checks on the original input, then repair after detection."""

    bank: SharedDetectorBank
    seed: int = 42
    include_literals: bool = True
    question_linker: SchemaLinker | None = None
    plan_scope_version: str = "v1"
    allocation_version: str = "v1_role_hash"

    def run(
        self,
        entry: dict[str, Any],
        *,
        entry_id: str,
        physical_source: str,
        question: str,
        budget: int,
    ) -> PolicyRun:
        if self.plan_scope_version not in {"v1", "v2_local_subqueries"}:
            raise ValueError(f"unknown plan scope version {self.plan_scope_version!r}")
        if self.allocation_version not in {
            "v1_role_hash",
            "v2_role_detector_fair",
        }:
            raise ValueError(f"unknown Online allocation version {self.allocation_version!r}")
        analysis = (
            analyze_reference_plan_v2(entry)
            if self.plan_scope_version == "v2_local_subqueries"
            else analyze_reference_plan(entry)
        )
        question_links = (
            self.question_linker.link(question, _schema_only_entry(entry))
            if self.question_linker is not None
            else SchemaLinkResult((), {})
        )
        proposed = _online_candidates(
            self.bank,
            entry,
            physical_source,
            question,
            analysis,
            ALL_ERROR_TYPES,
            seed=self.seed,
            policy=PolicyName.ONLINE,
            partition="online",
            include_literals=self.include_literals,
            question_links=question_links,
        )
        records = (
            _execute_preordered_selection(
                self.bank,
                entry,
                proposed,
                budget,
                _role_detector_fair_order(proposed),
            )
            if self.allocation_version == "v2_role_detector_fair"
            else _execute_selection(self.bank, entry, proposed, budget, _online_order)
        )
        return PolicyRun(
            PolicyName.ONLINE,
            entry_id,
            physical_source,
            budget,
            proposed,
            records,
            _findings(records),
            auxiliary_usage=question_links.usage,
            metadata={
                "plan_source": "reference_sql",
                "plan_scope_version": self.plan_scope_version,
                "allocation_version": self.allocation_version,
                "role_order": "manuscript_v1",
                "question_linker": (
                    type(self.question_linker).__name__
                    if self.question_linker is not None
                    else None
                ),
                "question_anchor_parity": self.question_linker is not None,
                "context_level": (
                    "plan_columns_and_literals"
                    if self.include_literals
                    else "plan_columns_without_literals"
                ),
            },
        )


@dataclass
class HybridPolicy:
    bank: SharedDetectorBank
    alpha: float
    seed: int = 42
    question_linker: SchemaLinker | None = None
    plan_scope_version: str = "v1"
    allocation_version: str = "v1_role_hash"

    def __post_init__(self) -> None:
        if not 0.0 <= self.alpha <= 1.0:
            raise ValueError("hybrid alpha must be in [0, 1]")

    def run(
        self,
        entry: dict[str, Any],
        *,
        entry_id: str,
        physical_source: str,
        question: str,
        budget: int,
    ) -> PolicyRun:
        structural_budget = math.floor(self.alpha * budget)
        semantic_budget = budget - structural_budget
        structural, structural_records = self.run_structural_component(
            entry,
            physical_source=physical_source,
            budget=structural_budget,
        )
        question_links = (
            self.question_linker.link(question, _schema_only_entry(entry))
            if self.question_linker is not None
            else SchemaLinkResult((), {})
        )
        semantic, semantic_records = self.run_semantic_component(
            entry,
            physical_source=physical_source,
            question=question,
            budget=semantic_budget,
            question_links=question_links,
        )
        return self.compose_run(
            entry_id=entry_id,
            physical_source=physical_source,
            budget=budget,
            structural=structural,
            structural_records=structural_records,
            semantic=semantic,
            semantic_records=semantic_records,
            semantic_auxiliary_usage=question_links.usage,
        )

    def run_structural_component(
        self,
        entry: dict[str, Any],
        *,
        physical_source: str,
        budget: int,
    ) -> tuple[tuple[ProbeCandidate, ...], tuple[ProbeRecord, ...]]:
        """Run the reusable, query-agnostic structural side of hybrid."""

        scores = _data_only_column_scores(entry)
        structural = tuple(
            _candidate(
                self.bank,
                entry,
                physical_source,
                column,
                detector,
                PolicyContext(PolicyName.OFFLINE),
                score=scores[column],
                seed=self.seed,
                partition="structural_offline",
            )
            for column in _columns(entry)
            for detector in sorted(STRUCTURAL_TYPES, key=lambda item: item.value)
        )
        structural_records = _execute_selection(
            self.bank,
            entry,
            structural,
            budget,
            lambda row: (-row.column_rank, row.stable_tie_break),
        )
        return structural, structural_records

    def run_semantic_component(
        self,
        entry: dict[str, Any],
        *,
        physical_source: str,
        question: str,
        budget: int,
        question_links: SchemaLinkResult | None = None,
    ) -> tuple[tuple[ProbeCandidate, ...], tuple[ProbeRecord, ...]]:
        """Run the per-query, plan-conditioned semantic side of hybrid."""

        if self.plan_scope_version not in {"v1", "v2_local_subqueries"}:
            raise ValueError(f"unknown plan scope version {self.plan_scope_version!r}")
        if self.allocation_version not in {
            "v1_role_hash",
            "v2_role_detector_fair",
        }:
            raise ValueError(f"unknown Hybrid allocation version {self.allocation_version!r}")
        analysis = (
            analyze_reference_plan_v2(entry)
            if self.plan_scope_version == "v2_local_subqueries"
            else analyze_reference_plan(entry)
        )
        semantic = _online_candidates(
            self.bank,
            entry,
            physical_source,
            question,
            analysis,
            sorted(CONTEXT_SENSITIVE_TYPES, key=lambda item: item.value),
            seed=self.seed,
            policy=PolicyName.ONLINE,
            partition="semantic_online",
            question_links=question_links,
        )
        semantic_records = (
            _execute_preordered_selection(
                self.bank,
                entry,
                semantic,
                budget,
                _role_detector_fair_order(semantic),
            )
            if self.allocation_version == "v2_role_detector_fair"
            else _execute_selection(self.bank, entry, semantic, budget, _online_order)
        )
        return semantic, semantic_records

    def compose_run(
        self,
        *,
        entry_id: str,
        physical_source: str,
        budget: int,
        structural: tuple[ProbeCandidate, ...],
        structural_records: tuple[ProbeRecord, ...],
        semantic: tuple[ProbeCandidate, ...],
        semantic_records: tuple[ProbeRecord, ...],
        structural_reused: bool = False,
        semantic_auxiliary_usage: UsageRecord | None = None,
    ) -> PolicyRun:
        """Compose one question result from reusable and per-query components."""

        structural_budget = math.floor(self.alpha * budget)
        semantic_budget = budget - structural_budget
        records = (*structural_records, *semantic_records)
        return PolicyRun(
            PolicyName.HYBRID,
            entry_id,
            physical_source,
            budget,
            (*structural, *semantic),
            records,
            _findings(records),
            budget_split_alpha=self.alpha,
            auxiliary_usage=semantic_auxiliary_usage or UsageRecord(),
            metadata={
                "structural_budget": structural_budget,
                "semantic_budget": semantic_budget,
                "unused_budget_transfer": False,
                "structural_component_reused": structural_reused,
                "question_linker": (
                    type(self.question_linker).__name__
                    if self.question_linker is not None
                    else None
                ),
                "question_anchor_parity": self.question_linker is not None,
                "plan_scope_version": self.plan_scope_version,
                "allocation_version": self.allocation_version,
            },
        )


@dataclass
class OnlinePolicy:
    """Interleaved Online with a caller-supplied repair callback.

    The callback receives a working copy and eligible base-cell coordinates.
    Only the evaluator has access to the clean cell values.
    """

    bank: SharedDetectorBank
    seed: int = 42
    include_literals: bool = True
    question_linker: SchemaLinker | None = None
    plan_scope_version: str = "v1"

    def run(self, entry, *, entry_id, physical_source, question, budget, repair, sql=None):
        from .interleaved_online import InterleavedOnlinePolicy

        if self.plan_scope_version not in {"v1", "v2_local_subqueries"}:
            raise ValueError("unknown plan scope version")
        execution = InterleavedOnlinePolicy(
            self.bank,
            self.question_linker,
            self.seed,
            local_subqueries=self.plan_scope_version == "v2_local_subqueries",
            include_literals=self.include_literals,
        ).run(
            entry,
            physical_source=physical_source,
            question=question,
            repair=repair,
            budget=budget,
            sql=sql,
        )
        return PolicyRun(
            PolicyName.ONLINE,
            entry_id,
            physical_source,
            budget,
            execution.proposed,
            execution.records,
            _findings(execution.records),
            auxiliary_usage=execution.linking_usage,
            metadata={
                "schedule": "interleaved",
                "evidence": "full_current_column",
                "repair_scope": "operator_input_rows",
                "plan_source": "provided" if sql is not None else "entry",
                "plan_scope_version": self.plan_scope_version,
                "fallbacks": sum(bool(e["fallback"]) for e in execution.events),
                "actions": len(execution.records),
            },
        )

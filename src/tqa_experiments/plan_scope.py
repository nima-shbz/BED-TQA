"""Plan analysis and question-only schema linking for detection policies."""

from __future__ import annotations

import json
import re
from collections import defaultdict
from collections.abc import Iterable
from dataclasses import dataclass, field
from typing import Any, Protocol

import sqlglot
from sqlglot import expressions as exp

from .detector_support import (
    ErrorFinding,
    LLMGateway,
    TableData,
    cosine_similarity,
    get_embeddings,
)
from .entries import iter_tables
from .policy_types import ROLE_PRIORITY, ColumnRef, PlanRole, UsageRecord

EMBED_MODEL = "text-embedding-3-small"


@dataclass(frozen=True)
class SQLInvestigationStep:
    step_type: str
    columns: list[tuple[str, str]]
    filter_literals: dict[tuple[str, str], str]
    sql_fragment: str


@dataclass(frozen=True)
class PlanAnalysis:
    roles: dict[ColumnRef, frozenset[PlanRole]]
    literals: dict[ColumnRef, tuple[str, ...]]
    fragments: dict[ColumnRef, tuple[str, ...]]

    def primary_role(self, column: ColumnRef) -> PlanRole:
        roles = self.roles.get(column, frozenset({PlanRole.UNREFERENCED}))
        return min(roles, key=lambda role: ROLE_PRIORITY[role])

    @property
    def referenced_columns(self) -> frozenset[ColumnRef]:
        return frozenset(self.roles)


def _schema(entry: dict[str, Any]) -> dict[str, list[str]]:
    return {
        table_name: [str(column) for column in table["table_columns"]]
        for table_name, table in iter_tables(entry)
    }


def _alias_map(tree: exp.Expression, schema: dict[str, list[str]]) -> dict[str, str]:
    real = {table.casefold(): table for table in schema}
    aliases: dict[str, str] = {}
    for node in tree.find_all(exp.Table):
        table = real.get(node.name.casefold())
        if table is None:
            continue
        aliases[node.name.casefold()] = table
        aliases[(node.alias_or_name or node.name).casefold()] = table
    return aliases


def _resolve_column(
    node: exp.Column,
    aliases: dict[str, str],
    schema: dict[str, list[str]],
    *,
    local_scope_resolution: bool = False,
) -> ColumnRef | None:
    name = node.name.casefold()
    table_hint = (node.table or "").casefold()
    if table_hint in aliases:
        tables = [aliases[table_hint]]
    elif local_scope_resolution and not table_hint:
        select = node.find_ancestor(exp.Select)
        local_tables = []
        if select is not None:
            for table in select.find_all(exp.Table):
                if table.find_ancestor(exp.Select) is not select:
                    continue
                resolved = aliases.get(table.name.casefold())
                if resolved is not None and resolved not in local_tables:
                    local_tables.append(resolved)
        tables = local_tables or list(schema)
    else:
        tables = list(schema)
    matches = [
        ColumnRef(table, column)
        for table in tables
        for column in schema[table]
        if column.casefold() == name
    ]
    return matches[0] if len(matches) == 1 else None


def _columns_in(
    node: exp.Expression | None,
    aliases: dict[str, str],
    schema: dict[str, list[str]],
    *,
    local_scope_resolution: bool = False,
) -> set[ColumnRef]:
    if node is None:
        return set()
    return {
        resolved
        for column in node.find_all(exp.Column)
        if (
            resolved := _resolve_column(
                column,
                aliases,
                schema,
                local_scope_resolution=local_scope_resolution,
            )
        )
        is not None
    }


def _record_role(
    roles: dict[ColumnRef, set[PlanRole]],
    columns: Iterable[ColumnRef],
    role: PlanRole,
) -> None:
    for column in columns:
        roles[column].add(role)


def analyze_plan(
    entry: dict[str, Any], sql: str, *, local_scope_resolution: bool = False
) -> PlanAnalysis:
    """Extract role-ordered columns and literals from an explicit SQLite plan."""

    sql = str(sql or "")
    if not sql:
        return PlanAnalysis({}, {}, {})
    schema = _schema(entry)
    try:
        tree = sqlglot.parse_one(sql, dialect="sqlite")
    except Exception:  # noqa: BLE001 - unsupported dialect shapes yield an empty plan
        return PlanAnalysis({}, {}, {})
    aliases = _alias_map(tree, schema)

    def columns_in(node: exp.Expression | None) -> set[ColumnRef]:
        return _columns_in(
            node,
            aliases,
            schema,
            local_scope_resolution=local_scope_resolution,
        )

    def resolve(column: exp.Column) -> ColumnRef | None:
        return _resolve_column(
            column,
            aliases,
            schema,
            local_scope_resolution=local_scope_resolution,
        )

    roles: dict[ColumnRef, set[PlanRole]] = defaultdict(set)
    fragments: dict[ColumnRef, set[str]] = defaultdict(set)

    for join in tree.find_all(exp.Join):
        columns = columns_in(join.args.get("on"))
        _record_role(roles, columns, PlanRole.JOIN)
        for column in columns:
            fragments[column].add(join.sql(dialect="sqlite"))
    for where in tree.find_all(exp.Where):
        columns = columns_in(where)
        _record_role(roles, columns, PlanRole.FILTER)
        for column in columns:
            fragments[column].add(where.sql(dialect="sqlite"))
    for having in tree.find_all(exp.Having):
        columns = columns_in(having)
        _record_role(roles, columns, PlanRole.GROUP_AGGREGATE)
        for column in columns:
            fragments[column].add(having.sql(dialect="sqlite"))
    for group in tree.find_all(exp.Group):
        columns = columns_in(group)
        _record_role(roles, columns, PlanRole.GROUP_AGGREGATE)
        for column in columns:
            fragments[column].add(group.sql(dialect="sqlite"))
    for aggregate in tree.find_all(exp.AggFunc):
        columns = columns_in(aggregate)
        _record_role(roles, columns, PlanRole.GROUP_AGGREGATE)
        for column in columns:
            fragments[column].add(aggregate.sql(dialect="sqlite"))
    for order in tree.find_all(exp.Order):
        columns = columns_in(order)
        _record_role(roles, columns, PlanRole.ORDER)
        for column in columns:
            fragments[column].add(order.sql(dialect="sqlite"))
    for select in tree.find_all(exp.Select):
        for expression in select.expressions:
            columns = columns_in(expression)
            _record_role(roles, columns, PlanRole.PROJECTION)
            for column in columns:
                fragments[column].add(expression.sql(dialect="sqlite"))

    literals: dict[ColumnRef, set[str]] = defaultdict(set)
    for comparison_type in (exp.EQ, exp.NEQ, exp.Like, exp.GT, exp.GTE, exp.LT, exp.LTE):
        for comparison in tree.find_all(comparison_type):
            left, right = comparison.left, comparison.right
            if isinstance(left, exp.Column) and isinstance(right, exp.Literal):
                column = resolve(left)
                if column is not None:
                    literals[column].add(str(right.this))
            elif isinstance(right, exp.Column) and isinstance(left, exp.Literal):
                column = resolve(right)
                if column is not None:
                    literals[column].add(str(left.this))
    for in_expression in tree.find_all(exp.In):
        if not isinstance(in_expression.this, exp.Column):
            continue
        column = resolve(in_expression.this)
        if column is None:
            continue
        for value in in_expression.expressions:
            if isinstance(value, exp.Literal):
                literals[column].add(str(value.this))

    return PlanAnalysis(
        roles={column: frozenset(current) for column, current in roles.items()},
        literals={column: tuple(sorted(current)) for column, current in literals.items()},
        fragments={column: tuple(sorted(current)) for column, current in fragments.items()},
    )


def analyze_reference_plan(entry: dict[str, Any]) -> PlanAnalysis:
    """Extract role-ordered columns and literals from the frozen reference SQL."""

    return analyze_plan(entry, str(entry.get("SQL") or ""))


def analyze_reference_plan_v2(entry: dict[str, Any]) -> PlanAnalysis:
    """Extract a reference plan with nested-query-local column resolution."""

    return analyze_plan(
        entry,
        str(entry.get("SQL") or ""),
        local_scope_resolution=True,
    )


def parse_sql_steps(
    sql: str,
    table_names: list[str],
    table_columns_map: dict[str, list[str]],
) -> list[SQLInvestigationStep]:
    """Compatibility view used by the ported detector helpers."""

    empty_entry = {
        "SQL": sql,
        "tables": {
            "table_names": list(table_names),
            "tables": [
                {"table_columns": list(table_columns_map[name]), "table_content": []}
                for name in table_names
            ],
        },
    }
    analysis = analyze_reference_plan(empty_entry)
    gating = sorted(
        (column.table, column.column)
        for column, roles in analysis.roles.items()
        if roles
        & {
            PlanRole.JOIN,
            PlanRole.FILTER,
            PlanRole.GROUP_AGGREGATE,
            PlanRole.ORDER,
        }
    )
    projection = sorted(
        (column.table, column.column)
        for column, roles in analysis.roles.items()
        if PlanRole.PROJECTION in roles and (column.table, column.column) not in gating
    )
    literal_map = {
        (column.table, column.column): values[0]
        for column, values in analysis.literals.items()
        if values
    }
    steps = [SQLInvestigationStep("filter", gating, literal_map, sql[:500])]
    if projection:
        steps.append(SQLInvestigationStep("project", projection, {}, sql[:500]))
    return steps


def _levenshtein(first: str, second: str) -> int:
    previous = list(range(len(second) + 1))
    for index, left in enumerate(first, 1):
        current = [index]
        for right_index, right in enumerate(second, 1):
            current.append(
                min(
                    current[-1] + 1,
                    previous[right_index] + 1,
                    previous[right_index - 1] + (left.casefold() != right.casefold()),
                )
            )
        previous = current
    return previous[-1]


def _anchor_deviation_findings(
    table: TableData, column: str, literal: str, config: Any
) -> list[ErrorFinding]:
    if column not in table.columns:
        return []
    index = table.columns.index(column)
    limit = int(getattr(config, "aug_anchor_edit_max", 2))
    rows = [
        row_index
        for row_index, row in enumerate(table.rows)
        if str(row[index]).casefold() != literal.casefold()
        and _levenshtein(str(row[index]), literal) <= limit
    ]
    if not rows:
        return []
    return [
        ErrorFinding(
            table_name=table.table_name,
            column=column,
            description=f"Values are near but not equal to query literal {literal!r}.",
            error_category="value_corruption",
            suggested_fix=f"Inspect against literal {literal!r}.",
            row_indices=rows,
            confidence=0.8,
        )
    ]


def _get_embeddings(values: list[str], model: str) -> list[list[float]]:
    return get_embeddings(values, model)


def _cosine_sim(first: list[float], second: list[float]) -> float:
    return cosine_similarity(first, second)


def _extract_join_column_pairs(
    sql: str,
    table_names: list[str],
    table_columns_map: dict[str, list[str]],
) -> list[tuple[tuple[str, str], tuple[str, str]]]:
    try:
        tree = sqlglot.parse_one(sql, dialect="sqlite")
    except Exception:  # noqa: BLE001 - compatibility helper is deliberately fail-closed
        return []
    schema = {name: list(table_columns_map[name]) for name in table_names}
    aliases = _alias_map(tree, schema)
    pairs = []
    for join in tree.find_all(exp.Join):
        on = join.args.get("on")
        if on is None:
            continue
        for equality in on.find_all(exp.EQ):
            if not isinstance(equality.left, exp.Column) or not isinstance(
                equality.right, exp.Column
            ):
                continue
            left = _resolve_column(equality.left, aliases, schema)
            right = _resolve_column(equality.right, aliases, schema)
            if left is not None and right is not None:
                pairs.append(((left.table, left.column), (right.table, right.column)))
    return pairs


@dataclass(frozen=True)
class SchemaLinkResult:
    columns: tuple[ColumnRef, ...]
    scores: dict[ColumnRef, float]
    value_mentions: dict[ColumnRef, tuple[str, ...]] = field(default_factory=dict)
    usage: UsageRecord = field(default_factory=UsageRecord)


class SchemaLinker(Protocol):
    def link(self, question: str, entry: dict[str, Any]) -> SchemaLinkResult: ...


def _tokens(text: str) -> set[str]:
    return {token for token in re.findall(r"[a-z0-9]+", text.casefold()) if len(token) >= 2}


class LexicalSchemaLinker:
    """Deterministic linker used for tests and as a failure-safe baseline."""

    def link(self, question: str, entry: dict[str, Any]) -> SchemaLinkResult:
        question_folded = question.casefold()
        question_tokens = _tokens(question)
        scores: dict[ColumnRef, float] = {}
        mentions: dict[ColumnRef, tuple[str, ...]] = {}
        for table_name, table in iter_tables(entry):
            table_tokens = _tokens(table_name)
            for column_index, raw_column in enumerate(table["table_columns"]):
                column = str(raw_column)
                ref = ColumnRef(table_name, column)
                column_tokens = _tokens(column)
                name_score = len(question_tokens & column_tokens) / max(len(column_tokens), 1)
                table_score = 0.25 * bool(question_tokens & table_tokens)
                values = []
                for row in table["table_content"]:
                    value = row[column_index]
                    if not isinstance(value, str):
                        continue
                    stripped = value.strip()
                    if 2 <= len(stripped) <= 80 and stripped.casefold() in question_folded:
                        values.append(stripped)
                value_score = 1.0 if values else 0.0
                score = name_score + table_score + value_score
                if score > 0:
                    scores[ref] = score
                    if values:
                        mentions[ref] = tuple(sorted(set(values)))
        ordered = tuple(sorted(scores, key=lambda ref: (-scores[ref], ref.table, ref.column)))
        return SchemaLinkResult(ordered, scores, mentions)


class LLMSchemaLinker:
    """Question-and-schema-only linker; it never receives SQL or plan structure."""

    def __init__(self, gateway: LLMGateway, model: str) -> None:
        self.gateway = gateway
        self.model = model

    def link(self, question: str, entry: dict[str, Any]) -> SchemaLinkResult:
        schema_rows = []
        available: dict[tuple[str, str], ColumnRef] = {}
        for table_name, table in iter_tables(entry):
            for column_index, raw_column in enumerate(table["table_columns"]):
                column = str(raw_column)
                ref = ColumnRef(table_name, column)
                available[(table_name.casefold(), column.casefold())] = ref
                samples = []
                for row in table["table_content"]:
                    value = row[column_index]
                    text = "" if value is None else str(value).strip()
                    if text and text not in samples:
                        samples.append(text)
                    if len(samples) == 5:
                        break
                schema_rows.append(
                    {"table": table_name, "column": column, "sample_values": samples}
                )
        prompt = (
            "Link the question to database columns using only the supplied schema and "
            "sample values. Return JSON with key 'links'; each link has table, column, "
            "score in [0,1], and question_value_mentions copied verbatim from the "
            "question. Do not infer or produce SQL.\n\n"
            + json.dumps({"question": question, "schema": schema_rows}, ensure_ascii=False)
        )
        raw, usage = self.gateway.complete_json(
            prompt,
            self.model,
            "You perform schema linking without generating or inspecting SQL. Return JSON only.",
            3,
        )
        links = raw.get("links", []) if isinstance(raw, dict) else []
        scores: dict[ColumnRef, float] = {}
        mentions: dict[ColumnRef, tuple[str, ...]] = {}
        question_folded = question.casefold()
        normalized_question = " ".join(question_folded.split()).strip(" ?!.,;:'\"")
        for row in links:
            if not isinstance(row, dict):
                continue
            ref = available.get(
                (str(row.get("table", "")).casefold(), str(row.get("column", "")).casefold())
            )
            if ref is None:
                continue
            try:
                score = min(1.0, max(0.0, float(row.get("score", 0.0))))
            except (TypeError, ValueError):
                continue
            if score <= 0:
                continue
            scores[ref] = max(scores.get(ref, 0.0), score)
            raw_mentions = row.get("question_value_mentions", [])
            if isinstance(raw_mentions, str):
                mention_candidates = [raw_mentions]
            elif isinstance(raw_mentions, list):
                mention_candidates = raw_mentions
            else:
                mention_candidates = []
            valid_mentions = {
                value
                for value in mention_candidates
                if isinstance(value, str)
                and value.strip()
                and value.casefold() in question_folded
                and " ".join(value.casefold().split()).strip(" ?!.,;:'\"") != normalized_question
            }
            if valid_mentions:
                mentions[ref] = tuple(sorted(valid_mentions))
        ordered = tuple(sorted(scores, key=lambda ref: (-scores[ref], ref.table, ref.column)))
        return SchemaLinkResult(ordered, scores, mentions, usage)

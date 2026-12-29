"""Execute Online detection on the current inputs of successive SQL operators.

Detectors inspect the full current column. Only findings on distinct base rows
feeding the earliest query operator are eligible for immediate repair. Join
keys are checked on the two inputs before their join, WHERE columns before WHERE,
and answer/aggregate/order columns after FROM/JOIN/WHERE. SQLite recomputes these
inputs after every repair. Findings are mapped back to original base row IDs.
Aggregates retain their contributing base rows (the detector bank accepts base
columns, not derived scalar values). Unsupported/correlated prefixes use a
recorded conservative full-current-column fallback, never gold provenance.
"""

from __future__ import annotations

import copy
import hashlib
import json
import sqlite3
import time
from dataclasses import dataclass, field, replace

import sqlglot
from sqlglot import expressions as exp

from tqa_experiments.cells import CellRef
from tqa_experiments.entries import cell_value, iter_tables
from tqa_experiments.execution import materialize_sqlite
from tqa_experiments.plan_scope import _resolve_column, _schema
from tqa_experiments.policy_types import (
    ROLE_PRIORITY,
    ColumnRef,
    PolicyName,
    ProbeRecord,
    ProbeStatus,
    UsageRecord,
)


def digest(value):
    return hashlib.sha256(
        json.dumps(value, sort_keys=True, ensure_ascii=False, default=str).encode()
    ).hexdigest()


def observable(entry):
    return copy.deepcopy(
        {
            k: entry[k]
            for k in ("id_", "SQL", "Question", "tables", "_column_affinities", "_column_labels")
            if k in entry
        }
    )


@dataclass
class Stage:
    order: tuple
    select: object
    kind: str
    join_index: int | None = None


class IntermediateInputs:
    def __init__(self, entry):
        self.schema = _schema(entry)
        self.stages = {}
        self.parse_error = False
        self.tree = None
        try:
            self.tree = sqlglot.parse_one(entry["SQL"], dialect="sqlite")
            # Postorder handles subqueries before their consumers. Sibling blocks
            # retain the parser's deterministic order.
            blocks = []

            def visit(node):
                for child in node.iter_expressions():
                    visit(child)
                if isinstance(node, exp.Select):
                    blocks.append(node)

            visit(self.tree)
            for block_index, select in enumerate(blocks):
                aliases = self.aliases(select)

                def add(
                    expression,
                    role,
                    kind,
                    join_index=None,
                    *,
                    select=select,
                    aliases=aliases,
                    block_index=block_index,
                ):
                    if expression is None:
                        return
                    for node in expression.find_all(exp.Column):
                        if node.find_ancestor(exp.Select) is not select:
                            continue
                        col = _resolve_column(
                            node, aliases, self.schema, local_scope_resolution=True
                        )
                        if col is not None:
                            stage = Stage(
                                (block_index, role, join_index or 0), select, kind, join_index
                            )
                            if col not in self.stages or stage.order < self.stages[col].order:
                                self.stages[col] = stage

                for j, join in enumerate(select.args.get("joins") or []):
                    add(join.args.get("on"), 0, "join", j)
                    # USING columns must be checked on every matching input.
                    for ident in join.args.get("using") or []:
                        for table in set(aliases.values()):
                            for column in self.schema[table]:
                                if column.casefold() == ident.name.casefold():
                                    col = ColumnRef(table, column)
                                    stage = Stage((block_index, 0, j), select, "join", j)
                                    if (
                                        col not in self.stages
                                        or stage.order < self.stages[col].order
                                    ):
                                        self.stages[col] = stage
                add(select.args.get("where"), 1, "filter")
                add(select.args.get("group"), 2, "aggregate")
                add(select.args.get("having"), 2, "aggregate")
                for aggregate in select.find_all(exp.AggFunc):
                    if aggregate.find_ancestor(exp.Select) is select:
                        add(aggregate, 2, "aggregate")
                add(select.args.get("order"), 3, "order")
                for expression in select.expressions:
                    add(expression, 4, "projection")
        except (sqlglot.errors.SqlglotError, ValueError, AttributeError, RecursionError):
            self.parse_error = True
            self.stages.clear()

    def aliases(self, select):
        real = {name.casefold(): name for name in self.schema}
        aliases = {}
        for table in select.find_all(exp.Table):
            if table.find_ancestor(exp.Select) is not select:
                continue
            name = real.get(table.name.casefold())
            if name is not None:
                aliases[table.alias_or_name.casefold()] = name
        return aliases

    def order(self, candidate):
        stage = self.stages.get(candidate.key.column_ref)
        return (
            *(stage.order if stage else (10**6, ROLE_PRIORITY[candidate.context.plan_role], 0)),
            candidate.stable_tie_break,
        )

    def rows(self, current, candidate):
        table_name = candidate.key.table
        table = dict(iter_tables(current))[table_name]
        all_rows = list(range(len(table["table_content"])))
        stage = self.stages.get(candidate.key.column_ref)
        meta = {
            "kind": stage.kind if stage else "unresolved",
            "fallback": None,
            "source_rows": len(all_rows),
        }
        if stage is None:
            meta["fallback"] = "unresolved_column_or_plan"
            return all_rows, meta
        select = stage.select
        aliases = self.aliases(select)
        target_aliases = [alias for alias, name in aliases.items() if name == table_name]
        if not target_aliases:
            meta["fallback"] = "derived_or_unresolved_source"
            return all_rows, meta
        joins = select.args.get("joins") or []
        if stage.kind == "join":
            # The new right input has not participated in this join yet.
            right = joins[stage.join_index].this
            if (
                isinstance(right, exp.Table)
                and aliases.get(right.alias_or_name.casefold()) == table_name
            ):
                return all_rows, {**meta, "kind": "join_right_input"}
            joins = joins[: stage.join_index]
        prefix = exp.Select(expressions=[])
        if select.args.get("from_") is None:
            meta["fallback"] = "missing_from"
            return all_rows, meta
        prefix.set("from_", select.args["from_"].copy())
        prefix.set("joins", [j.copy() for j in joins])
        if stage.kind not in ("join", "filter") and select.args.get("where") is not None:
            prefix.set("where", select.args["where"].copy())
        # Preserve any WITH definitions needed by this block, inner overriding outer.
        ctes = {}
        node = select
        chain = []
        while node is not None:
            chain.append(node)
            node = node.parent
        recursive = False
        for node in reversed(chain):
            with_ = node.args.get("with_")
            if with_ is not None:
                recursive |= bool(with_.args.get("recursive"))
                for cte in with_.expressions:
                    ctes[cte.alias_or_name] = cte.copy()
        if ctes:
            prefix.set("with_", exp.With(expressions=list(ctes.values()), recursive=recursive))
        # SQLite hidden rowid is stable under the materializer's insertion order.
        rowid_name = next(
            (
                name
                for name in ("_rowid_", "rowid", "oid")
                if name.casefold() not in {str(c).casefold() for c in table["table_columns"]}
            ),
            None,
        )
        if rowid_name is None:
            meta["fallback"] = "shadowed_rowid"
            return all_rows, meta
        prefix.set(
            "expressions",
            [exp.column(rowid_name, table=alias, quoted=True) for alias in target_aliases],
        )
        prefix.set("distinct", exp.Distinct())
        # For a late projection, propagate the rows selected by an earlier
        # ORDER BY / LIMIT where the projection is not required for DISTINCT.
        # Keep original expressions to resolve ORDER BY aliases and positions.
        if (
            stage.kind == "projection"
            and select.args.get("limit") is not None
            and not select.args.get("distinct")
            and not select.args.get("group")
            and not any(a.find_ancestor(exp.Select) is select for a in select.find_all(exp.AggFunc))
        ):
            prefix.set("distinct", None)
            prefix.set(
                "expressions", [e.copy() for e in select.expressions] + list(prefix.expressions)
            )
            for k in ("order", "limit", "offset"):
                if select.args.get(k) is not None:
                    prefix.set(k, select.args[k].copy())
            meta["top_k"] = True
        if stage.kind in ("projection", "order") and select.args.get("group") is not None:
            # Collapse join multiplicity while retaining all contributors to
            # each surviving group. Do not use gold provenance.
            ids = [
                exp.Anonymous(this="GROUP_CONCAT", expressions=[e.copy()])
                for e in prefix.expressions
            ]
            prefix.set("expressions", [e.copy() for e in select.expressions] + ids)
            prefix.set("distinct", None)
            for k in ("group", "having"):
                if select.args.get(k) is not None:
                    prefix.set(k, select.args[k].copy())
            if (
                stage.kind == "projection"
                and not select.args.get("distinct")
                and select.args.get("limit") is not None
            ):
                for k in ("order", "limit", "offset"):
                    if select.args.get(k) is not None:
                        prefix.set(k, select.args[k].copy())
            meta["group_rows"] = True
        if (
            not joins
            and not prefix.args.get("where")
            and not meta.get("top_k")
            and not meta.get("group_rows")
        ):
            return all_rows, meta
        sql = prefix.sql(dialect="sqlite")
        meta["prefix_sha256"] = digest(sql)
        connection = materialize_sqlite(current)
        started = time.monotonic()
        ticks = 0

        def progress():
            nonlocal ticks
            ticks += 1
            return int(ticks > 10000 or time.monotonic() - started > 2.0)

        connection.set_progress_handler(progress, 1000)
        try:
            connection.execute("PRAGMA query_only=ON")
            result = connection.execute(sql).fetchmany(100001)
            if len(result) > 100000:
                raise RuntimeError("prefix_row_limit")
            selected = sorted(
                {
                    int(x) - 1
                    for row in result
                    for v in row[-len(target_aliases) :]
                    if v is not None
                    for x in str(v).split(",")
                }
            )
            if any(i < 0 or i >= len(all_rows) for i in selected):
                raise RuntimeError("invalid_row_mapping")
            return selected, meta
        except (sqlite3.Error, ValueError, RuntimeError, TypeError, OverflowError) as error:
            meta["fallback"] = "prefix_" + type(error).__name__
            return all_rows, meta
        finally:
            connection.close()


@dataclass
class OnlineExecution:
    state: dict
    records: tuple[ProbeRecord, ...]
    events: list[dict]
    linking_usage: UsageRecord = field(default_factory=UsageRecord)
    proposed: tuple = ()


def run_interleaved(
    entry, candidates, bank, budget, repair, *, mode="active", priority=None, plan_wide=False
):
    """Apply repairs in place on a private working copy. The caller supplies
    repair(state, flagged_base_cells). Only the evaluator needs gold values.
    The default checks eligibility on the full current column and restricts
    findings to active rows. Empty inputs consume no action. The legacy
    interleaved mode restricts evidence too. full_current permits repairs
    everywhere. The deferred control retains active-row eligibility and repairs
    once at the end. stage_fixed uses the entire column for both steps.
    Lower priority values sort first within a SQL stage. With plan_wide=True,
    reserve the highest-ranked applicable actions before operator execution.
    """
    if budget < 0 or mode not in (
        "active",
        "interleaved",
        "full_current",
        "stage_fixed",
        "deferred",
    ):
        raise ValueError("invalid action cap or schedule")
    delayed = mode in ("deferred", "stage_fixed")
    if mode == "deferred":
        mode = "active"
    current = observable(entry)
    inputs = IntermediateInputs(current)

    def order(c):
        key = inputs.order(c)
        if priority is None:
            return key
        return (*key[:-1], priority[c.key], key[-1])

    if plan_wide:
        if priority is None:
            raise ValueError("Plan-wide selection requires a priority for each eligible candidate")
        candidates = sorted(
            (c for c in candidates if c.applicable),
            key=lambda c: (priority[c.key], c.stable_tie_break),
        )[:budget]
        priority = None
    proposed = sorted(candidates, key=order)
    if len({c.key for c in proposed}) != len(proposed):
        raise ValueError("Duplicate detector / column pair")
    tables = dict(iter_tables(current))
    records = []
    events = []
    views = {}
    rows_cache = {}
    for c in proposed:
        if len(records) >= budget:
            break
        t, k = c.key.table, c.key.column
        if c.context.policy != PolicyName.ONLINE:
            raise ValueError("Expected Online context")
        col = c.key.column_ref
        if col not in views:
            tab = tables[t]
            size = len(tab["table_content"])
            if mode in ("interleaved", "active"):
                rows, scope = inputs.rows(current, c)
                active = frozenset(rows)
                mapping = list(range(size)) if mode == "active" else rows
            else:
                mapping = list(range(size))
                active = None
                scope = {"kind": mode, "source_rows": size, "fallback": None}
            # Detector agents inspect only their table (including partners
            # in a possible swap). Rebuild the profile after each edit.
            key = (t, tuple(mapping))
            if key not in rows_cache:
                subtable = {
                    **tab,
                    "table_content": [list(tab["table_content"][i]) for i in mapping],
                }
                rows_cache[key] = {
                    "id_": current["id_"],
                    "_column_labels": current.get("_column_labels", {}),
                    "tables": {"table_names": [t], "tables": [subtable]},
                }
            view = rows_cache[key]
            views[col] = (view, mapping, scope, active)
        view, mapping, scope, active = views[col]
        if mode == "active" and not active:
            ok, reason = False, "empty_operator_input"
        else:
            ok, reason = bank.applicability(view, t, k, c.key.detector)
        event = {
            "stage": scope["kind"],
            "fallback": scope["fallback"],
            "n": len(mapping),
            "size": scope["source_rows"],
            "eligible": ok,
            "initial": c.applicable,
            "index": len(records),
            "det": c.key.detector.value,
            "top_k": scope.get("top_k", False),
            "group": scope.get("group_rows", False),
        }
        if mode == "active":
            event["active_rows"] = len(active)
        events.append(event)
        if not ok:
            continue
        rec = bank.run_probe(view, replace(c, applicable=True, applicability_reason=reason))
        if rec.call_failures or rec.error or rec.status != ProbeStatus.EXECUTED:
            raise RuntimeError("Incomplete detector action")

        def remap(cell, t=t, mapping=mapping):
            if cell.table != t or not 0 <= cell.row < len(mapping):
                raise ValueError("invalid row ID")
            return CellRef(t, cell.column, mapping[cell.row])

        rec = replace(
            rec,
            findings=tuple(replace(f, cell=remap(f.cell)) for f in rec.findings),
            processed_cells=tuple(remap(cell) for cell in rec.processed_cells),
            processed_chunks=tuple(
                tuple(mapping[j] for j in chunk) for chunk in rec.processed_chunks
            ),
        )
        if mode == "active":
            kept = tuple(f for f in rec.findings if f.cell.row in active)
            event["outside_findings"] = len(rec.findings) - len(kept)
            rec = replace(rec, findings=kept)
        records.append(rec)
        flags = frozenset(f.cell for f in rec.findings)
        before = {v: cell_value(current, v) for v in flags}
        if not delayed and flags:
            repair(current, flags)
        event["changed"] = sum(cell_value(current, v) != x for v, x in before.items())
        if event["changed"]:
            views.clear()
            rows_cache.clear()
    if delayed:
        repair(current, frozenset(f.cell for r in records for f in r.findings))
    return OnlineExecution(current, tuple(records), events)


@dataclass
class InterleavedOnlinePolicy:
    """Online entry point for new workloads. BatchPolicy implements the fixed-order control.

    A callback applies the supplied repair mechanism to the flagged coordinates
    on the working copy. Source SQL and links must refer to the same question.
    """

    bank: object
    question_linker: object | None = None
    seed: int = 42
    local_subqueries: bool = False  # v1 plan catalog used by the original comparison
    mode: str = "active"
    include_literals: bool = True

    def run(
        self,
        entry,
        *,
        physical_source,
        question,
        repair,
        budget=None,
        sql=None,
        priority_fn=None,
        plan_wide=False,
    ):
        from .detector_bank import InMemoryProbeCache, SharedDetectorBank
        from .plan_scope import SchemaLinkResult, analyze_plan
        from .policies import _online_candidates, _schema_only_entry
        from .taxonomy import ALL_ERROR_TYPES

        current = observable(entry)
        if sql is not None:
            current["SQL"] = sql
        current["Question"] = question
        if budget is None:
            budget = sum(len(t["table_columns"]) for _, t in iter_tables(current))
        analysis = analyze_plan(
            current, current["SQL"], local_scope_resolution=self.local_subqueries
        )
        links = (
            self.question_linker.link(question, _schema_only_entry(entry))
            if self.question_linker is not None
            else SchemaLinkResult((), {})
        )
        # Default workloads start each question independently. Reuse experiments
        # pass an explicit, input-validated persistent bank to run_interleaved.
        bank = self.bank
        if isinstance(bank, SharedDetectorBank):
            bank = copy.copy(bank)
            bank.cache = InMemoryProbeCache()
            bank.embedding_cache = {}
            bank._profiled_entry = None
        candidates = _online_candidates(
            bank,
            current,
            physical_source,
            question,
            analysis,
            ALL_ERROR_TYPES,
            seed=self.seed,
            policy=PolicyName.ONLINE,
            partition="online",
            question_links=links,
            include_literals=self.include_literals,
        )
        priority = priority_fn(candidates) if priority_fn is not None else None
        result = run_interleaved(
            current,
            candidates,
            bank,
            budget,
            repair,
            mode=self.mode,
            priority=priority,
            plan_wide=plan_wide,
        )
        result.proposed = tuple(candidates)
        result.linking_usage = links.usage
        return result

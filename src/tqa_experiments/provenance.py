"""Answer-scope provenance via rowid-threaded operator execution.

Given an entry (GT ``SQL`` + clean ``tables``), compute the **answer-relevant base-cell scope**:
which base cells (table, col, row) are gating (decide membership), aggregate inputs, or answer
outputs. See ``docs/answer_scope_provenance_spec.md`` for the per-operator rules and acceptance
tests.

The operator interpreter handles scans, selection, joins, projection, aggregation, set operations,
subqueries, top-k, and distinct. Its interpreted answer is always checked against the experiment's
shared reference-execution environment before its scope is accepted.

  - GATING for membership predicates is *structural*: all rows of the WHERE / JOIN-ON columns
    (the spec's all-evaluated-rows rule; over-inclusive but sufficient for post-filter joins).
  - ANSWER is *where-provenance*: the specific base cell each output value was copied from
    (dedup-correct — no value-coincidence spurious cells).
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import sqlglot
from sqlglot import expressions as exp

from .execution import QueryExecutionError, execute_reference

Cell = tuple  # (table, col, row_idx)


@dataclass
class Scope:
    gating: dict[Cell, set[str]] = field(default_factory=dict)   # cell -> {subrole}
    agg_in: set[Cell] = field(default_factory=set)
    answer: set[Cell] = field(default_factory=set)
    value_in: set[Cell] = field(default_factory=set)

    def add_gating(self, cells, role: str):
        for c in cells:
            self.gating.setdefault(c, set()).add(role)

    def all_cells(self) -> set[Cell]:
        # agg_in is retained as a legacy aggregate diagnostic. Returned aggregate
        # inputs are already in answer/value_in; HAVING and ORDER inputs are gating.
        # Including the broader legacy set here can create cells with no manuscript
        # dependency role, so the operational scope is exactly the three classes.
        return set(self.gating) | self.answer

    def output_dependencies(self) -> set[Cell]:
        """Cells propagated directly to returned values."""
        return self.answer - self.value_in

    def value_dependencies(self) -> set[Cell]:
        """Cells used to derive returned values through arithmetic or aggregation."""
        return set(self.value_in)

    def roles_for(self, cell: Cell) -> frozenset[str]:
        roles = set()
        if cell in self.gating:
            roles.add("gating")
        if cell in self.value_in:
            roles.add("value")
        if cell in self.output_dependencies():
            roles.add("output")
        return frozenset(roles)

    def primary_role(self, cell: Cell) -> str | None:
        """Return a unique benchmark stratum using gating > value > output precedence."""
        roles = self.roles_for(cell)
        for role in ("gating", "value", "output"):
            if role in roles:
                return role
        return None


class PTuple:
    """A provenance-annotated tuple: attribute values + where-provenance + row lineage."""
    __slots__ = ("attrs", "lineage")

    def __init__(self, attrs: dict, lineage: frozenset):
        self.attrs = attrs          # (table, col) -> (value, frozenset[Cell])
        self.lineage = lineage      # frozenset[(table, row_idx)]

    def merge(self, other: "PTuple") -> "PTuple":
        a = dict(self.attrs); a.update(other.attrs)
        return PTuple(a, self.lineage | other.lineage)


# ─────────────────────────────────────────────────────────────────────────────
# Table access + name resolution
# ─────────────────────────────────────────────────────────────────────────────
def _tables(entry: dict) -> dict[str, dict]:
    names = entry["tables"]["table_names"]
    out = {}
    for i, tn in enumerate(names):
        t = entry["tables"]["tables"][i]
        out[tn] = {"cols": list(t["table_columns"]), "rows": t.get("table_content", [])}
    return out


def _alias_map(tree, names) -> dict[str, str]:
    """alias/table (lower) -> real table name (case-insensitive)."""
    real = {n.lower(): n for n in names}
    m: dict[str, str] = {}
    for t in tree.find_all(exp.Table):
        tl = t.name.lower()
        if tl in real:
            m[tl] = real[tl]
            a = (t.alias_or_name or "").lower()
            if a:
                m[a] = real[tl]
    return m


def _local_amap(sel, names) -> dict[str, str]:
    """alias/table -> real table, restricted to THIS select's own FROM/JOIN (not subqueries).

    Using a per-select map is essential: a bare column (e.g. ``sid``) present in multiple tables
    must resolve against the current select's scope, not the whole query's tables.
    """
    real = {n.lower(): n for n in names}
    m: dict[str, str] = {}
    frm = sel.args.get("from_") or sel.args.get("from")
    for s in ([frm] if frm else []) + list(sel.args.get("joins", [])):
        for t in s.find_all(exp.Table):
            tl = t.name.lower()
            if tl in real:
                m[tl] = real[tl]
                a = (t.alias_or_name or "").lower()
                if a:
                    m[a] = real[tl]
    return m


def _resolve_col(col: exp.Column, amap: dict, tables: dict) -> Cell | None:
    """Column node -> (real_table, real_col), case-insensitive; None if unresolved."""
    cl = col.name.lower()
    tref = (col.table or "").lower()
    cands = [amap[tref]] if (tref and tref in amap) else list(dict.fromkeys(amap.values()))
    for rt in cands:
        for c in tables.get(rt, {}).get("cols", []):
            if c.lower() == cl:
                return (rt, c)
    return None


def _cols_in(node, amap, tables) -> set[tuple[str, str]]:
    """All (real_table, real_col) referenced anywhere inside *node*."""
    out = set()
    for c in node.find_all(exp.Column):
        r = _resolve_col(c, amap, tables)
        if r:
            out.add(r)
    return out


def _all_cells(tables, cols: set[tuple[str, str]]) -> set[Cell]:
    """Every base cell (all rows) for a set of (table, col)."""
    out = set()
    for (t, c) in cols:
        for ri in range(len(tables[t]["rows"])):
            out.add((t, c, ri))
    return out


# ─────────────────────────────────────────────────────────────────────────────
# Expression evaluation (value + where-provenance)
# ─────────────────────────────────────────────────────────────────────────────
def _num(x):
    try:
        return float(str(x).replace(",", ""))
    except (ValueError, TypeError):
        return None


def _cmp(a, b) -> int | None:
    """SQLite-ish comparison: numeric if both parse, else string. None if either is None."""
    if a is None or b is None:
        return None
    na, nb = _num(a), _num(b)
    if na is not None and nb is not None:
        return (na > nb) - (na < nb)
    sa, sb = str(a), str(b)
    return (sa > sb) - (sa < sb)


def _subquery_values(sel, tables, ctx, node_key):
    """Run an (uncorrelated) subquery once, cache it, fold its cells into gating."""
    cache = ctx["cache"]
    if node_key not in cache:
        if _correlated(sel, tables):
            raise Unsupported("correlated subquery")
        rows, sscope = _run_select(sel, tables)
        ctx["scope"].add_gating(sscope.all_cells(), "subquery")
        cache[node_key] = [r.values[0] if r.values else None for r in rows]
    return cache[node_key]


def _ev(node, tup: PTuple, amap, tables, ctx=None) -> tuple[Any, frozenset]:
    """Evaluate a scalar/predicate expression on *tup* -> (value, src cells)."""
    if isinstance(node, exp.Paren):
        return _ev(node.this, tup, amap, tables, ctx)
    if isinstance(node, exp.Column):
        key = _resolve_col(node, amap, tables)
        if key and key in tup.attrs:
            return tup.attrs[key]
        if key is None and getattr(node.this, "quoted", False):
            return node.name, frozenset()   # SQLite: double-quoted non-column = string literal
        return None, frozenset()
    if isinstance(node, exp.Literal):
        return (node.name if node.is_string else _num(node.name)), frozenset()
    if isinstance(node, exp.Boolean):
        return bool(node.this), frozenset()
    if isinstance(node, exp.Null):
        return None, frozenset()
    if isinstance(node, exp.Cast):
        return _ev(node.this, tup, amap, tables, ctx)
    if isinstance(node, exp.Subquery):
        if ctx is None:
            raise Unsupported("subquery outside supported context")
        vals = _subquery_values(node.this, tables, ctx, id(node))
        return (vals[0] if vals else None), frozenset()

    if isinstance(node, (exp.And, exp.Or)):
        lv, ls = _ev(node.left, tup, amap, tables, ctx)
        rv, rs = _ev(node.right, tup, amap, tables, ctx)
        val = (bool(lv) and bool(rv)) if isinstance(node, exp.And) else (bool(lv) or bool(rv))
        return val, ls | rs
    if isinstance(node, exp.Not):
        v, s = _ev(node.this, tup, amap, tables, ctx)
        return (not bool(v)), s
    if isinstance(node, exp.Is):
        lv, ls = _ev(node.left, tup, amap, tables, ctx)
        rv, rs = _ev(node.right, tup, amap, tables, ctx)
        return (lv is None if rv is None else lv == rv), ls | rs

    if isinstance(node, (exp.EQ, exp.NEQ, exp.GT, exp.GTE, exp.LT, exp.LTE)):
        lv, ls = _ev(node.left, tup, amap, tables, ctx)
        rv, rs = _ev(node.right, tup, amap, tables, ctx)
        c = _cmp(lv, rv)
        src = ls | rs
        if c is None:
            return False, src
        res = {exp.EQ: c == 0, exp.NEQ: c != 0, exp.GT: c > 0,
               exp.GTE: c >= 0, exp.LT: c < 0, exp.LTE: c <= 0}[type(node)]
        return res, src
    if isinstance(node, exp.Like):
        lv, ls = _ev(node.this, tup, amap, tables, ctx)
        rv, rs = _ev(node.expression, tup, amap, tables, ctx)
        src = ls | rs
        if lv is None or rv is None:
            return False, src
        import re as _re
        pat = "^" + _re.escape(str(rv)).replace("%", ".*").replace("_", ".") + "$"
        return bool(_re.match(pat, str(lv), _re.IGNORECASE | _re.DOTALL)), src
    if isinstance(node, exp.In):
        lv, ls = _ev(node.this, tup, amap, tables, ctx)
        q = node.args.get("query")
        if q is not None:
            if ctx is None:
                raise Unsupported("IN-subquery outside context")
            subsel = q.this if isinstance(q, exp.Subquery) else q
            vals = _subquery_values(subsel, tables, ctx, id(node))
            return any(_cmp(lv, x) == 0 for x in vals), ls
        src = set(ls); hit = False
        for e in node.expressions:
            rv, rs = _ev(e, tup, amap, tables, ctx)
            src |= rs
            if _cmp(lv, rv) == 0:
                hit = True
        return hit, frozenset(src)
    if isinstance(node, (exp.Add, exp.Sub, exp.Mul, exp.Div)):
        lv, ls = _ev(node.left, tup, amap, tables, ctx)
        rv, rs = _ev(node.right, tup, amap, tables, ctx)
        a, b = _num(lv), _num(rv)
        src = ls | rs
        if a is None or b is None:
            return None, src
        value = {
            exp.Add: a + b,
            exp.Sub: a - b,
            exp.Mul: a * b,
            exp.Div: (a / b if b else None),
        }[type(node)]
        return value, src

    # Unknown expression: no value, but still surface its columns as provenance.
    src = frozenset(
        c for col in node.find_all(exp.Column)
        for c in ([tup.attrs.get(_resolve_col(col, amap, tables), (None, frozenset()))[1]])
    )
    flat = frozenset().union(*src) if src else frozenset()
    return None, flat


# ─────────────────────────────────────────────────────────────────────────────
# Scan + join
# ─────────────────────────────────────────────────────────────────────────────
def _scan(tables, rt) -> list[PTuple]:
    cols = tables[rt]["cols"]
    out = []
    for ri, row in enumerate(tables[rt]["rows"]):
        attrs = {}
        for ci, c in enumerate(cols):
            v = row[ci] if ci < len(row) else None
            attrs[(rt, c)] = (v, frozenset({(rt, c, ri)}))
        out.append(PTuple(attrs, frozenset({(rt, ri)})))
    return out


def _from_tables(sel, amap, tables) -> list[str]:
    """Real tables in the FROM clause (base tables only, Phase 1)."""
    out = []
    frm = sel.args.get("from_") or sel.args.get("from")
    if frm:
        for t in frm.find_all(exp.Table):
            r = amap.get(t.name.lower())
            if r:
                out.append(r)
    return out


# ─────────────────────────────────────────────────────────────────────────────
# Aggregation helpers (Phase 2)
# ─────────────────────────────────────────────────────────────────────────────
_AGG_NAMES = {"Sum", "Count", "Avg", "Min", "Max"}


def _cells_from(cur, cols) -> set[Cell]:
    """Union of base cells for a set of (table, col) across the given tuples."""
    out = set()
    for t in cur:
        for c in cols:
            if c in t.attrs:
                out |= set(t.attrs[c][1])
    return out


def _agg_input_cells(aggnode, members, amap, tables) -> set[Cell]:
    return _cells_from(members, _cols_in(aggnode, amap, tables))


def _agg_value(aggnode, members, amap, tables):
    name = type(aggnode).__name__
    arg = aggnode.this
    distinct = False
    if isinstance(arg, exp.Distinct):
        distinct = True
        arg = arg.expressions[0] if arg.expressions else None
    if name == "Count":
        if arg is None or isinstance(arg, exp.Star):
            return len(members)
        vs = [v for t in members for (v, _) in [_ev(arg, t, amap, tables)]
              if v is not None and str(v) != ""]
        return len(set(map(str, vs))) if distinct else len(vs)
    vals = [v for t in members for (v, _) in [_ev(arg, t, amap, tables)] if v is not None]
    if distinct:
        seen = set(); uniq = []
        for v in vals:
            if str(v) not in seen:
                seen.add(str(v)); uniq.append(v)
        vals = uniq
    if name in ("Sum", "Avg"):
        nums = [n for n in map(_num, vals) if n is not None]
        if not nums:
            return None
        return sum(nums) if name == "Sum" else sum(nums) / len(nums)
    if name in ("Min", "Max"):
        if not vals:
            return None
        best = vals[0]
        for v in vals[1:]:
            c = _cmp(v, best)
            if c is not None and ((name == "Min" and c < 0) or (name == "Max" and c > 0)):
                best = v
        return best
    return None


def _ev_group(node, members, amap, tables) -> tuple[Any, frozenset]:
    """Evaluate an expression that may contain aggregates over a group of tuples."""
    if isinstance(node, exp.Paren):
        return _ev_group(node.this, members, amap, tables)
    if isinstance(node, exp.Cast):
        return _ev_group(node.this, members, amap, tables)
    if type(node).__name__ in _AGG_NAMES:
        return _agg_value(node, members, amap, tables), frozenset(_agg_input_cells(node, members, amap, tables))
    if isinstance(node, exp.Column):
        # group-key value is shared across members; its provenance is ALL members' cells.
        key = _resolve_col(node, amap, tables)
        if key is None and getattr(node.this, "quoted", False):
            return node.name, frozenset()
        val, src2 = None, set()
        for t in members:
            if key in t.attrs:
                v, ss = t.attrs[key]
                if val is None:
                    val = v
                src2 |= set(ss)
        return val, frozenset(src2)
    if isinstance(node, exp.Literal):
        return (node.name if node.is_string else _num(node.name)), frozenset()
    if isinstance(node, (exp.And, exp.Or)):
        lv, ls = _ev_group(node.left, members, amap, tables)
        rv, rs = _ev_group(node.right, members, amap, tables)
        val = (bool(lv) and bool(rv)) if isinstance(node, exp.And) else (bool(lv) or bool(rv))
        return val, ls | rs
    if isinstance(node, exp.Not):
        v, s = _ev_group(node.this, members, amap, tables)
        return (not bool(v)), s
    if isinstance(node, (exp.EQ, exp.NEQ, exp.GT, exp.GTE, exp.LT, exp.LTE)):
        lv, ls = _ev_group(node.left, members, amap, tables)
        rv, rs = _ev_group(node.right, members, amap, tables)
        c = _cmp(lv, rv); src = ls | rs
        if c is None:
            return False, src
        res = {exp.EQ: c == 0, exp.NEQ: c != 0, exp.GT: c > 0,
               exp.GTE: c >= 0, exp.LT: c < 0, exp.LTE: c <= 0}[type(node)]
        return res, src
    if isinstance(node, (exp.Add, exp.Sub, exp.Mul, exp.Div)):
        lv, ls = _ev_group(node.left, members, amap, tables)
        rv, rs = _ev_group(node.right, members, amap, tables)
        a, b = _num(lv), _num(rv); src = ls | rs
        if a is None or b is None:
            return None, src
        v = {exp.Add: a + b, exp.Sub: a - b, exp.Mul: a * b,
             exp.Div: (a / b if b else None)}[type(node)]
        return v, src
    return None, frozenset()


# ─────────────────────────────────────────────────────────────────────────────
# Phase 3 helpers: correlation, subquery-safe columns, order/limit
# ─────────────────────────────────────────────────────────────────────────────
class Unsupported(Exception):
    pass


class OutRow:
    """A row emitted by a (sub)SELECT: output values + per-column provenance + lineage."""
    __slots__ = ("values", "srcs", "lineage")

    def __init__(self, values, srcs, lineage):
        self.values = values
        self.srcs = srcs
        self.lineage = lineage


def _local_aliases(sel) -> set[str]:
    out = set()
    frm = sel.args.get("from_") or sel.args.get("from")
    srcs = ([frm] if frm else []) + list(sel.args.get("joins", []))
    for s in srcs:
        for t in s.find_all(exp.Table):
            out.add(t.name.lower())
            if t.alias_or_name:
                out.add(t.alias_or_name.lower())
    return out


def _correlated(sel, tables) -> bool:
    """True if the subquery references a table/alias not defined in its own FROM/JOIN."""
    local = _local_aliases(sel)
    for c in sel.find_all(exp.Column):
        tref = (c.table or "").lower()
        if tref and tref not in local:
            return True
    return False


def _cols_outside_subquery(node, amap, tables) -> set[tuple[str, str]]:
    """Columns referenced directly in *node* but NOT inside a nested Subquery."""
    out = set()
    for c in node.find_all(exp.Column):
        p, nested = c.parent, False
        while p is not None and p is not node:
            if isinstance(p, exp.Subquery):
                nested = True
                break
            p = p.parent
        if nested:
            continue
        r = _resolve_col(c, amap, tables)
        if r:
            out.add(r)
    return out


def _limit_n(limit) -> int | None:
    if limit is None:
        return None
    e = limit.expression if hasattr(limit, "expression") else limit.args.get("expression")
    try:
        return int(e.name)
    except Exception:
        return None


# ─────────────────────────────────────────────────────────────────────────────
# Recursive SELECT / set-op evaluation
# ─────────────────────────────────────────────────────────────────────────────
def _run_setop(node, tables) -> tuple[list[OutRow], Scope]:
    rowsL, scopeL = _run_select(node.this, tables)
    rowsR, scopeR = _run_select(node.expression, tables)
    scope = Scope()
    for src in (scopeL, scopeR):        # fold branch gating + agg_in
        for c, roles in src.gating.items():
            scope.gating.setdefault(c, set()).update(roles)
        scope.agg_in |= src.agg_in
        scope.value_in |= src.value_in

    out: list[OutRow] = []
    if isinstance(node, exp.Union):
        # structural: no comparison gating; answer = both branches' outputs
        for r in rowsL + rowsR:
            for s in r.srcs:
                scope.answer |= set(s)
            out.append(r)
        return (_dedup(out) if node.args.get('distinct') else out), scope

    # INTERSECT / EXCEPT compare by full-row value; branch output cells decide membership.
    scope.add_gating(scopeL.answer, "membership")
    role = "intersect" if isinstance(node, exp.Intersect) else "anti_join"
    scope.add_gating(scopeR.answer, role)
    valsR = {tuple(map(str, r.values)) for r in rowsR}
    for r in rowsL:
        present = tuple(map(str, r.values)) in valsR
        keep = present if isinstance(node, exp.Intersect) else (not present)
        if keep:
            for s in r.srcs:
                scope.answer |= set(s)
            out.append(r)
    return _dedup(out), scope


def _run_select(node, tables) -> tuple[list[OutRow], Scope]:
    from collections import defaultdict

    if isinstance(node, (exp.Union, exp.Intersect, exp.Except)):
        return _run_setop(node, tables)
    if not isinstance(node, exp.Select):
        raise Unsupported("unexpected node type")
    sel = node
    amap = _local_amap(sel, list(tables.keys()))
    scope = Scope()
    ctx = {"scope": scope, "cache": {}}

    frm = sel.args.get("from_") or sel.args.get("from")
    if frm and frm.find(exp.Subquery):
        raise Unsupported("derived table (subquery in FROM)")
    for pe in sel.expressions:
        if pe.find(exp.Subquery) or pe.find(exp.Select):
            raise Unsupported("subquery in SELECT list")

    base = _from_tables(sel, amap, tables)
    if not base:
        raise Unsupported("no base table")
    cur = _scan(tables, base[0])

    for join in sel.args.get("joins", []):
        jt = next((amap.get(t.name.lower()) for t in join.find_all(exp.Table)
                   if amap.get(t.name.lower())), None)
        if jt is None:
            raise Unsupported("unresolved join table")
        right = _scan(tables, jt)
        on = join.args.get("on")
        kind = (join.args.get("side") or "").upper()
        if on is not None:
            scope.add_gating(_all_cells(tables, _cols_in(on, amap, tables)), "join_key")
        merged: list[PTuple] = []
        for l in cur:
            matched = False
            for r in right:
                m = l.merge(r)
                if on is None or bool(_ev(on, m, amap, tables, ctx)[0]):
                    merged.append(m); matched = True
            if not matched and kind == "LEFT":
                merged.append(l)
        cur = merged

    where = sel.args.get("where")
    if where is not None:
        pred = where.this
        # structural filter gating = columns not inside a subquery (subquery cells fold in via _ev)
        scope.add_gating(_all_cells(tables, _cols_outside_subquery(pred, amap, tables)), "filter")
        cur = [t for t in cur if bool(_ev(pred, t, amap, tables, ctx)[0])]

    group_node = sel.args.get("group")
    having = sel.args.get("having")
    order = sel.args.get("order")
    limit = sel.args.get("limit")
    select_aggs = [n for e in sel.expressions for n in e.find_all(exp.AggFunc)]

    out: list[OutRow] = []

    # ── non-aggregated ───────────────────────────────────────────────────────
    if group_node is None and not select_aggs and having is None:
        cand = cur
        if order is not None:
            for o in order.expressions:
                scope.add_gating(_cells_from(cand, _cols_in(o.this, amap, tables)), "order")
            desc = bool(order.expressions and order.expressions[0].args.get("desc"))
            cand = sorted(cand, key=lambda t: _sortkey(order, t, amap, tables, ctx), reverse=desc)
        n = _limit_n(limit)
        if n is not None:
            cand = cand[:n]
        for t in cand:
            vals, srcs = [], []
            for proj in sel.expressions:
                e = proj.this if isinstance(proj, exp.Alias) else proj
                if isinstance(e, exp.Star):
                    for (_v, s) in t.attrs.values():
                        scope.answer |= set(s)
                    continue
                v, s = _ev(e, t, amap, tables, ctx)
                vals.append(v); srcs.append(frozenset(s)); scope.answer |= set(s)
                if not isinstance(e, exp.Column):
                    scope.value_in |= set(s)
            out.append(OutRow(tuple(vals), tuple(srcs), t.lineage))
        return _distinct(out, sel), scope

    # ── aggregated ───────────────────────────────────────────────────────────
    group_cols = []
    if group_node is not None:
        for g in group_node.expressions:
            r = _resolve_col(g, amap, tables) if isinstance(g, exp.Column) else None
            if r is None:
                raise Unsupported("non-column GROUP BY")
            group_cols.append(r)

    scope.add_gating(_cells_from(cur, set(group_cols)), "grouping")
    groups: dict[tuple, list] = defaultdict(list)
    for t in cur:
        key = tuple(t.attrs.get(gc, (None, None))[0] for gc in group_cols)
        groups[key].append(t)

    if having is not None:
        scope.add_gating(_cells_from(cur, _cols_in(having.this, amap, tables)), "having")
    all_aggs = list(select_aggs) + (list(having.find_all(exp.AggFunc)) if having is not None else [])
    for a in all_aggs:
        scope.agg_in |= _agg_input_cells(a, cur, amap, tables)
    if order is not None:
        for a in order.find_all(exp.AggFunc):
            scope.agg_in |= _agg_input_cells(a, cur, amap, tables)

    passing = [(k, m) for k, m in groups.items()
               if having is None or bool(_ev_group(having.this, m, amap, tables)[0])]

    if order is not None:
        cells = set()
        for o in order.expressions:
            for _k, m in passing:
                cells |= set(_ev_group(o.this, m, amap, tables)[1])
        scope.add_gating(cells, "order")
        desc = bool(order.expressions and order.expressions[0].args.get("desc"))
        passing = sorted(passing, key=lambda km: _sortkey_group(order, km[1], amap, tables), reverse=desc)
    n = _limit_n(limit)
    if n is not None:
        passing = passing[:n]

    for _key, members in passing:
        vals, srcs = [], []
        for proj in sel.expressions:
            e = proj.this if isinstance(proj, exp.Alias) else proj
            if isinstance(e, exp.Star):
                for t in members:
                    for (_v, s) in t.attrs.values():
                        scope.answer |= set(s)
                continue
            v, s = _ev_group(e, members, amap, tables)
            vals.append(v); srcs.append(frozenset(s)); scope.answer |= set(s)
            if not isinstance(e, exp.Column):
                scope.value_in |= set(s)
        lineage = frozenset().union(*[m.lineage for m in members]) if members else frozenset()
        out.append(OutRow(tuple(vals), tuple(srcs), lineage))
    return _distinct(out, sel), scope


def _dedup(out):
    seen = set(); dd = []
    for r in out:
        k = tuple(map(str, r.values))
        if k not in seen:
            seen.add(k); dd.append(r)
    return dd


def _distinct(out, sel):
    """Deduplicate output rows for SELECT DISTINCT (scope.answer already keeps all cells)."""
    if not sel.args.get("distinct"):
        return out
    seen = set(); dd = []
    for r in out:
        k = tuple(map(str, r.values))
        if k not in seen:
            seen.add(k); dd.append(r)
    return dd


def _sortkey(order, t, amap, tables, ctx):
    ks = []
    for o in order.expressions:
        v = _ev(o.this, t, amap, tables, ctx)[0]
        n = _num(v)
        ks.append((0, n) if n is not None else (1, str(v)))
    return ks


def _sortkey_group(order, members, amap, tables):
    ks = []
    for o in order.expressions:
        v = _ev_group(o.this, members, amap, tables)[0]
        n = _num(v)
        ks.append((0, n) if n is not None else (1, str(v)))
    return ks


def _norm_val(x):
    try:
        f = float(str(x))
        return str(int(f)) if f == int(f) else f"{f:.4f}"
    except (ValueError, TypeError):
        return str(x)


def _norm_rows(rows_values):
    return sorted([_norm_val(x) for x in vals] for vals in rows_values)


def compute_answer_scope(entry: dict, validate: bool = True) -> Scope:
    """Compute the answer-relevant base-cell scope for *entry*.

    If ``validate`` (default), the interpreter's own answer is cross-checked against SQLite and
    ``Unsupported`` is raised on any disagreement — so a shape the interpreter executes *wrongly*
    falls back to the heuristic rather than emitting untrustworthy provenance.
    """
    tree = sqlglot.parse_one((entry.get("SQL") or "").strip(), dialect="sqlite")
    tables = _tables(entry)
    rows, scope = _run_select(tree, tables)
    if validate:
        try:
            gold = _norm_rows(execute_reference(entry))
        except QueryExecutionError as exc:
            raise Unsupported(f"SQLite execution failed: {exc!r}")
        if _norm_rows([list(r.values) for r in rows]) != gold:
            raise Unsupported("interpreter answer disagrees with SQLite (unreliable provenance)")
    return scope

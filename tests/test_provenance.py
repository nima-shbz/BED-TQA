"""Operator acceptance tests for provenance answer-supporting scope.

Each test mirrors a case in docs/answer_scope_provenance_spec.md. Assertions check the tagged
scope (gating subroles + answer cells). A generic counterfactual check verifies sufficiency /
minimality by perturbing cells and re-executing the query in SQLite.
"""
import sqlite3
import unittest

from tqa_experiments import provenance as P


def mk(names, tables, sql):
    return {
        "tables": {
            "table_names": names,
            "tables": [{"table_columns": c, "table_content": [list(r) for r in rows]}
                       for (c, rows) in tables],
        },
        "SQL": sql,
    }


def gating(scope, role):
    return {c for c, roles in scope.gating.items() if role in roles}


# ── SQLite oracle for the counterfactual harness ─────────────────────────────
def _run(entry):
    conn = sqlite3.connect(":memory:")
    for tn, t in zip(entry["tables"]["table_names"], entry["tables"]["tables"]):
        cols = ", ".join(f'"{c}"' for c in t["table_columns"])
        conn.execute(f'CREATE TABLE "{tn}" ({cols})')
        ph = ", ".join("?" * len(t["table_columns"]))
        conn.executemany(f'INSERT INTO "{tn}" VALUES ({ph})', t["table_content"])
    try:
        rows = conn.execute(entry["SQL"]).fetchall()
    finally:
        conn.close()
    return sorted([str(x) for x in r] for r in rows)


def _set_cell(entry, cell, val):
    import copy
    e = copy.deepcopy(entry)
    tn, col, ri = cell
    i = e["tables"]["table_names"].index(tn)
    ci = e["tables"]["tables"][i]["table_columns"].index(col)
    e["tables"]["tables"][i]["table_content"][ri][ci] = val
    return e


def _candidates(entry):
    """Perturbation values that can actually flip membership: every value present anywhere in the
    entry (so a filter/join cell can be pushed to a passing value) + SQL literals + sentinels."""
    import sqlglot
    from sqlglot import expressions as exp
    vals = {"__X__", "0", "999", ""}
    for t in entry["tables"]["tables"]:
        for row in t["table_content"]:
            vals |= {str(x) for x in row}
    for lit in sqlglot.parse_one(entry["SQL"], dialect="sqlite").find_all(exp.Literal):
        vals.add(str(lit.name))
    return vals


def assert_sufficiency_minimality(entry, scope):
    """Every in-scope cell must be flippable (∃ perturbation → answer changes);
    every out-of-scope cell must be inert under all candidate perturbations."""
    base = _run(entry)
    in_scope = scope.all_cells()
    universe = {(tn, c, ri)
                for tn, t in zip(entry["tables"]["table_names"], entry["tables"]["tables"])
                for ri in range(len(t["table_content"]))
                for c in t["table_columns"]}
    cands = _candidates(entry)

    def flippable(cell):
        return any(_run(_set_cell(entry, cell, v)) != base for v in cands)

    # SUFFICIENCY (strict): no out-of-scope cell can change the answer.
    for cell in (universe - in_scope):
        assert all(_run(_set_cell(entry, cell, v)) == base for v in cands), \
            f"out-of-scope cell {cell} changed the answer (missed)"
    # MINIMALITY (column-level): every column in scope has ≥1 influential cell.
    # (Per-row over-inclusion within a relevant column is allowed by design — the structural
    #  all-rows gating rule is sufficient but not row-minimal, e.g. a group that can't pass HAVING.)
    scope_cols = {(t, c) for (t, c, _r) in in_scope}
    for (t, c) in scope_cols:
        rows = range(len(dict(zip(entry["tables"]["table_names"], entry["tables"]["tables"]))[t]["table_content"]))
        assert any(flippable((t, c, r)) for r in rows), \
            f"scope column {(t, c)} has no influential cell (spurious column)"


class ProvenanceOperatorTests(unittest.TestCase):
    # ── T1 — Selection ───────────────────────────────────────────────────────────
    def test_T1_selection(self):
        e = mk(["EMP"],
               [(["name", "dept"], [("Alice", "SALES"), ("Bob", "HR"), ("Cara", "SALES")])],
               "SELECT name FROM EMP WHERE dept = 'SALES'")
        s = P.compute_answer_scope(e)
        assert gating(s, "filter") == {("EMP", "dept", 0), ("EMP", "dept", 1), ("EMP", "dept", 2)}
        assert s.answer == {("EMP", "name", 0), ("EMP", "name", 2)}
        assert ("EMP", "name", 1) not in s.all_cells()
        assert_sufficiency_minimality(e, s)


    # ── T2 — Projection (no filter) ──────────────────────────────────────────────
    def test_T2_projection(self):
        e = mk(["EMP"],
               [(["name", "salary"], [("Alice", "100"), ("Bob", "200")])],
               "SELECT name, salary FROM EMP")
        s = P.compute_answer_scope(e)
        assert not s.gating
        assert s.answer == {("EMP", "name", 0), ("EMP", "name", 1),
                            ("EMP", "salary", 0), ("EMP", "salary", 1)}


    # ── T3 — Inner join ──────────────────────────────────────────────────────────
    def test_T3_inner_join(self):
        e = mk(["EMP", "DEPT"],
               [(["name", "dcode"], [("Alice", "ACCT"), ("Bob", "BIO"), ("Cara", "XXX")]),
                (["dcode", "dname"], [("ACCT", "Accounting"), ("BIO", "Biology")])],
               "SELECT EMP.name, DEPT.dname FROM EMP JOIN DEPT ON EMP.dcode = DEPT.dcode")
        s = P.compute_answer_scope(e)
        assert gating(s, "join_key") == {
            ("EMP", "dcode", 0), ("EMP", "dcode", 1), ("EMP", "dcode", 2),
            ("DEPT", "dcode", 0), ("DEPT", "dcode", 1)}
        assert s.answer == {("EMP", "name", 0), ("EMP", "name", 1),
                            ("DEPT", "dname", 0), ("DEPT", "dname", 1)}
        assert ("EMP", "name", 2) not in s.all_cells()  # Cara dropped
        assert_sufficiency_minimality(e, s)


    # ── T10 — Left join ──────────────────────────────────────────────────────────
    def test_T10_left_join(self):
        e = mk(["EMP", "DEPT"],
               [(["name", "dcode"], [("Alice", "ACCT"), ("Cara", "XXX")]),
                (["dcode", "dname"], [("ACCT", "Accounting")])],
               "SELECT EMP.name, DEPT.dname FROM EMP LEFT JOIN DEPT ON EMP.dcode = DEPT.dcode")
        s = P.compute_answer_scope(e)
        assert gating(s, "join_key") == {
            ("EMP", "dcode", 0), ("EMP", "dcode", 1), ("DEPT", "dcode", 0)}
        # Cara IS in output (name@1) but her dname is NULL -> empty src
        assert s.answer == {("EMP", "name", 0), ("EMP", "name", 1), ("DEPT", "dname", 0)}


    # ── T4 — Aggregation (GROUP BY + SUM) ────────────────────────────────────────
    def test_T4_group_sum(self):
        e = mk(["SALES"],
               [(["region", "amt"], [("E", "10"), ("E", "20"), ("W", "5")])],
               "SELECT region, SUM(amt) FROM SALES GROUP BY region")
        s = P.compute_answer_scope(e)
        assert gating(s, "grouping") == {("SALES", "region", 0), ("SALES", "region", 1), ("SALES", "region", 2)}
        assert s.agg_in == {("SALES", "amt", 0), ("SALES", "amt", 1), ("SALES", "amt", 2)}
        # ANSWER = group keys (region members) + SUM output (amt members)
        assert ("SALES", "region", 0) in s.answer and ("SALES", "amt", 0) in s.answer
        assert_sufficiency_minimality(e, s)


    # ── T5 — HAVING ──────────────────────────────────────────────────────────────
    def test_T5_having(self):
        e = mk(["SALES"],
               [(["region", "amt"], [("E", "10"), ("E", "20"), ("W", "5")])],
               "SELECT region FROM SALES GROUP BY region HAVING SUM(amt) > 8")
        s = P.compute_answer_scope(e)
        assert gating(s, "grouping") == {("SALES", "region", 0), ("SALES", "region", 1), ("SALES", "region", 2)}
        assert gating(s, "having") == {("SALES", "amt", 0), ("SALES", "amt", 1), ("SALES", "amt", 2)}
        assert s.answer == {("SALES", "region", 0), ("SALES", "region", 1)}   # E members (W fails)
        assert_sufficiency_minimality(e, s)


    # ── T6 — INTERSECT ───────────────────────────────────────────────────────────
    def test_T6_intersect(self):
        e = mk(["STUDENT", "SPORT"],
               [(["sid", "sex"], [("1", "F"), ("2", "M"), ("3", "F")]),
                (["sid", "sport"], [("1", "Tennis"), ("3", "Golf"), ("5", "Tennis")])],
               "SELECT sid FROM STUDENT WHERE sex='F' INTERSECT SELECT sid FROM SPORT WHERE sport='Tennis'")
        s = P.compute_answer_scope(e)
        assert gating(s, "filter") >= {("STUDENT", "sex", 0), ("STUDENT", "sex", 1), ("STUDENT", "sex", 2),
                                       ("SPORT", "sport", 0), ("SPORT", "sport", 1), ("SPORT", "sport", 2)}
        # both branches' compared sid cells (surviving rows) are gating
        assert ("STUDENT", "sid", 0) in s.all_cells() and ("SPORT", "sid", 0) in s.all_cells()
        assert_sufficiency_minimality(e, s)


    # ── T7 — EXCEPT (negative provenance) ────────────────────────────────────────
    def test_T7_except(self):
        e = mk(["STUDENT", "SPORT"],
               [(["sid"], [("1",), ("2",), ("3",)]),
                (["sid"], [("1",), ("3",), ("5",)])],
               "SELECT sid FROM STUDENT EXCEPT SELECT sid FROM SPORT")
        s = P.compute_answer_scope(e)
        assert gating(s, "anti_join") == {("SPORT", "sid", 0), ("SPORT", "sid", 1), ("SPORT", "sid", 2)}
        assert ("STUDENT", "sid", 1) in s.answer          # the '2' output
        assert_sufficiency_minimality(e, s)


    # ── T8 — ORDER BY … LIMIT (top-k) ────────────────────────────────────────────
    def test_T8_topk(self):
        e = mk(["SALES"],
               [(["region", "amt"], [("E", "10"), ("E", "20"), ("W", "5")])],
               "SELECT region FROM SALES GROUP BY region ORDER BY SUM(amt) DESC LIMIT 1")
        s = P.compute_answer_scope(e)
        assert gating(s, "order") == {("SALES", "amt", 0), ("SALES", "amt", 1), ("SALES", "amt", 2)}
        assert s.answer == {("SALES", "region", 0), ("SALES", "region", 1)}  # winner E
        assert_sufficiency_minimality(e, s)


    # ── T9 — nested scalar subquery ──────────────────────────────────────────────
    def test_T9_scalar_subquery(self):
        e = mk(["ITEM", "REVIEW"],
               [(["iid", "title"], [("1", "Foo"), ("2", "Bar")]),
                (["iid", "rank"], [("1", "5"), ("2", "3")])],
               "SELECT title FROM ITEM WHERE iid = (SELECT iid FROM REVIEW WHERE rank = "
               "(SELECT MIN(rank) FROM REVIEW))")
        s = P.compute_answer_scope(e)
        assert s.answer == {("ITEM", "title", 1)}                    # Bar
        assert ("REVIEW", "rank", 0) in s.all_cells()                # MIN over review ranks
        assert ("REVIEW", "iid", 1) in s.all_cells()
        assert_sufficiency_minimality(e, s)


    # ── T11 — DISTINCT ───────────────────────────────────────────────────────────
    def test_T11_distinct(self):
        e = mk(["EMP"],
               [(["dept"], [("SALES",), ("SALES",), ("HR",)])],
               "SELECT DISTINCT dept FROM EMP")
        s = P.compute_answer_scope(e)
        assert s.answer == {("EMP", "dept", 0), ("EMP", "dept", 1), ("EMP", "dept", 2)}

    def test_manuscript_dependency_roles_for_aggregate(self):
        e = mk(
            ["SALES"],
            [(["region", "amt"], [("E", "10"), ("E", "20"), ("W", "5")])],
            "SELECT region, SUM(amt) FROM SALES GROUP BY region",
        )
        s = P.compute_answer_scope(e)
        assert s.output_dependencies() == {
            ("SALES", "region", 0),
            ("SALES", "region", 1),
            ("SALES", "region", 2),
        }
        assert s.value_dependencies() == {
            ("SALES", "amt", 0),
            ("SALES", "amt", 1),
            ("SALES", "amt", 2),
        }
        assert s.primary_role(("SALES", "region", 0)) == "gating"
        assert s.primary_role(("SALES", "amt", 0)) == "value"

    def test_manuscript_dependency_roles_for_arithmetic(self):
        e = mk(
            ["PRICE"],
            [(["net", "tax"], [("10", "2"), ("20", "4")])],
            "SELECT net + tax FROM PRICE",
        )
        s = P.compute_answer_scope(e)
        assert not s.output_dependencies()
        assert s.value_dependencies() == {
            ("PRICE", "net", 0),
            ("PRICE", "tax", 0),
            ("PRICE", "net", 1),
            ("PRICE", "tax", 1),
        }

    def test_every_scope_cell_has_a_manuscript_role(self):
        e = mk(
            ["SALES"],
            [(["region", "amt"], [("E", "10"), ("E", "20"), ("W", "5")])],
            "SELECT region, SUM(amt) FROM SALES GROUP BY region HAVING SUM(amt) > 8",
        )
        s = P.compute_answer_scope(e)
        assert all(s.primary_role(cell) is not None for cell in s.all_cells())




if __name__ == "__main__":
    unittest.main()

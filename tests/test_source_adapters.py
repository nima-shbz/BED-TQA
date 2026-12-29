import sqlite3
from pathlib import Path

import pytest

from tqa_experiments.execution import execute_reference
from tqa_experiments.source_adapters import (
    SourceTooLargeError,
    referenced_tables,
    sqlite_entry,
    squall_column_labels,
    squall_completion_failures,
    squall_token_sql,
    wikisql_entry,
)


def test_wikisql_entry_executes_and_quotes_values():
    table = {
        "header": ["Country", "Score"],
        "types": ["text", "real"],
        "rows": [["Côte d'Ivoire", 7], ["Other", 2]],
    }
    example = {
        "table_id": "table-id",
        "question": "Which score?",
        "sql": {"sel": 1, "agg": 0, "conds": [[0, 0, "Côte d'Ivoire"]]},
    }
    entry = wikisql_entry(example, table, split="dev", index=3)
    assert entry["answer"] == [[7.0]]
    assert execute_reference(entry) == [[7.0]]


def test_sqlite_entry_selects_only_referenced_tables(tmp_path: Path):
    database = tmp_path / "sample.sqlite"
    connection = sqlite3.connect(database)
    connection.execute("CREATE TABLE used (id INTEGER, label TEXT)")
    connection.execute("CREATE TABLE unused (payload TEXT)")
    connection.execute("INSERT INTO used VALUES (1, 'ready')")
    connection.commit()
    connection.close()

    entry = sqlite_entry(
        identifier="example",
        question="What is the label?",
        sql="SELECT label FROM used WHERE id = 1",
        database=database,
        dataset="test",
    )
    assert entry["tables"]["table_names"] == ["used"]
    assert entry["answer"] == [["ready"]]


def test_sqlite_entry_applies_row_guard_before_materialization(tmp_path: Path):
    database = tmp_path / "large.sqlite"
    connection = sqlite3.connect(database)
    connection.execute("CREATE TABLE records (id INTEGER)")
    connection.executemany("INSERT INTO records VALUES (?)", [(1,), (2,), (3,)])
    connection.commit()
    connection.close()
    with pytest.raises(SourceTooLargeError, match="requires 3 rows"):
        sqlite_entry(
            identifier="guarded",
            question="Count",
            sql="SELECT count(*) FROM records",
            database=database,
            dataset="test",
            max_total_rows=2,
        )


def test_referenced_tables_resolves_sqlite_names_case_insensitively():
    assert referenced_tables("SELECT * FROM items AS i JOIN Labels l ON i.id=l.id", ["Items", "labels"]) == [
        "Items",
        "labels",
    ]


def test_squall_helpers_preserve_human_column_labels():
    example = {
        "sql": [
            ["Keyword", "select", []],
            ["Keyword", "present_ref", []],
            ["Keyword", "-", []],
            ["Column", "c1_year", []],
        ]
    }
    assert squall_token_sql(example) == "select 2014 - c1_year"
    labels = squall_column_labels(
        {
            "headers": ["id", "release date"],
            "contents": [
                [{"col": "id"}],
                [{"col": "c1"}, {"col": "c1_year"}],
            ],
        }
    )
    assert labels["w"]["c1"] == "release date"
    assert labels["w"]["c1_year"] == "release date year"


def test_squall_completion_failures_are_auditable(tmp_path: Path):
    ledger = tmp_path / "ledger.json"
    ledger.write_text(
        '{"dataset":"SQuALL","execution_failures":'
        '[{"id":"nt-bad","error":"syntax error"}],"sql_by_question_id":{}}'
    )
    assert squall_completion_failures(ledger) == {"nt-bad": "syntax error"}

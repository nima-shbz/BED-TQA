from tqa_experiments.allocation import AllocationCandidate, QuotaKey, ScopeStratum
from tqa_experiments.benchmark_materialization import materialize_and_validate
from tqa_experiments.cells import CellRef
from tqa_experiments.taxonomy import ErrorType


def test_materialization_requires_exact_oracle_and_answer_recovery() -> None:
    entry = {
        "id_": "e1",
        "Question": "What is the status?",
        "SQL": 'SELECT "status" FROM "T"',
        "table_names": ["T"],
        "foreign_keys": [],
        "primary_keys": [],
        "used_keys": [],
        "tables": {
            "table_names": ["T"],
            "tables": [{"table_columns": ["status"], "table_content": [["complete"]]}],
        },
    }
    candidate = AllocationCandidate(
        "missing-e1",
        "e1",
        (CellRef("T", "status", 0),),
        QuotaKey(
            "Example",
            "small",
            ScopeStratum.TARGET,
            ErrorType.MISSING_VALUE,
            "output",
        ),
    )
    outcome = materialize_and_validate(entry, [candidate], seed=1701, semantic_pairs={})
    assert len(outcome.changes) == 1
    assert outcome.dirty_entry != entry
    assert outcome.repaired_answer == [["complete"]]

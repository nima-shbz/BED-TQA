from __future__ import annotations

import copy
import unittest

from tqa_experiments.cells import CellRef, ChangeRecord
from tqa_experiments.execution import execute_reference, freeze_clean_answer
from tqa_experiments.oracle import (
    ArtifactValidationError,
    diff_cells,
    restore_cells,
    restore_ground_truth,
)
from tqa_experiments.taxonomy import (
    ALL_ERROR_TYPES,
    CONTEXT_SENSITIVE_TYPES,
    STRUCTURAL_TYPES,
    ErrorType,
)


def entry() -> dict:
    return {
        "id_": "toy",
        "Question": "What is the total completed amount in the United States?",
        "SQL": (
            "SELECT SUM(amount) FROM orders "
            "WHERE country = 'United States' AND status = 'completed'"
        ),
        "answer": [[300]],
        "tables": {
            "table_names": ["orders"],
            "tables": [
                {
                    "table_columns": ["country", "status", "amount", "note"],
                    "table_content": [
                        ["United States", "completed", 100, "ok"],
                        ["United States", "completed", 200, "ok"],
                        ["Canada", "completed", 400, "ok"],
                    ],
                }
            ],
        },
    }


class FoundationTests(unittest.TestCase):
    def test_taxonomy_matches_manuscript(self) -> None:
        self.assertEqual(len(ALL_ERROR_TYPES), 7)
        self.assertTrue(STRUCTURAL_TYPES.isdisjoint(CONTEXT_SENSITIVE_TYPES))
        self.assertEqual(STRUCTURAL_TYPES | CONTEXT_SENSITIVE_TYPES, set(ALL_ERROR_TYPES))
        with self.assertRaises(ValueError):
            ErrorType("partially_empty_attribute")

    def test_ground_truth_oracle_round_trip(self) -> None:
        clean = entry()
        corrupted = copy.deepcopy(clean)
        corrupted["tables"]["tables"][0]["table_content"][1][0] = "US"
        change = ChangeRecord(
            entry_id="toy",
            cell=CellRef("orders", "country", 1),
            error_type=ErrorType.ABBREVIATED_REPRESENTATION,
            clean_value="United States",
            corrupted_value="US",
            scope="answer_supporting",
            dependency_role="gating",
        )
        self.assertEqual(execute_reference(corrupted), [[100]])
        repaired, changed = restore_ground_truth(corrupted, clean, [change])
        self.assertEqual(changed, {change.cell})
        self.assertEqual(diff_cells(repaired, clean), {})
        self.assertEqual(execute_reference(repaired), [[300]])

    def test_false_positive_oracle_flag_cannot_damage_clean_cell(self) -> None:
        clean = entry()
        corrupted = copy.deepcopy(clean)
        repaired, changed = restore_cells(
            corrupted, clean, [CellRef("orders", "note", 0)]
        )
        self.assertEqual(changed, frozenset())
        self.assertEqual(diff_cells(repaired, clean), {})

    def test_duplicate_ground_truth_labels_are_rejected(self) -> None:
        clean = entry()
        corrupted = copy.deepcopy(clean)
        corrupted["tables"]["tables"][0]["table_content"][1][0] = "US"
        base = dict(
            entry_id="toy",
            cell=CellRef("orders", "country", 1),
            clean_value="United States",
            corrupted_value="US",
        )
        changes = [
            ChangeRecord(error_type=ErrorType.ABBREVIATED_REPRESENTATION, **base),
            ChangeRecord(error_type=ErrorType.TYPOGRAPHICAL_CORRUPTION, **base),
        ]
        with self.assertRaisesRegex(ArtifactValidationError, "multiple labels"):
            restore_ground_truth(corrupted, clean, changes)

    def test_clean_answer_is_frozen_from_reference_execution(self) -> None:
        clean = entry()
        clean["answer"] = [["historical source answer"]]
        frozen = freeze_clean_answer(clean)
        self.assertEqual(frozen["source_answer"], [["historical source answer"]])
        self.assertEqual(frozen["answer"], [[300]])

    def test_sqlite_right_compatibility_function(self) -> None:
        clean = entry()
        clean["SQL"] = "SELECT RIGHT(country, 6) FROM orders WHERE amount = 100"
        self.assertEqual(execute_reference(clean), [["States"]])

    def test_declared_text_affinity_is_preserved(self) -> None:
        clean = {
            "id_": "typed",
            "SQL": 'SELECT max("value") FROM "items"',
            "tables": {
                "table_names": ["items"],
                "tables": [
                    {
                        "table_columns": ["value"],
                        "table_content": [["9"], ["10"]],
                    }
                ],
            },
            "_column_affinities": {"items": {"value": "TEXT"}},
        }
        self.assertEqual(execute_reference(clean), [["9"]])

    def test_negative_row_column_level_records_are_forbidden(self) -> None:
        with self.assertRaisesRegex(ValueError, "concrete cells"):
            CellRef("orders", "amount", -1)


if __name__ == "__main__":
    unittest.main()

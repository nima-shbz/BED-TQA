import random
import unittest

from tqa_experiments.cells import CellRef
from tqa_experiments.corruptions import (
    CorruptionRejected,
    SemanticVariant,
    apply_cell_corruption,
    apply_misfielded_swap,
    format_equivalent,
    validate_semantic_variant,
)
from tqa_experiments.entries import cell_value
from tqa_experiments.oracle import restore_ground_truth
from tqa_experiments.taxonomy import ErrorType


def fixture_entry():
    return {
        "id_": "fixture-1",
        "question": "What amount was completed in the United States?",
        "SQL": "SELECT amount FROM EVENTS WHERE status='completed'",
        "tables": {
            "table_names": ["EVENTS"],
            "tables": [{
                "table_columns": ["status", "country", "event_date", "phone", "amount", "remark"],
                "table_content": [
                    ["completed", "United States", "2024-03-25", "415-555-1212", 200, "paid"],
                    ["pending", "Canada", "2024-04-01", "212-555-0100", 100, "open"],
                ],
            }],
        },
    }


class CorruptionOperatorTests(unittest.TestCase):
    def test_missing_value_is_reversible(self):
        entry = fixture_entry()
        cell = CellRef("EVENTS", "amount", 0)
        dirty, change = apply_cell_corruption(
            entry, cell, ErrorType.MISSING_VALUE, rng=random.Random(1)
        )
        self.assertNotEqual(cell_value(dirty, cell), 200)
        restored, restored_cells = restore_ground_truth(dirty, entry, [change])
        self.assertEqual(restored["tables"], entry["tables"])
        self.assertEqual(restored_cells, {cell})

    def test_existing_missing_value_is_rejected(self):
        entry = fixture_entry()
        entry["tables"]["tables"][0]["table_content"][0][4] = "N/A"
        with self.assertRaises(CorruptionRejected):
            apply_cell_corruption(
                entry,
                CellRef("EVENTS", "amount", 0),
                ErrorType.MISSING_VALUE,
                rng=random.Random(1),
            )

    def test_typographical_corruption_changes_one_string(self):
        entry = fixture_entry()
        cell = CellRef("EVENTS", "status", 0)
        dirty, change = apply_cell_corruption(
            entry, cell, ErrorType.TYPOGRAPHICAL_CORRUPTION, rng=random.Random(2)
        )
        self.assertNotEqual(cell_value(dirty, cell), "completed")
        self.assertEqual(change.error_type, ErrorType.TYPOGRAPHICAL_CORRUPTION)

    def test_typographical_transpose_of_identical_letters_falls_back_to_real_edit(self):
        entry = fixture_entry()
        entry["tables"]["tables"][0]["table_content"][0][0] = "AA"
        cell = CellRef("EVENTS", "status", 0)
        dirty, _change = apply_cell_corruption(
            entry, cell, ErrorType.TYPOGRAPHICAL_CORRUPTION, rng=random.Random(0)
        )
        self.assertNotEqual(cell_value(dirty, cell), "AA")

    def test_typographical_corruption_rejects_numeric_cell(self):
        with self.assertRaises(CorruptionRejected):
            apply_cell_corruption(
                fixture_entry(),
                CellRef("EVENTS", "amount", 0),
                ErrorType.TYPOGRAPHICAL_CORRUPTION,
                rng=random.Random(2),
            )

    def test_date_format_changes_but_preserves_date(self):
        entry = fixture_entry()
        cell = CellRef("EVENTS", "event_date", 0)
        dirty, change = apply_cell_corruption(
            entry, cell, ErrorType.FORMAT_SYNTAX_INCONSISTENCY, rng=random.Random(3)
        )
        self.assertNotEqual(cell_value(dirty, cell), "2024-03-25")
        self.assertEqual(change.clean_value, "2024-03-25")

    def test_ambiguous_date_rendering_falls_back_to_equivalent_format(self):
        entry = fixture_entry()
        cell = CellRef("EVENTS", "event_date", 0)
        entry["tables"]["tables"][0]["table_content"][0][2] = "1969-02-01"
        dirty, _change = apply_cell_corruption(
            entry,
            cell,
            ErrorType.FORMAT_SYNTAX_INCONSISTENCY,
            rng=random.Random(4),
        )
        self.assertTrue(format_equivalent("1969-02-01", cell_value(dirty, cell)))

    def test_phone_format_changes_but_preserves_digits(self):
        entry = fixture_entry()
        cell = CellRef("EVENTS", "phone", 0)
        dirty, _ = apply_cell_corruption(
            entry, cell, ErrorType.FORMAT_SYNTAX_INCONSISTENCY, rng=random.Random(4)
        )
        self.assertEqual(
            "".join(filter(str.isdigit, cell_value(dirty, cell))),
            "4155551212",
        )

    def test_numeric_format_changes_but_preserves_value(self):
        entry = fixture_entry()
        cell = CellRef("EVENTS", "amount", 0)
        dirty, _ = apply_cell_corruption(
            entry, cell, ErrorType.FORMAT_SYNTAX_INCONSISTENCY, rng=random.Random(8)
        )
        self.assertEqual(cell_value(dirty, cell), "200.00")
        self.assertTrue(format_equivalent(200, cell_value(dirty, cell)))

    def test_currency_and_percentage_equivalence(self):
        self.assertTrue(format_equivalent("$1,200.50", "USD 1200.50"))
        self.assertTrue(format_equivalent("25%", "0.25"))
        self.assertTrue(format_equivalent("200 kg", "200kg"))
        self.assertFalse(format_equivalent("$1,200.50", "EUR 1200.50"))

    def test_structured_code_format_preserves_identity(self):
        entry = fixture_entry()
        entry["tables"]["tables"][0]["table_columns"].append("account_code")
        entry["tables"]["tables"][0]["table_content"][0].append("ACCT211")
        entry["tables"]["tables"][0]["table_content"][1].append("BIO310")
        cell = CellRef("EVENTS", "account_code", 0)
        dirty, _ = apply_cell_corruption(
            entry, cell, ErrorType.FORMAT_SYNTAX_INCONSISTENCY, rng=random.Random(9)
        )
        self.assertTrue(format_equivalent("ACCT211", cell_value(dirty, cell)))

    def test_free_text_has_no_format_transformation(self):
        with self.assertRaises(CorruptionRejected):
            apply_cell_corruption(
                fixture_entry(),
                CellRef("EVENTS", "remark", 0),
                ErrorType.FORMAT_SYNTAX_INCONSISTENCY,
                rng=random.Random(10),
            )

    def test_misfielded_swap_is_two_cell_and_reversible(self):
        entry = fixture_entry()
        first = CellRef("EVENTS", "amount", 0)
        second = CellRef("EVENTS", "remark", 0)
        dirty, changes = apply_misfielded_swap(entry, first, second)
        self.assertEqual(cell_value(dirty, first), "paid")
        self.assertEqual(cell_value(dirty, second), 200)
        self.assertEqual(len(changes), 2)
        restored, restored_cells = restore_ground_truth(dirty, entry, changes)
        self.assertEqual(restored["tables"], entry["tables"])
        self.assertEqual(restored_cells, {first, second})

    def test_misfielded_cross_row_swap_is_rejected(self):
        with self.assertRaises(CorruptionRejected):
            apply_misfielded_swap(
                fixture_entry(),
                CellRef("EVENTS", "amount", 0),
                CellRef("EVENTS", "remark", 1),
            )

    def test_validated_synonym_is_accepted(self):
        entry = fixture_entry()
        cell = CellRef("EVENTS", "status", 0)
        variant = SemanticVariant(
            entry_id="fixture-1",
            cell=cell,
            error_type=ErrorType.SYNONYMOUS_REPRESENTATION,
            clean_value="completed",
            candidate_value="finalized",
            generator_id="ledger-test",
            semantic_validated=True,
            validation_evidence="fixture adjudication",
        )
        dirty, change = apply_cell_corruption(
            entry,
            cell,
            ErrorType.SYNONYMOUS_REPRESENTATION,
            rng=random.Random(5),
            variant=variant,
        )
        self.assertEqual(cell_value(dirty, cell), "finalized")
        self.assertEqual(change.generator_id, "ledger-test")

    def test_unvalidated_synonym_is_rejected(self):
        entry = fixture_entry()
        variant = SemanticVariant(
            entry_id="fixture-1",
            cell=CellRef("EVENTS", "status", 0),
            error_type=ErrorType.SYNONYMOUS_REPRESENTATION,
            clean_value="completed",
            candidate_value="finalized",
            generator_id="ledger-test",
            semantic_validated=False,
            validation_evidence="not adjudicated",
        )
        with self.assertRaises(CorruptionRejected):
            validate_semantic_variant(entry, variant)

    def test_validated_abbreviation_is_accepted(self):
        entry = fixture_entry()
        cell = CellRef("EVENTS", "country", 0)
        variant = SemanticVariant(
            entry_id="fixture-1",
            cell=cell,
            error_type=ErrorType.ABBREVIATED_REPRESENTATION,
            clean_value="United States",
            candidate_value="US",
            generator_id="ledger-test",
            semantic_validated=True,
            validation_evidence="fixture adjudication",
        )
        dirty, _ = apply_cell_corruption(
            entry,
            cell,
            ErrorType.ABBREVIATED_REPRESENTATION,
            rng=random.Random(6),
            variant=variant,
        )
        self.assertEqual(cell_value(dirty, cell), "US")

    def test_validated_prefix_shaped_abbreviation_is_accepted(self):
        entry = fixture_entry()
        variant = SemanticVariant(
            entry_id="fixture-1",
            cell=CellRef("EVENTS", "country", 0),
            error_type=ErrorType.ABBREVIATED_REPRESENTATION,
            clean_value="United States",
            candidate_value="United",
            generator_id="ledger-test",
            semantic_validated=True,
            validation_evidence="fixture adjudication",
        )
        validate_semantic_variant(entry, variant)

    def test_embedded_value_preserves_atomic_value(self):
        entry = fixture_entry()
        cell = CellRef("EVENTS", "amount", 0)
        variant = SemanticVariant(
            entry_id="fixture-1",
            cell=cell,
            error_type=ErrorType.EMBEDDED_VALUE,
            clean_value="200",
            candidate_value="total was $200",
            generator_id="ledger-test",
            semantic_validated=True,
            validation_evidence="literal containment",
        )
        dirty, _ = apply_cell_corruption(
            entry,
            cell,
            ErrorType.EMBEDDED_VALUE,
            rng=random.Random(7),
            variant=variant,
        )
        self.assertEqual(cell_value(dirty, cell), "total was $200")

    def test_semantic_variant_collision_is_rejected(self):
        entry = fixture_entry()
        cell = CellRef("EVENTS", "status", 0)
        variant = SemanticVariant(
            entry_id="fixture-1",
            cell=cell,
            error_type=ErrorType.SYNONYMOUS_REPRESENTATION,
            clean_value="completed",
            candidate_value="pending",
            generator_id="ledger-test",
            semantic_validated=True,
            validation_evidence="fixture adjudication",
        )
        with self.assertRaises(CorruptionRejected):
            validate_semantic_variant(entry, variant)

    def test_repeated_semantic_variant_checks_collision_against_clean_baseline(self):
        clean = fixture_entry()
        clean["tables"]["tables"][0]["table_content"].append(
            ["completed", "Mexico", "2024-05-01", "310-555-0100", 300, "paid"]
        )
        first_cell = CellRef("EVENTS", "status", 0)
        second_cell = CellRef("EVENTS", "status", 2)
        first_variant = SemanticVariant(
            entry_id="fixture-1",
            cell=first_cell,
            error_type=ErrorType.SYNONYMOUS_REPRESENTATION,
            clean_value="completed",
            candidate_value="finalized",
            generator_id="ledger-test",
            semantic_validated=True,
            validation_evidence="fixture adjudication",
        )
        second_variant = SemanticVariant(
            entry_id="fixture-1",
            cell=second_cell,
            error_type=ErrorType.SYNONYMOUS_REPRESENTATION,
            clean_value="completed",
            candidate_value="finalized",
            generator_id="ledger-test",
            semantic_validated=True,
            validation_evidence="fixture adjudication",
        )
        dirty, _ = apply_cell_corruption(
            clean,
            first_cell,
            ErrorType.SYNONYMOUS_REPRESENTATION,
            rng=random.Random(8),
            variant=first_variant,
        )
        with self.assertRaises(CorruptionRejected):
            apply_cell_corruption(
                dirty,
                second_cell,
                ErrorType.SYNONYMOUS_REPRESENTATION,
                rng=random.Random(9),
                variant=second_variant,
            )
        twice_dirty, _ = apply_cell_corruption(
            dirty,
            second_cell,
            ErrorType.SYNONYMOUS_REPRESENTATION,
            rng=random.Random(9),
            variant=second_variant,
            semantic_collision_reference_entry=clean,
        )
        self.assertEqual(cell_value(twice_dirty, first_cell), "finalized")
        self.assertEqual(cell_value(twice_dirty, second_cell), "finalized")


if __name__ == "__main__":
    unittest.main()

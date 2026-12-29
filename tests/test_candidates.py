import unittest

from tqa_experiments.candidates import candidate_inventory
from tqa_experiments.cells import CellRef
from tqa_experiments.feasibility import census_entries
from tqa_experiments.profiling import SemanticType, StructuralType, profile_entry
from tqa_experiments.screening import query_features, screen_entry
from tqa_experiments.semantic_eligibility import (
    attribute_eligibility,
    value_eligibility,
)
from tqa_experiments.taxonomy import ErrorType


def fixture_entry():
    return {
        "id_": "candidate-fixture",
        "question": "What amount was completed?",
        "SQL": "SELECT amount + tax FROM EVENTS WHERE status='completed'",
        "tables": {
            "table_names": ["EVENTS"],
            "tables": [{
                "table_columns": ["status", "event_date", "amount", "tax", "remark"],
                "table_content": [
                    ["completed", "2024-03-25", 200, 20, "paid"],
                    ["pending", "2024-04-01", 100, 10, "open"],
                ],
            }],
        },
    }


class CandidateTests(unittest.TestCase):
    def test_profiles_are_deterministic_and_typed(self):
        profiles = profile_entry(fixture_entry())
        self.assertEqual(
            profiles[("EVENTS", "status")].semantic_type,
            SemanticType.STATUS,
        )
        self.assertEqual(
            profiles[("EVENTS", "event_date")].structural_type,
            StructuralType.DATE,
        )
        self.assertEqual(
            profiles[("EVENTS", "amount")].structural_type,
            StructuralType.NUMERIC,
        )

    def test_tied_dominant_formats_use_a_stable_lexical_tiebreak(self):
        entry = {
            "id_": "format-tie-fixture",
            "question": "fixture",
            "SQL": "SELECT mixed FROM records",
            "tables": {
                "table_names": ["records"],
                "tables": [{
                    "table_columns": ["mixed"],
                    "table_content": [["2024-03-25"], ["10.5"]],
                }],
            },
        }
        profile = profile_entry(entry)[("records", "mixed")]
        self.assertEqual(profile.dominant_format, "date")

    def test_candidate_types_match_operator_preconditions(self):
        inventory = candidate_inventory(fixture_entry())
        date_cell = CellRef("EVENTS", "event_date", 0)
        status_cell = CellRef("EVENTS", "status", 0)
        amount_cell = CellRef("EVENTS", "amount", 0)
        self.assertIn(
            date_cell,
            inventory.cells_by_type[ErrorType.FORMAT_SYNTAX_INCONSISTENCY],
        )
        self.assertIn(
            status_cell,
            inventory.cells_by_type[ErrorType.SYNONYMOUS_REPRESENTATION],
        )
        self.assertNotIn(
            status_cell,
            inventory.cells_by_type[ErrorType.ABBREVIATED_REPRESENTATION],
        )
        self.assertIn(
            amount_cell,
            inventory.cells_by_type[ErrorType.EMBEDDED_VALUE],
        )
        self.assertNotIn(
            amount_cell,
            inventory.cells_by_type[ErrorType.TYPOGRAPHICAL_CORRUPTION],
        )

    def test_semantic_opportunities_are_explicitly_provisional(self):
        inventory = candidate_inventory(fixture_entry())
        self.assertEqual(
            inventory.provisional_types,
            {
                ErrorType.SYNONYMOUS_REPRESENTATION,
                ErrorType.ABBREVIATED_REPRESENTATION,
            },
        )

    def test_format_candidate_requires_a_non_identity_transformation(self):
        entry = {
            "id_": "fixed-precision-fixture",
            "question": "fixture",
            "SQL": "SELECT latitude FROM places",
            "tables": {
                "table_names": ["places"],
                "tables": [{
                    "table_columns": ["latitude"],
                    "table_content": [[33.7771], [10.25]],
                }],
            },
        }
        candidates = candidate_inventory(entry).cells_by_type[
            ErrorType.FORMAT_SYNTAX_INCONSISTENCY
        ]
        self.assertNotIn(CellRef("places", "latitude", 0), candidates)
        self.assertIn(CellRef("places", "latitude", 1), candidates)

    def test_name_title_model_and_free_text_columns_are_not_semantic_opportunities(self):
        entry = {
            "id_": "semantic-negative-fixture",
            "question": "fixture",
            "SQL": "SELECT status FROM records",
            "tables": {
                "table_names": ["records"],
                "tables": [{
                    "table_columns": [
                        "full_name", "Document_Name", "race_name", "Model",
                        "description", "status",
                    ],
                    "table_content": [
                        [
                            "Jason Wynn", "Annual Report", "Bahrain Grand Prix",
                            "Toyota Corolla", "A long explanatory paragraph that is not a label.",
                            "In Progress",
                        ],
                        [
                            "Sarah Jones", "Budget Memo", "Monaco Grand Prix",
                            "Honda Accord", "Another explanatory paragraph that is not a label.",
                            "Awaiting Review",
                        ],
                    ],
                }],
            },
        }
        inventory = candidate_inventory(entry)
        for column in ("full_name", "Document_Name", "race_name", "Model", "description"):
            cell = CellRef("records", column, 0)
            self.assertNotIn(
                cell,
                inventory.cells_by_type[ErrorType.SYNONYMOUS_REPRESENTATION],
            )
            self.assertNotIn(
                cell,
                inventory.cells_by_type[ErrorType.ABBREVIATED_REPRESENTATION],
            )

    def test_synonym_and_abbreviation_use_distinct_attribute_rules(self):
        entry = {
            "id_": "semantic-positive-fixture",
            "question": "fixture",
            "SQL": "SELECT status FROM records",
            "tables": {
                "table_names": ["records"],
                "tables": [{
                    "table_columns": ["status", "country", "dept_name"],
                    "table_content": [
                        ["In Progress", "United States", "Computer Science Department"],
                        ["Awaiting Review", "United Kingdom", "Electrical Engineering Department"],
                    ],
                }],
            },
        }
        profiles = profile_entry(entry)
        inventory = candidate_inventory(entry, profiles)
        status = CellRef("records", "status", 0)
        country = CellRef("records", "country", 0)
        department = CellRef("records", "dept_name", 0)
        self.assertIn(
            status,
            inventory.cells_by_type[ErrorType.SYNONYMOUS_REPRESENTATION],
        )
        self.assertNotIn(
            country,
            inventory.cells_by_type[ErrorType.SYNONYMOUS_REPRESENTATION],
        )
        self.assertNotIn(
            department,
            inventory.cells_by_type[ErrorType.SYNONYMOUS_REPRESENTATION],
        )
        self.assertNotIn(
            status,
            inventory.cells_by_type[ErrorType.ABBREVIATED_REPRESENTATION],
        )
        self.assertIn(
            country,
            inventory.cells_by_type[ErrorType.ABBREVIATED_REPRESENTATION],
        )
        self.assertIn(
            department,
            inventory.cells_by_type[ErrorType.ABBREVIATED_REPRESENTATION],
        )
        self.assertEqual(
            profiles[("records", "dept_name")].semantic_type,
            SemanticType.ORGANIZATION,
        )

    def test_already_abbreviated_clean_value_is_rejected(self):
        entry = {
            "id_": "already-abbreviated-fixture",
            "question": "fixture",
            "SQL": "SELECT dept_name FROM records",
            "tables": {
                "table_names": ["records"],
                "tables": [{
                    "table_columns": ["dept_name"],
                    "table_content": [["Pol. Sci."], ["Comp. Sci."]],
                }],
            },
        }
        profile = profile_entry(entry)[("records", "dept_name")]
        self.assertTrue(
            attribute_eligibility(
                profile, ErrorType.ABBREVIATED_REPRESENTATION
            ).eligible
        )
        decision = value_eligibility(
            "Pol. Sci.", profile, ErrorType.ABBREVIATED_REPRESENTATION
        )
        self.assertFalse(decision.eligible)
        self.assertEqual(
            decision.reasons, ("clean_value_already_abbreviated_or_code",)
        )

    def test_short_codes_are_not_synonym_opportunities(self):
        entry = {
            "id_": "short-code-fixture",
            "question": "fixture",
            "SQL": "SELECT result FROM records",
            "tables": {
                "table_names": ["records"],
                "tables": [{
                    "table_columns": ["result"],
                    "table_content": [["mf"], ["fw"], ["Nom"], ["Won"]],
                }],
            },
        }
        inventory = candidate_inventory(entry)
        synonyms = inventory.cells_by_type[ErrorType.SYNONYMOUS_REPRESENTATION]
        for row in (0, 1, 2):
            self.assertNotIn(CellRef("records", "result", row), synonyms)
        self.assertIn(CellRef("records", "result", 3), synonyms)

    def test_compound_machine_columns_do_not_inherit_domain_tokens(self):
        entry = {
            "id_": "compound-column-fixture",
            "question": "fixture",
            "SQL": "SELECT CLASS_ROOM FROM records",
            "tables": {
                "table_names": ["records"],
                "tables": [{
                    "table_columns": ["CLASS_ROOM", "School_Colors", "match_result"],
                    "table_content": [
                        ["BUS311", "Royal Blue and Gold", "2-0"],
                        ["KLR209", "Red and White", "5-1"],
                    ],
                }],
            },
        }
        inventory = candidate_inventory(entry)
        for column in ("CLASS_ROOM", "School_Colors", "match_result"):
            cell = CellRef("records", column, 0)
            self.assertNotIn(
                cell,
                inventory.cells_by_type[ErrorType.SYNONYMOUS_REPRESENTATION],
            )
            self.assertNotIn(
                cell,
                inventory.cells_by_type[ErrorType.ABBREVIATED_REPRESENTATION],
            )

    def test_misfielded_opportunities_are_two_cell_same_row_pairs(self):
        inventory = candidate_inventory(fixture_entry())
        self.assertTrue(inventory.misfield_pairs)
        for first, second in inventory.misfield_pairs:
            self.assertEqual(first.table, second.table)
            self.assertEqual(first.row, second.row)
            self.assertNotEqual(first.column, second.column)

    def test_query_features_cover_retention_bias_fields(self):
        features = query_features(
            "SELECT SUM(x) FROM A JOIN B ON A.id=B.id "
            "WHERE A.id NOT IN (SELECT id FROM C)"
        )
        self.assertEqual(features.join_count, 1)
        self.assertTrue(features.has_aggregation)
        self.assertEqual(features.nested_query_count, 1)
        self.assertTrue(features.has_anti_join)
        self.assertGreater(features.operator_count, 5)

    def test_source_screen_accepts_supported_entry(self):
        result = screen_entry(fixture_entry())
        self.assertTrue(result.format_valid)
        self.assertTrue(result.clean_query_executable)
        self.assertTrue(result.provenance_validated)
        self.assertEqual(result.preexisting_representation_scan, "pending")

    def test_candidate_census_uses_only_manuscript_roles(self):
        report = census_entries([fixture_entry()], source_name="fixture")
        self.assertEqual(report["provenance_retained"], 1)
        for row in report["types"].values():
            self.assertFalse(set(row["target_primary_roles"]) - {"output", "value", "gating"})


if __name__ == "__main__":
    unittest.main()

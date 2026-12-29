import unittest

from tqa_experiments.semantic_processing import mechanical_rejections, normalize


class SemanticProcessingTests(unittest.TestCase):
    def test_normalize_collapses_case_and_whitespace(self):
        self.assertEqual(normalize("  United   States "), "united states")

    def test_collision_and_type_mismatch_are_rejected(self):
        reasons = mechanical_rejections(
            clean_value="completed",
            candidate_value="finished",
            requested_type="synonymous_representation",
            proposed_type="abbreviated_representation",
            existing_values={"finished"},
        )
        self.assertIn("collision_with_clean_column", reasons)
        self.assertIn("proposed_type_mismatch", reasons)

    def test_prefix_shape_is_deferred_to_semantic_validation(self):
        reasons = mechanical_rejections(
            clean_value="California",
            candidate_value="Cal",
            requested_type="abbreviated_representation",
            proposed_type="abbreviated_representation",
            existing_values=set(),
        )
        self.assertFalse(reasons)

    def test_valid_synonym_passes_mechanical_gate(self):
        reasons = mechanical_rejections(
            clean_value="completed",
            candidate_value="finalized",
            requested_type="synonymous_representation",
            proposed_type="synonymous_representation",
            existing_values=set(),
        )
        self.assertFalse(reasons)


if __name__ == "__main__":
    unittest.main()

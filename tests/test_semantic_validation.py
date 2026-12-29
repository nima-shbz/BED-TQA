import unittest

from tqa_experiments.semantic_validation import ALLOWED_VALIDATOR_KEYS, VALIDATION_SCHEMA


class SemanticValidationTests(unittest.TestCase):
    def test_validator_boundary_excludes_generator_judgments(self):
        self.assertNotIn("generator_confidence", ALLOWED_VALIDATOR_KEYS)
        self.assertNotIn("generator_relation_explanation", ALLOWED_VALIDATOR_KEYS)
        self.assertNotIn("question", ALLOWED_VALIDATOR_KEYS)

    def test_validation_schema_requires_independent_decisions(self):
        required = set(VALIDATION_SCHEMA["required"])
        self.assertIn("relation_valid", required)
        self.assertIn("direction_valid", required)
        self.assertIn("predicted_type", required)


if __name__ == "__main__":
    unittest.main()

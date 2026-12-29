import tempfile
import unittest
from pathlib import Path

from tqa_experiments.semantic_eligibility_report import (
    build_eligibility_manifest,
    write_human_summary,
)


def fixture_entry():
    return {
        "id_": "eligibility-report-fixture",
        "question": "Which country has an in progress record?",
        "SQL": "SELECT country FROM records WHERE status='In Progress'",
        "tables": {
            "table_names": ["records"],
            "tables": [{
                "table_columns": ["status", "country", "full_name"],
                "table_content": [
                    ["In Progress", "United States", "Jason Wynn"],
                    ["Awaiting Review", "United Kingdom", "Sarah Jones"],
                ],
            }],
        },
    }


class SemanticEligibilityReportTests(unittest.TestCase):
    def test_manifest_exposes_attribute_decisions_and_rate_feasibility(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / "source.json"
            source.write_text(__import__("json").dumps([fixture_entry()]))
            config = {
                "sampling": {
                    "seed": 1,
                    "scope_timeout_seconds": 2.0,
                    "source_partitions": [{
                        "dataset": "fixture",
                        "partition": "fixture",
                        "path": "source.json",
                    }],
                    "per_partition_per_type": {
                        "answer_supporting": 1,
                        "distractor": 1,
                    },
                }
            }
            manifest = build_eligibility_manifest(config, root)
            self.assertEqual(manifest["live_api_calls"], 0)
            names = {group["column"]: group for group in manifest["attribute_groups"]}
            self.assertGreater(
                names["status"]["types"]["synonymous_representation"][
                    "attribute_eligible_occurrences"
                ],
                0,
            )
            self.assertEqual(
                names["full_name"]["types"]["synonymous_representation"][
                    "attribute_eligible_occurrences"
                ],
                0,
            )
            summary = root / "summary.md"
            write_human_summary(manifest, summary)
            self.assertIn("Provisionally eligible", summary.read_text())


if __name__ == "__main__":
    unittest.main()

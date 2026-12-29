import unittest

from tqa_experiments.allocation import (
    AllocationCandidate,
    GlobalQuotaKey,
    QuotaKey,
    ScopeStratum,
    allocate_disjoint,
    allocate_globally_balanced,
    allocate_globally_balanced_with_restarts,
    equal_target_quotas,
)
from tqa_experiments.cells import CellRef
from tqa_experiments.taxonomy import ErrorType


def key(error_type, role="gating", scope=ScopeStratum.TARGET):
    return QuotaKey("MMQA", "small", scope, error_type, role)


class AllocationTests(unittest.TestCase):
    def test_equal_target_quotas_cover_all_seven_types(self):
        quotas = equal_target_quotas(
            datasets=["MMQA"],
            scales=["small"],
            roles=["output", "value", "gating"],
            cells_per_stratum=3,
        )
        self.assertEqual(len(quotas), 21)
        self.assertEqual({item.error_type for item in quotas}, set(ErrorType))
        self.assertTrue(all(value == 3 for value in quotas.values()))

    def test_seeded_allocation_is_reproducible_and_disjoint(self):
        missing_key = key(ErrorType.MISSING_VALUE)
        typo_key = key(ErrorType.TYPOGRAPHICAL_CORRUPTION)
        shared = CellRef("T", "c", 0)
        candidates = [
            AllocationCandidate("m", "e", (shared,), missing_key),
            AllocationCandidate("t", "e", (shared,), typo_key),
            AllocationCandidate("m2", "e", (CellRef("T", "c", 1),), missing_key),
            AllocationCandidate("t2", "e", (CellRef("T", "c", 2),), typo_key),
        ]
        quotas = {missing_key: 2, typo_key: 2}
        first = allocate_disjoint(candidates, quotas, seed=42)
        second = allocate_disjoint(candidates, quotas, seed=42)
        self.assertEqual(first.accepted, second.accepted)
        self.assertEqual(
            len(first.occupied_cells),
            sum(candidate.affected_cells for candidate in first.accepted),
        )
        self.assertEqual(first.rejected_conflicts, 1)

    def test_randomized_order_does_not_encode_fixed_type_priority(self):
        shared = CellRef("T", "c", 0)
        missing = AllocationCandidate(
            "missing", "e", (shared,), key(ErrorType.MISSING_VALUE)
        )
        typo = AllocationCandidate(
            "typo", "e", (shared,), key(ErrorType.TYPOGRAPHICAL_CORRUPTION)
        )
        quotas = {missing.key: 1, typo.key: 1}
        winners = {
            allocate_disjoint([missing, typo], quotas, seed=seed).accepted[0].key.error_type
            for seed in range(20)
        }
        self.assertEqual(
            winners,
            {ErrorType.MISSING_VALUE, ErrorType.TYPOGRAPHICAL_CORRUPTION},
        )

    def test_misfielded_swap_consumes_two_affected_cells_atomically(self):
        misfield_key = key(ErrorType.MISFIELDED_VALUE)
        candidate = AllocationCandidate(
            "swap",
            "e",
            (CellRef("T", "amount", 0), CellRef("T", "remark", 0)),
            misfield_key,
        )
        rejected = allocate_disjoint([candidate], {misfield_key: 1}, seed=1)
        accepted = allocate_disjoint([candidate], {misfield_key: 2}, seed=1)
        self.assertFalse(rejected.accepted)
        self.assertEqual(rejected.underfill_cells[misfield_key], 1)
        self.assertEqual(accepted.realized_cells[misfield_key], 2)

    def test_target_and_distractor_quotas_are_independent(self):
        target_key = key(ErrorType.MISSING_VALUE)
        distractor_key = key(
            ErrorType.MISSING_VALUE,
            role="out_of_scope",
            scope=ScopeStratum.DISTRACTOR,
        )
        candidates = [
            AllocationCandidate("target", "e", (CellRef("T", "c", 0),), target_key),
            AllocationCandidate("distractor", "e", (CellRef("T", "c", 1),), distractor_key),
        ]
        result = allocate_disjoint(
            candidates,
            {target_key: 1, distractor_key: 0},
            seed=1,
        )
        self.assertEqual([item.candidate_id for item in result.accepted], ["target"])
        self.assertEqual(result.realized_cells[distractor_key], 0)

    def test_underfill_is_reported_not_filled_from_another_stratum(self):
        missing_key = key(ErrorType.MISSING_VALUE)
        result = allocate_disjoint([], {missing_key: 4}, seed=1)
        self.assertEqual(result.underfill_cells[missing_key], 4)

    def test_global_balance_does_not_require_every_dataset_role_cross_product(self):
        global_key = GlobalQuotaKey(
            ScopeStratum.TARGET, ErrorType.SYNONYMOUS_REPRESENTATION
        )
        candidates = [
            AllocationCandidate(
                f"wiki-{row}",
                f"wiki-entry-{row}",
                (CellRef("T", "status", row),),
                QuotaKey(
                    "WikiSQL",
                    "small",
                    ScopeStratum.TARGET,
                    ErrorType.SYNONYMOUS_REPRESENTATION,
                    "gating",
                ),
            )
            for row in range(4)
        ] + [
            AllocationCandidate(
                f"bird-{row}",
                f"bird-entry-{row}",
                (CellRef("T", "status", row),),
                QuotaKey(
                    "BIRD",
                    "medium",
                    ScopeStratum.TARGET,
                    ErrorType.SYNONYMOUS_REPRESENTATION,
                    "output",
                ),
            )
            for row in range(4)
        ]
        result = allocate_globally_balanced(
            candidates,
            {global_key: 4},
            seed=1701,
            max_cells_per_dataset={global_key: 2},
        )
        self.assertEqual(result.realized_cells[global_key], 4)
        self.assertEqual(
            result.realized_by_dataset[(global_key, "WikiSQL")], 2
        )
        self.assertEqual(result.realized_by_dataset[(global_key, "BIRD")], 2)

    def test_global_balance_uses_affected_cells_and_builds_disjoint_reserves(self):
        global_key = GlobalQuotaKey(
            ScopeStratum.TARGET, ErrorType.MISFIELDED_VALUE
        )
        candidates = [
            AllocationCandidate(
                f"swap-{row}",
                f"entry-{row}",
                (CellRef("T", "a", row), CellRef("T", "b", row)),
                QuotaKey(
                    "MMQA",
                    "small",
                    ScopeStratum.TARGET,
                    ErrorType.MISFIELDED_VALUE,
                    "gating",
                ),
            )
            for row in range(5)
        ]
        result = allocate_globally_balanced(
            candidates,
            {global_key: 4},
            seed=1701,
            reserve_multiplier=1,
        )
        self.assertEqual(len(result.accepted), 2)
        self.assertEqual(result.realized_cells[global_key], 4)
        self.assertEqual(len(result.reserves), 2)
        self.assertFalse(
            result.occupied_cells
            & {
                (candidate.entry_id, cell)
                for candidate in result.reserves
                for cell in candidate.cells
            }
        )

    def test_global_balance_entry_type_cap_prevents_duplicate_type_per_entry(self):
        global_key = GlobalQuotaKey(
            ScopeStratum.TARGET, ErrorType.MISSING_VALUE
        )
        candidates = [
            AllocationCandidate(
                f"same-{row}",
                "same-entry",
                (CellRef("T", "a", row),),
                key(ErrorType.MISSING_VALUE),
            )
            for row in range(3)
        ]
        result = allocate_globally_balanced(
            candidates,
            {global_key: 3},
            seed=1701,
        )
        self.assertEqual(result.realized_cells[global_key], 1)
        self.assertEqual(result.underfill_cells[global_key], 2)

    def test_global_balance_caps_distinct_entries_per_dataset(self):
        global_key = GlobalQuotaKey(
            ScopeStratum.TARGET, ErrorType.MISSING_VALUE
        )
        candidates = [
            AllocationCandidate(
                f"candidate-{row}",
                f"entry-{row}",
                (CellRef("T", "a", row),),
                key(ErrorType.MISSING_VALUE),
            )
            for row in range(5)
        ]
        result = allocate_globally_balanced(
            candidates,
            {global_key: 5},
            seed=1701,
            max_distinct_entries_per_dataset=2,
        )
        self.assertEqual(result.realized_cells[global_key], 2)
        self.assertEqual(len({item.entry_id for item in result.accepted}), 2)

    def test_coverage_mode_prefers_new_entries_without_changing_default(self):
        missing_key = GlobalQuotaKey(
            ScopeStratum.TARGET, ErrorType.MISSING_VALUE
        )
        typo_key = GlobalQuotaKey(
            ScopeStratum.TARGET, ErrorType.TYPOGRAPHICAL_CORRUPTION
        )
        candidates = [
            AllocationCandidate(
                "missing-e1", "e1", (CellRef("T", "a", 0),),
                key(ErrorType.MISSING_VALUE),
            ),
            AllocationCandidate(
                "typo-e1", "e1", (CellRef("T", "b", 0),),
                key(ErrorType.TYPOGRAPHICAL_CORRUPTION),
            ),
            AllocationCandidate(
                "typo-e2", "e2", (CellRef("T", "b", 1),),
                key(ErrorType.TYPOGRAPHICAL_CORRUPTION),
            ),
        ]
        quotas = {missing_key: 1, typo_key: 1}
        concentrated = allocate_globally_balanced(candidates, quotas, seed=1701)
        spread = allocate_globally_balanced(
            candidates, quotas, seed=1701, prefer_new_entries=True
        )
        self.assertEqual(
            {item.entry_id for item in concentrated.accepted}, {"e1"}
        )
        self.assertEqual(
            {item.entry_id for item in spread.accepted}, {"e1", "e2"}
        )

    def test_coverage_mode_takes_precedence_over_scale_balancing(self):
        missing_key = GlobalQuotaKey(
            ScopeStratum.TARGET, ErrorType.MISSING_VALUE
        )
        typo_key = GlobalQuotaKey(
            ScopeStratum.TARGET, ErrorType.TYPOGRAPHICAL_CORRUPTION
        )
        candidates = [
            AllocationCandidate(
                "missing-small", "small-entry", (CellRef("T", "a", 0),),
                key(ErrorType.MISSING_VALUE),
            ),
            AllocationCandidate(
                "typo-small", "small-entry", (CellRef("T", "b", 0),),
                key(ErrorType.TYPOGRAPHICAL_CORRUPTION),
            ),
            AllocationCandidate(
                "typo-medium", "medium-entry", (CellRef("T", "b", 1),),
                QuotaKey(
                    "MMQA", "medium", ScopeStratum.TARGET,
                    ErrorType.TYPOGRAPHICAL_CORRUPTION, "gating",
                ),
            ),
        ]
        result = allocate_globally_balanced(
            candidates,
            {missing_key: 1, typo_key: 1},
            seed=1701,
            prefer_new_entries=True,
        )
        self.assertEqual(
            {item.entry_id for item in result.accepted},
            {"small-entry", "medium-entry"},
        )

    def test_deterministic_restarts_repair_greedy_tie_order_without_relaxation(self):
        missing_key = GlobalQuotaKey(
            ScopeStratum.TARGET, ErrorType.MISSING_VALUE
        )
        typo_key = GlobalQuotaKey(
            ScopeStratum.TARGET, ErrorType.TYPOGRAPHICAL_CORRUPTION
        )
        candidates = [
            AllocationCandidate(
                "m-e1", "e1", (CellRef("T", "missing", 0),),
                key(ErrorType.MISSING_VALUE),
            ),
            AllocationCandidate(
                "m-e3", "e3", (CellRef("T", "missing", 1),),
                key(ErrorType.MISSING_VALUE),
            ),
            AllocationCandidate(
                "t-e1", "e1", (CellRef("T", "typo", 2),),
                key(ErrorType.TYPOGRAPHICAL_CORRUPTION),
            ),
            AllocationCandidate(
                "t-e2", "e2", (CellRef("T", "typo", 3),),
                key(ErrorType.TYPOGRAPHICAL_CORRUPTION),
            ),
        ]
        search = allocate_globally_balanced_with_restarts(
            candidates,
            {missing_key: 1, typo_key: 1},
            seed=4,
            maximum_attempts=10,
            max_distinct_entries_per_dataset=1,
        )
        repeated = allocate_globally_balanced_with_restarts(
            candidates,
            {missing_key: 1, typo_key: 1},
            seed=4,
            maximum_attempts=10,
            max_distinct_entries_per_dataset=1,
        )
        self.assertTrue(search.complete)
        self.assertEqual(search.attempt, 2)
        self.assertEqual(search, repeated)
        self.assertEqual(
            {item.entry_id for item in search.result.accepted}, {"e1"}
        )

    def test_preselected_allocation_builds_a_nested_higher_quota_level(self):
        global_key = GlobalQuotaKey(
            ScopeStratum.TARGET, ErrorType.MISSING_VALUE
        )
        candidates = [
            AllocationCandidate(
                f"candidate-{row}",
                f"entry-{row}",
                (CellRef("T", "value", row),),
                key(ErrorType.MISSING_VALUE),
            )
            for row in range(6)
        ]
        low = allocate_globally_balanced(
            candidates,
            {global_key: 2},
            seed=1701,
            reserve_multiplier=0,
        )
        high = allocate_globally_balanced(
            candidates,
            {global_key: 4},
            seed=1701,
            reserve_multiplier=0,
            preselected=low.accepted,
        )
        self.assertEqual(high.realized_cells[global_key], 4)
        self.assertTrue(
            {item.candidate_id for item in low.accepted}
            <= {item.candidate_id for item in high.accepted}
        )


if __name__ == "__main__":
    unittest.main()

from __future__ import annotations

import pytest

from tqa_experiments.cells import CellRef
from tqa_experiments.rate_driven import (
    aggregate_proportional_target,
    cells_in_scope,
    equal_affected_cell_quota,
    proportional_type_target,
    semantic_answer_scope_target,
    strict_balanced_cells,
    total_cell_density,
)


def test_historical_proportional_target_formula() -> None:
    assert proportional_type_target(700, 0.10, 7) == 10
    assert proportional_type_target(70, 0.10, 7) == 1
    assert proportional_type_target(1, 0.10, 7) == 1
    assert aggregate_proportional_target([700, 70, 1], 0.10, 7) == 12


@pytest.mark.parametrize(
    ("total_cells", "type_counts", "expected_affected", "expected_density"),
    [
        (
            22_421,
            [506, 327, 378, 99, 148, 281, 287, 88],
            2_114,
            0.09428660630658758,
        ),
        (
            140_296,
            [3_766, 1_965, 1_474, 814, 227, 1_983, 709, 327],
            11_265,
            0.08029451944460284,
        ),
    ],
)
def test_historical_total_cell_accounting(
    total_cells: int,
    type_counts: list[int],
    expected_affected: int,
    expected_density: float,
) -> None:
    affected = sum(type_counts)
    assert affected == expected_affected
    assert total_cell_density(affected, total_cells) == pytest.approx(expected_density)


def test_strict_balanced_upper_bound() -> None:
    capacities = {"missing": 100, "typo": 80, "synonym": 12}
    assert strict_balanced_cells(20, capacities) == 36


def test_cells_in_scope_matches_tuple_coordinates() -> None:
    cells = {
        CellRef("orders", "status", 3),
        CellRef("orders", "status", 4),
    }
    scope = {("orders", "status", 4)}

    assert cells_in_scope(cells, scope) == {CellRef("orders", "status", 4)}


def test_semantic_answer_scope_target_uses_conditional_rate_and_type_cap() -> None:
    assert semantic_answer_scope_target(100, 221, 0.20) == 45
    assert semantic_answer_scope_target(20, 221, 0.20) == 20
    assert semantic_answer_scope_target(100, 0, 0.20) == 0


@pytest.mark.parametrize("fraction", [-0.01, 1.01])
def test_semantic_answer_scope_target_rejects_invalid_fraction(fraction: float) -> None:
    with pytest.raises(ValueError):
        semantic_answer_scope_target(100, 20, fraction)


def test_equal_affected_cell_quota_supports_misfield_even_mass() -> None:
    assert equal_affected_cell_quota(18_827, 0.10, 7) == 269
    assert equal_affected_cell_quota(18_827, 0.10, 7, require_even=True) == 268

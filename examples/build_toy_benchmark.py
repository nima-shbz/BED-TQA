#!/usr/bin/env python3
"""Build and validate a small benchmark containing all seven error types."""

from __future__ import annotations

import random
from collections import Counter

from tqa_experiments.cells import CellRef, ChangeRecord
from tqa_experiments.corruptions import (
    SemanticVariant,
    apply_cell_corruption,
    apply_misfielded_swap,
)
from tqa_experiments.oracle import restore_ground_truth, validate_change_records
from tqa_experiments.taxonomy import ErrorType


def make_clean_entry() -> dict:
    """Return a synthetic normalized TQA instance with no external dependencies."""

    return {
        "id_": "synthetic-benchmark-example",
        "Question": "Which city is International Business Machines located in?",
        "SQL": (
            "SELECT city FROM customers "
            "WHERE organization = 'International Business Machines'"
        ),
        "tables": {
            "table_names": ["customers"],
            "tables": [
                {
                    "table_columns": [
                        "customer_id",
                        "name",
                        "organization",
                        "city",
                        "joined",
                    ],
                    "table_content": [
                        [1, "Amina", "Open Research Lab", "San Francisco", "2023-01-15"],
                        [2, "Leo", "World Health Organization", "Geneva", "2021-11-02"],
                        [3, "Mei", "International Business Machines", "Armonk", "2022-05-03"],
                        [4, "Ravi", "Metropolitan Museum of Art", "New York City", "2020-08-19"],
                        [5, "Sara", "Massachusetts General Hospital", "Boston", "2019-03-27"],
                        [6, "Noah", "University of Washington", "Seattle", "2024-02-06"],
                    ],
                }
            ],
        },
        "primary_keys": [["customers", "customer_id"]],
        "foreign_keys": [],
    }


def _variant(
    entry: dict,
    cell: CellRef,
    error_type: ErrorType,
    candidate: str,
    *,
    validated: bool = True,
) -> SemanticVariant:
    table = entry["tables"]["tables"][0]
    column_index = table["table_columns"].index(cell.column)
    clean_value = str(table["table_content"][cell.row][column_index])
    return SemanticVariant(
        entry_id=entry["id_"],
        cell=cell,
        error_type=error_type,
        clean_value=clean_value,
        candidate_value=candidate,
        generator_id="documented_synthetic_example_v1",
        semantic_validated=validated,
        validation_evidence="Synthetic example reviewed for relation and direction.",
    )


def build_demo_benchmark(seed: int = 1701) -> tuple[dict, dict, tuple[ChangeRecord, ...]]:
    """Inject one operation per error type and return clean, dirty, and labels."""

    clean = make_clean_entry()
    dirty = clean
    changes: list[ChangeRecord] = []
    rng = random.Random(seed)

    def inject(cell: CellRef, error_type: ErrorType, **kwargs: object) -> None:
        nonlocal dirty
        dirty, change = apply_cell_corruption(
            dirty,
            cell,
            error_type,
            rng=rng,
            scope="answer_supporting" if cell.row == 2 else "outside_answer_scope",
            **kwargs,
        )
        changes.append(change)

    inject(CellRef("customers", "name", 0), ErrorType.TYPOGRAPHICAL_CORRUPTION)
    inject(CellRef("customers", "city", 1), ErrorType.MISSING_VALUE)
    inject(CellRef("customers", "joined", 2), ErrorType.FORMAT_SYNTAX_INCONSISTENCY)

    abbreviation_cell = CellRef("customers", "organization", 2)
    inject(
        abbreviation_cell,
        ErrorType.ABBREVIATED_REPRESENTATION,
        variant=_variant(
            dirty,
            abbreviation_cell,
            ErrorType.ABBREVIATED_REPRESENTATION,
            "IBM",
        ),
    )

    synonym_cell = CellRef("customers", "city", 3)
    inject(
        synonym_cell,
        ErrorType.SYNONYMOUS_REPRESENTATION,
        variant=_variant(
            dirty,
            synonym_cell,
            ErrorType.SYNONYMOUS_REPRESENTATION,
            "City of New York",
        ),
    )

    embedded_cell = CellRef("customers", "city", 4)
    inject(
        embedded_cell,
        ErrorType.EMBEDDED_VALUE,
        variant=_variant(
            dirty,
            embedded_cell,
            ErrorType.EMBEDDED_VALUE,
            "Boston, Massachusetts",
            validated=False,
        ),
    )

    dirty, swap_changes = apply_misfielded_swap(
        dirty,
        CellRef("customers", "organization", 5),
        CellRef("customers", "city", 5),
        scope="outside_answer_scope",
    )
    changes.extend(swap_changes)

    records = validate_change_records(clean, dirty, changes)
    restored, _ = restore_ground_truth(dirty, clean, records)
    assert restored == clean
    return clean, dirty, records


def main() -> None:
    clean, dirty, changes = build_demo_benchmark()
    counts = Counter(change.error_type.value for change in changes)
    print(f"entry: {clean['id_']}")
    print(f"affected cells: {len(changes)}")
    print(f"error counts: {dict(sorted(counts.items()))}")
    print("oracle restoration: verified")
    print("\nchange log")
    for change in changes:
        coordinate = ".".join(map(str, change.cell.as_tuple()))
        print(
            f"- {change.error_type.value:30s} {coordinate:35s} "
            f"{change.clean_value!r} -> {change.corrupted_value!r}"
        )
    assert clean != dirty


if __name__ == "__main__":
    main()

# Benchmark construction

## Design target

The framework creates controlled corrupted versions of clean TQA instances.
Corruptions are reversible, recorded at cell level, and allocated without using
the outputs of any evaluated detection policy. Mixed suites target 10% of all
materialized cells, with equal affected-cell mass across error types when the
source data make that feasible. Single-error suites reuse the same selected
operations for one error type at a time.

## Pipeline

1. **Normalize upstream records.** Dataset adapters produce the shared entry
   representation described in the root README.
2. **Profile columns.** Structural type, semantic type, missingness, frequency,
   and value-format statistics determine which error types are applicable.
3. **Enumerate candidates.** Each candidate names concrete affected cells and
   carries an applicability reason. Misfielded operations always name two cells
   in the same row.
4. **Generate semantic alternatives.** Synonym and abbreviation candidates are
   generated from dataset, table, column, schema, clean value, and existing
   values. Questions, SQL, answers, policy outputs, and evaluation labels are
   withheld.
5. **Validate semantic alternatives independently.** The validator checks exact
   equivalence, relation type, abbreviation direction, ambiguity, collision
   with existing values, and rejection conditions such as typos, translations,
   formatting changes, related concepts, or truncations.
6. **Allocate disjoint cells.** Allocation balances affected-cell mass by type,
   prioritizes coverage of eligible answer-supporting semantic cells, and never
   places two operations on the same physical cell.
7. **Materialize and audit.** Every change records the clean and corrupted
   values, generator, type, scope, and dependency role. Mechanical validation
   checks reversibility, collisions, quotas, density, and reference-query
   executability.

## Semantic answer-scope allocation

For synonyms and abbreviations, the primary configuration targets at least 20%
of strictly eligible answer-supporting cells per type. Allocation first gives
each eligible question one validated in-scope semantic corruption when supply
allows, then fills remaining in-scope and global type quotas. Multiple semantic
errors may be placed in one question; there is no fixed per-question operation
cap. Ineligible names, identifiers, arbitrary codes, and ambiguous values are
not forced merely to reach a numerical target.

## Reproducibility boundary

Structural corruptions are deterministic under the recorded random seed.
Semantic candidates are replayed from an independently validated frozen ledger;
fresh hosted-model generation follows the same protocol but is not expected to
reproduce wording byte for byte. The repository does not contain upstream data
or the study's derived materialized tables because redistribution permissions
must be handled separately.

The principal implementation modules are:

- `profiling.py`, `semantic_eligibility.py`, and `candidates.py`;
- `corruptions.py` and `corruption_pilot.py`;
- `allocation.py` and `rate_driven.py`;
- `semantic_*` generation, screening, validation, and ledger modules; and
- `benchmark_materialization.py`, `provenance.py`, and `oracle.py`.

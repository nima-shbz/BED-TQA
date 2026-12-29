# Building a benchmark

The shortest working example is [build_toy_benchmark.py](../examples/build_toy_benchmark.py). It creates missing values, typos, format errors, misfielded values, synonyms, abbreviations and embedded values. The misfielded operation swaps two cells, so seven operations produce eight cell records.

## Normalized TQA entry

Every source adapter emits an object with `id_`, `Question`, `SQL`, and a
`tables` object. Tables use row-major `table_content` and an ordered
`table_columns` list. Primary and foreign keys are optional but should be
retained when the source provides them.

Here is a complete example.

```json
{
  "id_": "example-1",
  "Question": "Which city has customer id 2?",
  "SQL": "SELECT city FROM customers WHERE customer_id = 2",
  "tables": {
    "table_names": ["customers"],
    "tables": [{
      "table_columns": ["customer_id", "name", "city"],
      "table_content": [[1, "Amina", "Boston"], [2, "Leo", "Seattle"]]
    }]
  }
}
```

## Frozen benchmark directory

The [runnable fixture](../examples/mini_benchmark) illustrates all six JSON Lines files. Rows use zero-based indices. Each suite ID selects one question and one corruption seed.


`clean_entries.jsonl` stores each clean entry once. Replace the empty `entry` object below with a normalized question.

```json
{"dataset": "DATASET", "entry_id": "q1", "entry": {}}
```

`clean_master_manifest.jsonl` records the seed-specific population metadata,
physical database identity, cell count, scale, and applicable types.

The mixed and single-error suite manifests each identify one question
condition and list the operation IDs used to reconstruct it. Their matching
change logs contain one row per affected cell. A misfielded operation therefore
has two rows with the same operation ID.

For example, this change records a typo in the answer column.

```json
{
  "suite_id": "condition-id",
  "operation_id": "operation-id",
  "entry_id": "question-id",
  "table": "table-name",
  "column": "column-name",
  "row": 0,
  "error_type": "typographical_corruption",
  "clean_value": "Seattle",
  "corrupted_value": "Seatle",
  "scope": "answer_supporting",
  "dependency_role": "output",
  "generator_id": "character_typo_v1"
}
```

The loader rejects incomplete directories, duplicate cell labels, mismatched
clean values, and corrupted values that disagree with the recorded delta.

## Policy result

`experiment_runner.py` emits JSON Lines. Each row identifies the dataset, seed,
condition, policy, detector model, schema linker and action budget. It also
contains precomputed regime coordinates, policy metadata, and the evaluation
object returned by `policy_evaluation.py`.

Probe-level records remain available on `PolicyRun.records`. Each record stores
the detector-column key, explicit context boundary, status, findings, processed
cells, chunking, model usage, cost, cache status, failures, and auditable call
traces.

## Building suites

The [benchmark settings](../experiments/config/benchmark.json) specify the corruption targets. The mixed suite aims to change 10% of materialized cells, split equally among error types when possible. Each single-error suite retains only the operations of one type from the mixed suite.


1. **Normalize upstream records.** Dataset adapters produce the shared entry
   representation described above.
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
errors may be placed in one question. There is no fixed per-question operation
cap. Ineligible names, identifiers, arbitrary codes, and ambiguous values are
not forced merely to reach a numerical target.

## Validating your data

Copy [config.json](../examples/config.json) to `run.local.json` in the project root. Set `benchmark_root` to your six-file directory and select `mixed` or `single_error` as the `suite_kind`. To check that the loader can reconstruct every selected instance, run the following command.

```bash
bed-tqa --config run.local.json --validate-only
```

The [benchmark loader](../src/tqa_experiments/benchmark.py) validates each change against the clean data. The [source adapters](../src/tqa_experiments/source_adapters.py) handle normalization. For generation, see [candidate enumeration](../src/tqa_experiments/candidates.py), [allocation](../src/tqa_experiments/allocation.py) and [materialization](../src/tqa_experiments/benchmark_materialization.py).

## Datasets

The study constructs benchmark instances from MMQA short, WikiSQL, SQuALL,
and BIRD. BIRD contributes only the four structural error types. Spider,
MMQA long, and KaggleDBQA are not part of the final benchmark. Machine-readable
provenance, hashes, and exclusions are recorded in [the dataset configuration](../experiments/config/datasets.json).

This repository does not redistribute upstream data or derived materialized
tables. Obtain each dataset from its official maintainers and comply with its
current license or terms of use before running the adapters.

Pinned sources are available for two datasets.

- WikiSQL: `https://github.com/salesforce/WikiSQL.git` at commit
  `cffb423077756d04c1bac5bcd45167c86903fbcb`. The file `data.tar.bz2` has SHA-256
  `755c728ab188e364575705c8641f3fafd86fb089cb8b08e8c03f01832aae0881`.
- SQuALL: `https://github.com/tzshi/squall.git` at commit
  `ee6dda91eacafd5ee800eb3fdc5d3a6575dc47e7`. The file `data/squall.json` has SHA-256
  `ceb244393916dc035a2f71a784c634d6a5fd4595b63e05d3b2fa58883af4f5cd`.

MMQA refers specifically to Jian Wu et al.'s ICLR 2025 multi-table,
multi-hop benchmark, not the earlier multimodal dataset with the same acronym.
The study used a 465-entry normalized short-table snapshot (SHA-256
`cd9045912c088dda7519f87db0f1dae6c0d134f60f0cb4fa7b58d350e7ee7f53`).
The BIRD normalized snapshot contains 400 entries (SHA-256
`a06198d87eb3477aca1ad02dcbc5cbf454952f40ee4f927ea49e11e902f1fece`).
The exact upstream release identifiers and full normalization recipes for
these two inherited snapshots were not preserved. A byte-identical rebuild of
those normalized inputs is therefore not claimed.


Structural corruption is seeded. The study also used a frozen ledger of independently validated semantic candidates. That ledger, private working files for semantic calibration and the materialized source tables are excluded. The [generation and validation prompts](prompts.md) document the procedure. Fresh model calls can produce different substitutions.

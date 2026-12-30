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

Obtain the source data under each dataset's terms. This repository includes
code and selection metadata and excludes upstream tables and materialized data.
See [BIRD reconstruction](#bird-reconstruction) and [MMQA reconstruction](#mmqa-reconstruction)
for the two clean input workflows. The following commits identify the WikiSQL and SQuALL releases.

- WikiSQL: `https://github.com/salesforce/WikiSQL.git` at commit
  `cffb423077756d04c1bac5bcd45167c86903fbcb`. The file `data.tar.bz2` has SHA-256
  `755c728ab188e364575705c8641f3fafd86fb089cb8b08e8c03f01832aae0881`.
- SQuALL: `https://github.com/tzshi/squall.git` at commit
  `ee6dda91eacafd5ee800eb3fdc5d3a6575dc47e7`. The file `data/squall.json` has SHA-256
  `ceb244393916dc035a2f71a784c634d6a5fd4595b63e05d3b2fa58883af4f5cd`.

Structural corruption is seeded. The study also used a frozen ledger of independently validated semantic candidates. That ledger, private working files for semantic calibration and the materialized source tables are excluded. The [generation and validation prompts](prompts.md) document the procedure. Fresh model calls can produce different substitutions.

### BIRD reconstruction

We use the `dev_20240627` development release of [BIRD (Li et al., NeurIPS 2023)](https://bird-bench.github.io/). The authors publish the data under [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/). BED-TQA selects questions and tables, limits their size and recomputes answers on the resulting tables.

After installation, run from the repository root.

```bash
python experiments/reconstruct_bird.py --download
python experiments/reconstruct_bird.py --verify-only
```

The first command caches the [official archive](https://bird-bench.oss-cn-beijing.aliyuncs.com/dev.zip) under `data/sources/upstream/bird/dev.zip`. It verifies the archive's size and SHA-256 against [datasets.json](../experiments/config/datasets.json) before opening it. Allow about 1 GB of temporary space in addition to the download. The script extracts one SQLite database at a time and discards it after reading the selected tables.

If you already have the original ZIP, use `python experiments/reconstruct_bird.py --archive /path/to/dev.zip` instead of the download command. You can also pass `--source-dir PATH` for a directory containing `dev.zip`. Use `--root PATH` on each command to replace the default `data/` directory. The script leaves conflicting files unchanged.

| Local output | Contents |
| --- | --- |
| `data/sources/normalized/bird.json` | Original 400-question snapshot, including reference SQL, tables and answers |
| `data/benchmarks/bird/clean_entries.jsonl` | All 234 distinct construction questions, sorted by entry ID |
| `data/benchmarks/bird/evaluation_cases.csv` | The 372 main evaluation cases with question ID, seed and the case ID used in [recorded measurements](../experiments/README.md) |

The [selection manifest](../experiments/config/bird.csv) records the original question order. Each row gives the zero-based index into `dev.json`, the selected table indices in SQLite schema order and the construction and evaluation seeds. An empty seed list means the question was excluded from that stage. Each seed uses 150 construction questions and 124 evaluation questions. Across seeds, 181 distinct questions appear in the main evaluation.

For each question, the [adapter](../src/tqa_experiments/source_adapters.py) reads up to 100 rows from the start of each selected table in SQLite scan order. The selected tables together contain at most 4,000 cells. The reference query runs on these tables, so its answer can differ from the answer on the full database. The historical `_row_count` field counts rows in the query result.

The [reconstruction script](../experiments/reconstruct_bird.py) checks all 400 answers and the SHA-256 of the entire normalized file. Offline verification reruns the queries and checks both derived files without reading the archive. Recreating the exact corruptions would also require the private change logs. To verify the published results directly, run `python experiments/reproduce.py`.

### MMQA reconstruction

We use the multi-table benchmark from [Wu et al. (ICLR 2025)](https://proceedings.iclr.cc/paper_files/paper/2025/hash/794a425a2e47e05d29d30f79b79a692d-Abstract-Conference.html). The [public source folder](https://drive.google.com/drive/folders/1XQ9djKSK4yjxLWAmHMzsyPAKMqdCIpXo) contains the tables, reference SQL and key annotations. We could not verify an explicit license for redistributing MMQA. Check the source terms before use and keep the downloaded and reconstructed files local.

After installing the package, run from the repository root.

```bash
python experiments/reconstruct_mmqa.py --download
```

The script caches missing files under `data/sources/upstream/mmqa/`. It verifies file sizes and SHA-256 hashes against [datasets.json](../experiments/config/datasets.json) before reading any records. If Drive limits automatic downloads, save both original files in the same directory and pass its path instead.

```bash
python experiments/reconstruct_mmqa.py --source-dir /path/to/mmqa
```

| Source file | Questions selected |
| --- | ---: |
| `Synthesized_two_table.json` | 365 |
| `Synthesized_three_table.json` | 100 |

The second file includes questions with four or five tables. The [selection manifest](../experiments/config/mmqa_short.csv) lists the exact 465 records in study order. Each row gives the source file, original ID, byte offset and length, cohort and validation hashes. The byte ranges let the script read selected records without loading both arrays into memory.

| Local output | Contents |
| --- | --- |
| `data/sources/normalized/mmqa_len_lt100.json` | All 465 inputs, in manifest order, with clean answers |
| `data/benchmarks/mmqa/clean_entries.jsonl` | The 150 questions used for benchmark construction, sorted by entry ID |

The manifest labels 141 questions as `evaluation`, nine additional questions as `construction` and the remaining 315 as `pool`. The 141 evaluation questions yield 423 mixed-error cases across the three [study seeds](../experiments/config/study.json). To find a case in `records/mixed.csv`, take the first 15 hexadecimal characters of the SHA-256 digest of the UTF-8 string `mixed:MMQA:{seed}:{entry_id}`.

### What the MMQA checks cover

The [adapter](../src/tqa_experiments/source_adapters.py) preserves table and column order, row order, questions, SQL and keys. For numeric tables that mix integers and floats, it converts integers to floats to match the study's input types. The script checks each normalized input against its manifest hash before running the SQL and checks the result against the expected clean answer hash. The hashes use UTF-8 JSON with sorted keys, unescaped Unicode and Python's default JSON separators.

The historical file hash in `datasets.json` describes the original snapshot. The reconstruction omits the unused `used_keys` metadata and computes answers by executing SQL, as in the evaluation. Use the per-entry checks to verify the rebuilt files offline.

```bash
python experiments/reconstruct_mmqa.py --verify-only
```

Use `--root PATH` on each command to replace the default `data/` directory. Existing files with mismatched contents are left unchanged. The clean entries alone cannot reproduce the exact corrupted tables without the original change logs. The [recorded measurements](../experiments/README.md) support recomputing the reported comparisons without downloading any tables.

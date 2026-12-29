# Artifact formats

## Normalized TQA entry

Every source adapter emits an object with `id_`, `Question`, `SQL`, and a
`tables` object. Tables use row-major `table_content` and an ordered
`table_columns` list. Primary and foreign keys are optional but should be
retained when the source provides them.

## Frozen benchmark directory

`clean_entries.jsonl` stores each clean entry once:

```json
{"dataset": "DATASET", "entry_id": "q1", "entry": {}}
```

`clean_master_manifest.jsonl` records the seed-specific population metadata,
physical database identity, cell count, scale, and applicable types.

The mixed and single-error suite manifests each identify one question
condition and list the operation IDs used to reconstruct it. Their matching
change logs contain one row per affected cell. A misfielded operation therefore
has two rows with the same operation ID.

Required change-log fields are:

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

## Recorded results

The [evidence directory](../results/README.md) describes the policy labels, aggregation, blank metrics and dataset-specific samples. Use the anonymous case identifier within each experiment to pair policies. Identifier formats and sampling units vary between experiments. Source IDs identify resampling clusters. The [ranker matrix](../scripts/action_selection/training/README.md) uses its own integer case and action IDs.

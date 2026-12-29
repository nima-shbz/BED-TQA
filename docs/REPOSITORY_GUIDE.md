# Implementation guide

Start with [the toy examples](../examples/README.md). The [source adapters](../src/tqa_experiments/source_adapters.py) normalize table inputs, the [benchmark builder](../src/tqa_experiments/benchmark_materialization.py) injects controlled errors, and the [runner](../src/tqa_experiments/experiment_runner.py) compares the three policies.

[Benchmark construction](BENCHMARK_CONSTRUCTION.md) · [Detector and repair policies](POLICIES.md) · [Models and prompts](MODELS_AND_PROMPTS.md) · [File formats](ARTIFACT_FORMATS.md)

## Implementation map

### Source handling and query scope

- `source_adapters.py` converts supported source records to the shared entry
  representation.
- `source_catalog.py` enumerates configured local datasets.
- `entries.py` provides strict table and cell access.
- `execution.py` executes the reference query over materialized tables.
- `provenance.py` derives answer-supporting cells and output, value, and gating
  roles from reference SQL.

### Candidate construction

- `profiling.py` computes structural, semantic, missingness, frequency, and
  format evidence for each column.
- `semantic_eligibility.py` excludes identifiers, names, arbitrary codes, and
  other attributes for which synonyms or abbreviations are not meaningful.
- `candidates.py` enumerates concrete structural and semantic opportunities.
- `semantic_screening.py`, `semantic_validation.py`, and the other
  `semantic_*` modules implement generation, mechanical checks, independent
  validation, review, and frozen-ledger replay.

### Allocation and materialization

- `allocation.py` implements seeded allocation over explicit type, scope,
  dataset, scale, and role strata while preventing cell collisions.
- `rate_driven.py` defines the all-cell density denominator, equal-share type
  quotas, and conditional semantic answer-scope targets.
- `corruptions.py` contains reversible operators for the seven active types.
- `benchmark_materialization.py` applies selected operations, checks the exact
  clean/dirty delta, executes the reference query, and verifies oracle repair.
- `conditions.py` loads a frozen benchmark from its six line-oriented files and
  reconstructs dirty conditions without duplicating complete databases.

### Policies and evaluation

- `detector_agents.py` contains the seven per-type investigators.
- `detector_bank.py` gives every policy the same detector implementations and
  applicability rules.
- `policy_types.py` defines probes, context boundaries, findings, usage, and
  policy-run records.
- `plan_scope.py` derives the reference-plan footprint, roles, and literals.
- `policies.py` implements policy selection and the scoring interfaces.
- `interleaved_online.py` resolves operator inputs and applies immediate repairs.
- `dynamic.py` runs changing databases and checks cached inputs.
- `experiment_runner.py` loads frozen conditions, runs the three policies under
  shared budgets, and writes one evaluation record per policy and condition.
- `policy_evaluation.py` computes cell detection, typed detection, answer
  support, answer quality, usage, cost, and waste statistics.

## Running on a materialized benchmark

A benchmark directory must contain:

```text
clean_entries.jsonl
clean_master_manifest.jsonl
mixed_suite_manifest.jsonl
mixed_change_log.jsonl
single_error_suite_manifest.jsonl
single_error_change_log.jsonl
```

Copy `configs/experiments/example_local.json`, change `benchmark_root`, budgets,
model settings, and linker choice, then validate it:

```bash
python -m tqa_experiments.experiment_runner \
  --config configs/experiments/my_run.json \
  --validate-only
```

Fresh detector execution uses hosted models and therefore requires the
`providers` dependency group, provider credentials in the environment, an
output path, and the explicit `--allow-paid-api` flag. Execution is rejected
unless the config also supplies exact allowed model names, price assumptions,
a provider-call ceiling, and a maximum reserved-cost ceiling.


For a new study, see [dataset acquisition](DATASETS.md) and the [release scope](RELEASE_SCOPE.md). To verify the saved measurements, see [reproduction instructions](REPRODUCIBILITY.md).

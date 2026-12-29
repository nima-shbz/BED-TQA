# BED-TQA

Supplementary code and results for **Budgeted Data Error Detection for Table Question Answering**.

A detection action applies one error-specific detector to one column. The benchmark tests how to spend a limited number of actions to recover correct answers. Offline selects columns from the database alone. Question-only uses the question and schema links. Online also uses the plan and repairs eligible cells after each action.

## Start here

From the repository root, use Python 3.11 or later to check the released files and recompute the main results. Both commands use the standard library, run offline and require no credentials.

```bash
python scripts/verify_release.py
python scripts/verify_claims.py
```

With reference plans, oracle repair and a budget equal to the database column count, the 1,572 mixed-error question–seed instances give the following results. Each dataset receives equal weight.

| Policy | Answer accuracy | Mean tokens per question |
| --- | ---: | ---: |
| Offline | 51.8% | 5,647 |
| Question-only | 68.4% | 3,805 |
| Online | 67.2% | 3,242 |

These results use GPT-5.4-mini detectors. See [the evidence map](CLAIM_EVIDENCE_MAP.md) for the corresponding records, [reproduction instructions](REPRODUCIBILITY.md) for plots, dynamic updates and ranker training, and [data access](DATASETS.md) for source versions and limits. [Earlier results](historical/README.md) use different settings.

## Installation

Python 3.11 or newer is required.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -e '.[dev]'
```

Install the optional provider dependencies only when you intend to make fresh
model calls:

```bash
python -m pip install -e '.[providers]'
```

The default detector gateway is disabled. Importing the package, running the
tests, and executing the quickstart do not contact any external service.

For recorded package versions, see
`requirements-frozen.txt`. Install the `analysis` extra to regenerate figures.

## Quickstart

```bash
python examples/quickstart.py
```

The example performs three offline operations:

1. injects a reversible typographical error into a small table;
2. verifies oracle restoration; and
3. shows which detector probes each policy allocates under the same budget.

It uses a recording detector bank, so it demonstrates policy information
boundaries and allocation without spending API credits.

## Tutorials and examples

Two executable notebooks walk through the main artifact components:

- [Benchmark construction](notebooks/01_benchmark_construction.ipynb) injects
  all seven error types into a synthetic TQA instance, inspects the cell-level
  change log, and verifies exact restoration.
- [Policy comparison](notebooks/02_policy_comparison.ipynb) runs Offline,
  Question-only and Online under the same probe budget and audits the
  context available to each policy.

Install the notebook tools and start Jupyter from the repository root:

```bash
python -m pip install -e '.[notebooks]'
jupyter lab
```

The same demonstrations are available as scripts:

```bash
python examples/build_toy_benchmark.py
python examples/compare_policies.py
```

Both tutorials use synthetic data and a recording detector bank, so they run
without provider credentials, external datasets, or API charges.

## End-to-end benchmark validation

The repository includes a complete, small frozen benchmark fixture. It uses the
same catalog, manifests, change logs, provenance reconstruction, and validation
path as a full experiment:

```bash
python scripts/validate_benchmark.py examples/mini_benchmark
python -m tqa_experiments.experiment_runner \
  --config configs/experiments/example_local.json \
  --validate-only
```

To use a materialized study benchmark, copy the example experiment config and
set `benchmark_root` to its directory. Fresh detector execution is disabled
unless `--allow-paid-api` is supplied explicitly.

## Input format

Each normalized question is a JSON object with a stable identifier, question,
reference SQL, and one or more materialized tables:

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

`foreign_keys` and `primary_keys` may be added when available. The adapters in
`source_adapters.py` convert supported upstream records to this representation.
Upstream data are not redistributed here; see [DATASETS.md](DATASETS.md).

## Benchmark construction

The benchmark pipeline is described in
[docs/BENCHMARK_CONSTRUCTION.md](docs/BENCHMARK_CONSTRUCTION.md). The minimal
API for a deterministic corruption is:

```python
import random

from tqa_experiments.cells import CellRef
from tqa_experiments.corruptions import apply_cell_corruption
from tqa_experiments.taxonomy import ErrorType

dirty_entry, change = apply_cell_corruption(
    clean_entry,
    CellRef("customers", "city", 1),
    ErrorType.TYPOGRAPHICAL_CORRUPTION,
    rng=random.Random(1701),
)
```

Synonym, abbreviation, and embedded-value corruptions require a matching,
independently validated `SemanticVariant`; they are never generated from a
hard-coded global synonym list.


## Running policies

The example runner compares the three policies with independent detector caches. It uses a lexical linker on synthetic data. The study uses recorded model-based links. See [model settings](docs/MODELS_AND_PROMPTS.md) for the distinction.

The public Online interface accepts an entry, a detector bank, a schema linker and an in-place repair function. The callback receives the working database and eligible cell coordinates. For example, this callback implements oracle repair on a local clean and dirty pair.

```python
from tqa_experiments import OnlinePolicy
from tqa_experiments.entries import cell_value, set_cell_value

def restore(state, flags):
    for cell in flags:
        set_cell_value(state, cell, cell_value(clean_entry, cell))

result = OnlinePolicy(bank, question_linker=linker).run(
    dirty_entry, physical_source=source_id,
    question=dirty_entry["Question"], repair=restore,
)
repaired_entry = result.state
```

See [the implementation guide](docs/REPOSITORY_GUIDE.md), [policy definitions](docs/POLICIES.md), [prompt templates](prompts/acl/README.md) and [artifact formats](docs/ARTIFACT_FORMATS.md). The [release scope](REVIEW_STATUS.md) describes which procedures are executable and which use recorded outcomes.

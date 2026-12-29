# Synthetic examples

Follow [the installation instructions](../docs/REPRODUCIBILITY.md), then run these commands from the repository root. They do not call a model.

| Command | What to look for |
| --- | --- |
| `python examples/quickstart.py` | A reversible error, the oracle repair and each policy's selected checks |
| `python examples/build_toy_benchmark.py` | All seven error types and a cell-level change log |
| `python examples/compare_policies.py` | Which detector–column pairs each policy examines under a shared budget |

For interactive versions, install `python -m pip install -e '.[notebooks]'` and run `jupyter lab`. Open [benchmark construction](notebooks/01_benchmark_construction.ipynb) or [policy comparison](notebooks/02_policy_comparison.ipynb).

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
For redistribution limits, see [DATASETS.md](../docs/DATASETS.md).

## Benchmark construction

The benchmark pipeline is described in
[docs/BENCHMARK_CONSTRUCTION.md](../docs/BENCHMARK_CONSTRUCTION.md). The minimal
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

The example runner compares the three policies with independent detector caches. It uses a lexical linker on synthetic data. The study uses recorded model-based links. See [model settings](../docs/MODELS_AND_PROMPTS.md) for the distinction.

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

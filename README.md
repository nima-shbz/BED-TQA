# BED-TQA

**Budgeted error detection for table question answering**

A misspelled city can change the answer to a SQL query. If you only have time to check a few columns, which errors should you look for first?

BED-TQA lets you inject known errors into tables, compare how detection policies spend a fixed budget, and measure whether repairs recover the correct answer. Each corruption has a cell-level record, so you can trace an answer back to the values that changed.

[Quickstart](#quickstart) · [Benchmark format](docs/benchmark.md) · [Rebuild MMQA](#rebuild-mmqa) · [Detection policies](docs/policies.md) · [Experiments](experiments/README.md) · [Prompts](docs/prompts.md)

## Quickstart

Use Python 3.11 or newer. From the repository root, install the package in a virtual environment and run the local example.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e .
python examples/quickstart.py
```

```text
Which city has customer id 2?
Before repair: Seatle
Flagged customers.city at row index 1
After repair: Seattle
```

The [example](examples/quickstart.py) gives Online one detection action. A small spelling detector checks city names against a local vocabulary. The repair function changes only the flagged cell, then the example reruns the query and checks the answer against the clean table. **All examples and recorded analyses run without API keys.**

## Work with a benchmark

A benchmark stores clean tables once. A suite pairs each question with a corruption seed and a list of changes. The loader applies those changes and returns both versions of the data.

```python
from pathlib import Path
from tqa_experiments.benchmark import FrozenBenchmark
from tqa_experiments.execution import execute_reference

benchmark = FrozenBenchmark(Path("examples/mini_benchmark"))
case = benchmark.load(benchmark.suite_ids("mixed")[0])

print(case.dirty_entry["SQL"])
print(execute_reference(case.dirty_entry))  # [['Seatle']]
print(execute_reference(case.clean_entry))  # [['Seattle']]
```

| Task | Run from the project root |
| --- | --- |
| Create and reverse all seven error types | `python examples/build_toy_benchmark.py` |
| Inspect which checks each policy selects | `python examples/compare_policies.py` |
| Validate the example benchmark | `bed-tqa --config examples/config.json --validate-only` |

To use your own tables, start with the [input schema and change log](docs/benchmark.md) and adapt the [example configuration](examples/config.json). The [policy guide](docs/policies.md) explains how to supply a detector, change the order of checks and run hosted inference.

## Rebuild MMQA

After installation, run these commands from the repository root to reconstruct and verify the **clean MMQA inputs**. The first command downloads two [public source files](https://drive.google.com/drive/folders/1XQ9djKSK4yjxLWAmHMzsyPAKMqdCIpXo) (about 958 MB total). The second repeats the checks offline. Neither requires an API key.

```bash
python experiments/reconstruct_mmqa.py --download
python experiments/reconstruct_mmqa.py --verify-only
```

The script checks the source files, restores the original order of all 465 questions and runs each reference query in SQLite. It writes the normalized inputs and 150 clean benchmark entries under `data/`. Of those 150 questions, 141 appear in the main evaluation across three seeds (423 cases).

The repository excludes the original tables and frozen corruption logs. See [MMQA reconstruction](docs/benchmark.md#mmqa-reconstruction) for local-file instructions, output paths and usage terms. To recompute published metrics from saved measurements, skip the download and use the commands below.

## Compare policies

One **detection action** applies one error-specific detector to one column. The default budget equals the number of columns in the database. A policy can spend several actions on the same column.

| Policy | How it selects checks | Answer accuracy | Mean tokens |
| --- | --- | ---: | ---: |
| Offline | Uses the data alone to rank columns across the database | 51.8% | 5,647 |
| Question-only | Checks columns linked to the question | 68.4% | 3,805 |
| Online | Uses the query plan and updates the rows eligible for repair after each check | 67.2% | 3,242 |

These results average the four datasets equally across 1,572 question–seed instances with mixed errors and reference plans. Oracle repair restores flagged cells that were actually corrupted. Question-only had the highest answer accuracy in this comparison. Online used the fewest tokens.

[Browse results by dataset and plan](experiments/results.csv) or recompute the comparisons from saved measurements with the Python standard library. This command also works before installation.

```bash
python3 experiments/reproduce.py
```

See the [experiment guide](experiments/README.md) to redraw the figures, recompute confidence intervals or train action rankers. The original tables and hosted model responses are excluded. The [dataset notes](docs/benchmark.md#datasets) describe source versions and reconstruction limits.

## Development

```bash
python -m pip install -e '.[dev,detectors,analysis]'
python -m pytest -q
python experiments/reproduce.py --all
```

The [source package](src/tqa_experiments) implements benchmark construction, detection, repair and evaluation. The [tests](tests) cover the policy interfaces, budget accounting and SQL execution. For interactive examples, install `.[notebooks]` and open [benchmark construction](examples/notebooks/01_benchmark_construction.ipynb) or [policy comparison](examples/notebooks/02_policy_comparison.ipynb) in JupyterLab.

## License

No public license has been selected for the original code. This notice grants no license. Each upstream dataset has its own terms.

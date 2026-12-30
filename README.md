# BED-TQA

**Budgeted error detection for table question answering**

A misspelled city can change the answer to a SQL query. If you only have time to check a few columns, which errors should you look for first?

BED-TQA lets you inject known errors into tables, compare how detection policies spend a fixed budget, and measure whether repairs recover the correct answer. Each corruption has a cell-level record, so you can trace an answer back to the values that changed.

[Quickstart](#quickstart) · [Benchmark format](docs/benchmark.md) · [Rebuild the benchmark](#rebuild-the-evaluation-benchmark) · [Detection policies](docs/POLICIES.md) · [Experiments](experiments/README.md) · [Prompts](docs/prompts.md)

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

To use your own tables, start with the [input schema and change log](docs/benchmark.md) and adapt the [example configuration](examples/config.json). The [policy guide](docs/POLICIES.md) explains how to supply a detector, change the order of checks and run hosted inference.

## Rebuild the evaluation benchmark

To check the reported numbers without downloading any tables, [recompute the saved measurements](#compare-policies). To inspect the injected errors and run queries on the corrupted tables, install the package as above. SQuALL also needs [Node.js](https://nodejs.org/) on your PATH for its SQL evaluator.

```bash
python experiments/reconstruct_corruptions.py --download
python experiments/reconstruct_corruptions.py --verify-only
```

The first command downloads missing [source files](docs/benchmark.md#datasets) for BIRD, MMQA, SQuALL and WikiSQL (about 1.35 GB total). It rebuilds **1,572 mixed-error cases** and **9,888 single-error cases** under `data/benchmarks/evaluation/`. The second command checks the saved files offline and reruns the reference queries to verify the recorded no-repair results. Neither command calls a model or needs an API key.

The two suites share **79,475 changed cells**. The single-error suite isolates each error type and includes 3,754 unchanged controls. The study reports results on the 6,134 corrupted single-error cases. Use `cases.csv` to look up any recorded case and load its tables with `FrozenBenchmark`.

For a smaller first run, use `python experiments/reconstruct_corruptions.py --dataset WikiSQL --download` (26 MB). See the [reconstruction guide](docs/benchmark.md#reconstruct-the-evaluation-suites) for a working example, the matching verification command and details of the frozen semantic choices.

## Rebuild clean inputs

For just the clean BIRD or MMQA inputs, use the commands below. The full reconstruction automatically reuses these files when available.

### Rebuild BIRD

```bash
python experiments/reconstruct_bird.py --download
python experiments/reconstruct_bird.py --verify-only
```

The [BIRD development archive](https://bird-bench.github.io/) (346 MB) reproduces the original 400-question file byte for byte. Of the 234 questions used for benchmark construction, 181 appear in the main evaluation. The selection varies by seed, with 124 questions per seed and 372 cases in total. The [BIRD guide](docs/benchmark.md#bird-reconstruction) explains how to use a local ZIP and match each case to its recorded results.

### Rebuild MMQA

```bash
python experiments/reconstruct_mmqa.py --download
python experiments/reconstruct_mmqa.py --verify-only
```

The script selects 465 questions from the two [MMQA source files](https://drive.google.com/drive/folders/1XQ9djKSK4yjxLWAmHMzsyPAKMqdCIpXo) (958 MB total) and restores their study order. Of the 150 construction questions, the same 141 appear in all three evaluation seeds (423 cases). See the [MMQA guide](docs/benchmark.md#mmqa-reconstruction) for local-file instructions, output paths and usage terms.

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

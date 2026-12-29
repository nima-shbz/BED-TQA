# Reproduce the results

## 1. Check the saved results

From the project root, run `python3 review.py` with Python 3.9 or later. This command checks the file manifest and recomputes the main results in [RQ1–RQ3](../results/README.md) using only the standard library. It displays the policy comparison, all six rows of Table 4 and the workload costs. It works without a network connection.

The check uses recorded per-instance measurements and does not run fresh inference. The [release scope](RELEASE_SCOPE.md) explains the available inputs.

## 2. Run the implementation and tests

The remaining commands use Python 3.11 or later. Install the dependencies once in a virtual environment. The [recorded versions](requirements-frozen.txt) document the plotting environment.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[dev,analysis,detectors]'
python -m pytest -q
python examples/quickstart.py
python examples/build_toy_benchmark.py
python examples/compare_policies.py
python scripts/validate_benchmark.py examples/mini_benchmark
python -m tqa_experiments.experiment_runner --config configs/experiments/example_local.json --validate-only
```

The [examples](../examples/README.md) use synthetic data and a recording detector. They exercise the interfaces without provider calls.

## 3. Regenerate the plots and check the intervals

```bash
python scripts/regenerate_main_assets.py
python scripts/verify_figure3a.py
python scripts/check_dynamic.py
```

The first command writes Figures 2–5 to `outputs/figures/`. Compare them with the PDFs linked in the [results guide](../results/README.md). Add `--check` to require byte-identical files when the fonts and plotting environment match. The next commands recompute the source bootstrap for Figure 3a and the dynamic update estimates, intervals and crossovers from 1,404 question outcomes.

## 4. Refit the rankers and replay recorded checks

```bash
python scripts/action_selection/refit.py
python scripts/action_selection/replay/run.py --verify
```

The [ranker guide](../scripts/action_selection/README.md) describes the training labels, four held-out datasets and the fixed GPT-5-mini replay. The [Table 4 comparison](../results/rq2/table4.csv) uses interleaved GPT-5.4-mini detection. Use `review.py` to verify those figures.

## Running a new study

See [input formats](ARTIFACT_FORMATS.md), [source access](DATASETS.md), [the implementation guide](REPOSITORY_GUIDE.md) and [model settings](MODELS_AND_PROMPTS.md). Only fresh hosted inference requires the optional `providers` dependencies and local provider access. The study held schema links and generated plans fixed across comparisons. The synthetic demonstration uses lexical linking.

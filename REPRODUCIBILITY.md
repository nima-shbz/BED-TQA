# Reproducing the results

Run the commands from the repository root with Python 3.11 or newer. No step on this page requires a model call. For a fresh checkout the first two commands need only the standard library.

## 1. Check the recorded measurements

```bash
python scripts/verify_release.py
python scripts/verify_claims.py
```

The first command verifies file integrity and checks for common secret and identifier patterns. The second reads per-case outcomes and recomputes the point estimates listed in [the evidence map](CLAIM_EVIDENCE_MAP.md). It checks coverage, the recall denominator, policy contrasts, random draws, timing, practical repair, detector comparisons and repeated-question costs. The saved answers are correctness indicators. The check does not execute SQL on the original databases.

## 2. Run the implementation locally

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[dev,analysis]'
python -m pytest -q
python examples/quickstart.py
python examples/build_toy_benchmark.py
python examples/compare_policies.py
python scripts/validate_benchmark.py examples/mini_benchmark
python -m tqa_experiments.experiment_runner --config configs/experiments/example_local.json --validate-only
```

The toy data exercise benchmark construction, restoration and policy selection. The tests also cover joins, filtering, grouped and nested queries, operator order, deferred repair, plan-wide selection and invalidation of cached inputs.

## 3. Rebuild figures and verify workload results

```bash
python scripts/regenerate_main_assets.py
python evidence/acl/verify_figure3a.py
python scripts/check_dynamic.py
```

The first command writes four PDFs to `outputs/figures/`. The published PDFs stay in `artifacts/figures/`. The optional `--check` flag tests for byte-identical output. Fonts, operating system and plotting versions can change PDF bytes. The other commands check the source-level intervals for Figure 3(a) and recompute the dynamic study summaries, paired differences, prefixes and crossovers from 1,404 outcomes. The dynamic checks use NumPy.

## 4. Refit the rankers and replay recorded actions

```bash
python action_selection/refit.py
python action_selection/replay/run.py --verify
```

The [replay guide](action_selection/README.md) explains the held-out splits, training matrix and recorded GPT-5-mini detector bank. The current interleaved results use GPT-5.4-mini detectors. See [the file guide](evidence/README.md) for the policy keys used to verify them.

## Running new experiments

The [repository guide](docs/REPOSITORY_GUIDE.md) describes the normalized benchmark format. The local example uses lexical linking. Live detection requires provider dependencies, local credentials, configured model and cost limits and the explicit `--allow-paid-api` option. Never commit provider credentials, local tables or request logs.

For the study, schema links and generated plans were held fixed across detector runs. The local example cannot recreate the original provider responses. A fresh benchmark requires local source data and validated semantic candidates. The release includes source hashes, experimental outcomes and the numerical training and evaluation inputs. See [dataset access](DATASETS.md) for the limits on rebuilding normalized BIRD and MMQA inputs.

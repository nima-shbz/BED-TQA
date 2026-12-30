# Reproducing the results

Run commands from the repository root. The default check uses the Python standard library. It verifies the archive checksum, recomputes the main estimates from recorded outcomes and checks them against the saved summaries. It requires no API credentials or source databases.

```bash
python3 experiments/reproduce.py
```

[results.csv](results.csv) contains the main comparison by dataset and plan. All rows use the default action budget and oracle repair. Accuracy is a percentage. Tokens are the mean per question–seed instance.

To rebuild the clean and corrupted evaluation tables, run `python experiments/reconstruct_corruptions.py --download` after installation. The [reconstruction guide](../docs/benchmark.md#reconstruct-the-evaluation-suites) explains verification, prerequisites and how to join `cases.csv` to the measurements.

For clean inputs alone, follow the [BIRD](../docs/benchmark.md#bird-reconstruction) or [MMQA](../docs/benchmark.md#mmqa-reconstruction) guide. The [BIRD manifest](config/bird.csv) lists the seeds selected for each question. The [MMQA manifest](config/mmqa_short.csv) lists the same evaluation questions for all three seeds.

For BIRD, join `data/benchmarks/bird/evaluation_cases.csv` to `records/mixed.csv` in the archive on `case` and `seed`. Each of the 372 question–seed pairs has multiple rows in the measurements, one for each policy and setting.

## Additional analyses

Install the analysis dependencies with `python -m pip install -e '.[analysis]'`. Use `python experiments/reproduce.py --all` for the complete offline workflow or select individual analyses.

| Option | What it does |
| --- | --- |
| `--figures` | Redraw the four PDFs in `outputs/figures/` |
| `--intervals` | Recompute the source-level bootstrap for action budgets and dynamic updates |
| `--rankers` | Refit both rankers and verify the earlier fixed-output replay |

**Reference plots**  [Mixed and single errors](figures/mixed_and_single.pdf) · [Sensitivity](figures/sensitivity.pdf) · [Reuse](figures/reuse.pdf) · [Repair by error type](figures/repair_by_type.pdf)

For a byte-level figure comparison, run `python experiments/analysis/figures.py --check` with the [recorded versions](requirements.txt) and matching fonts. Rendering can differ across systems.

## Inspect the data

[measurements.zip](measurements.zip) stores the numerical results as CSV and JSON Lines. The scripts read it directly. To explore the files with other tools, extract them into a local working directory.

```bash
python3 -m zipfile -e experiments/measurements.zip outputs/data
```

| Directory in the archive | Contents |
| --- | --- |
| `tables/` | Aggregate estimates, paired differences and plot inputs. Start with `main_summary.csv` or `selection.csv`. |
| `records/` | Anonymous outcomes for mixed and single errors, repair, context, budget, scale and reuse experiments |
| `single_error/` and `context/` | Breakdowns by error type, dataset and available query context |
| `updates/` | Per-question update streams, summary estimates and cost crossovers |
| `rankers/` | Training features, labels, candidate actions and recorded repair outcomes |

Pair rows by case ID within each experiment. Case IDs are local to a study. Source IDs identify groups resampled together. The token-cap and query-scope results are available only as aggregates in `tables/caps_summary.csv` and the `scope` panel in `tables/chart.csv`.

The [study design](config/study.json) documents the samples and settings. The [policy configuration](config/policies.json) and [budget rules](config/policy_contract.json) describe the actions available to each policy. To run new evaluations, see [the policy guide](../docs/policies.md).

## Main comparison

Each mixed-error case identifies one question and corruption seed. There are 1,572 cases from 249 physical sources across BIRD, MMQA, SQuALL and WikiSQL. Each case has 68 combinations of policy, setting and budget. Only compare policies on the same sample and plan setting.

| Key in `mixed.csv` | Interpretation |
| --- | --- |
| `offline`, `question_only`, `active` | Offline, Question-only and default Online |
| `deferred` | Same operator order and row eligibility as Online, with repair after detection |
| `fixed` | Batch control using a fixed action order |
| `interleaved` | Diagnostic that restricts detector evidence to the current operator's rows |
| `full_current` | Full current column for both evidence and repair |
| `stage_fixed` | Fixed-stage control |
| `type`, `learned` | Detector-only and all-feature scores applied within each operator |
| `pick_type`, `pick_learned` | Plan-wide selection using those scores, followed by execution in operator order |
| `gen` and `gen_…` | Generated plans, with `gen` denoting default Online |

The default `active` arm uses the full current column as evidence and limits repairs to rows reaching the operator. `C` is the physical database width. An action can finish without an LLM call. A blank metric is unavailable. Recall also excludes cases without in-scope corrupted cells. Its main denominator is 1,497 and answer accuracy uses all 1,572.

## Aggregation and units

- `Macro` averages the dataset means equally. Accuracy and recall are fractions unless a column explicitly reports percent. The detector model summary uses percent. Differences labeled `pp` use percentage points. Relative changes use unrounded estimates.
- `panel=1` identifies the shared density and width comparison. The full Online samples are larger. The row experiment uses 120 questions at each of three sizes. It has its own source sample.
- `correct` in the random selection file stores 100 binary outcomes. Read it as text to preserve leading zeros. `token_draws` gives the corresponding costs. The repair file contains per-instance averages.
- On static workloads, `order=0` is the original sequence. For a prefix of length `A`, charge Offline once and divide its cost by `A`. The case file repeats that initial cost for convenience. `usd_1k` is cost in USD per 1,000 questions.
- The dynamic study uses 12 sources, three seeds and 234 question–seed observations per policy and schedule. `spread` introduces changes between successive questions. `paired` averages the early and late schedules that combine adjacent updates. These two schedules share the same workload. Half the operations are applied before the first question, rounding up.
- In context contrasts, `new` refers to current detections. Earlier comparison columns are explicitly labeled `old` or `prior`.
- In `tables/selection.csv`, the within-operator rows come from `active`, `type` and `learned`. The plan-wide rows use the reference-plan Random draws and `pick_type` and `pick_learned`.

## Action selection

The interleaved comparison in `tables/selection.csv` uses GPT-5.4-mini and permits earlier repairs to affect later checks. The oracle analysis in `tables/fixed_summary.csv` holds GPT-5.4-mini detector outputs fixed. The [ranker training and replay guide](rankers/README.md) describes the separate GPT-5-mini measurements used for refitting. These three analyses use different execution settings.

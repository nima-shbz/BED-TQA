# Reading the results

[The results guide](../results/README.md) connects each experiment to its summaries and records. Files under `results/records/` are compressed CSVs with anonymous identifiers. An identifier is meaningful within its experiment.

## Main comparison

Each mixed-error case identifies one question and corruption seed. There are 1,572 cases from 249 physical sources across BIRD, MMQA, SQuALL and WikiSQL. Each case has 68 combinations of policy, setting and budget. Only compare policies on the same sample and plan setting.

| Key in `mixed.csv.gz` | Interpretation |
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
- In [Table 4](../results/rq2/table4.csv), the within-operator rows come from `active`, `type` and `learned`. The plan-wide rows use the reference-plan Random draws and `pick_type` and `pick_learned`.

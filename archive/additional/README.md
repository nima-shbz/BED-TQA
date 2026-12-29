# BED-TQA supplementary results

This folder preserves results from two revisions of the ACL appendix. The following five entries use the table numbers from the longer version. The original table cells and experimental descriptions are in [table_sources.tex](table_sources.tex), a set of LaTeX excerpts that uses the paper’s macros.

| Earlier location | Results | Settings |
| --- | --- | --- |
| A.7, Table 7 | [Mixed-suite populations](../../results/shared/mixed_population.csv) | Counts of question–seed instances by dataset across three seeds, including development exclusions and clean controls. |
| C.4, Table 17 | [Answer F1](single_answer_f1.csv) and [dataset breakdown](single_answer_f1_by_dataset.csv) | 6,134 corrupted single-error instances, reference plans, GPT-5.4-mini detectors, oracle repair and the default action budget. |
| D.2, Table 22, second panel | [GPT-5-mini token budgets](caps_legacy.csv) | 224 instances from 80 questions and 66 sources. Token caps include linking and detection. There is no additional action cap. |
| D.6, Table 25 | [Hybrid budget allocation](hybrid_budget_split.csv) | Five Offline shares with GPT-5-mini detectors. Each mixture covers 1,188 instances across MMQA, SQuALL and WikiSQL. |
| F.2, Table 31 | [Deployment decisions](deployment_summary.csv) and [policy costs](deployment_policies.csv) | Audit on 180 instances and evaluation on 720 instances from held-out sources. |

## Reading the results

Answer F1 and accuracy are fractions unless the column name specifies percentages or percentage points. The single-error means weight applicable datasets equally. The columns `lo` and `hi` give 95% source-cluster bootstrap intervals. The pooled rows and the individual error types overlap. Answer F1 measures agreement with the reference answer. The paper retains the separate cell detection F1 results.

In the GPT-5-mini token comparison, Batch repairs after detection. Hybrid first reserves the cost of linking, assigns 75% of the remaining tokens to Offline and the rest to Online, then runs Offline detection and repair before interleaved Online checks. Completed deterministic checks contribute to the action count. A model call requires enough remaining tokens for one token per input byte, 1,024 tokens of overhead and 2,048 response tokens. Only actual use is charged.

The Hybrid action-budget sweep varies the syntactic Offline share from 0 to 1 in increments of 0.25. The highest accuracy occurs at 0.75 for the syntactic-heavy mixture and 0.50 for the semantic-enriched mixture. [Dataset estimates and intervals](../historical/evidence/rq2/rq2_hybrid_split_by_dataset_v2.csv) report costs per question. The summary reports USD per 1,000 questions.

## Deployment study

The audit uses 30 sources per dataset and the test uses 120 different sources per dataset, each with one question and three corruption seeds. The rule chooses the least expensive policy whose audit accuracy meets the requested target, weighting WikiSQL and SQuALL equally. Offline cost is divided by the number of questions per source. Costs include schema linking where applicable.

The [operating points](deployment_operating_points.csv) and [decision grid](deployment_grid.csv) cover three relative budgets (0.5, 1, 2), three question counts (1, 4, 16) and 21 accuracy targets from 0 to 1. The 189 settings share observations. The rule abstains in 48 settings. In the other 141, it meets 116 targets at an average cost of $1.62 per 1,000 questions, 40.6% below always using Online. In 10 settings Online would have met the target the rule missed. No policy met the other 15 targets.

The same choices meet 141 targets on WikiSQL and 79 on SQuALL. A target met on average can still be missed on one dataset. The separate 12-source study of reuse has its own [decisions](deployment_reuse.csv) and [paired comparisons](deployment_reuse_paired.csv).

## Additional comparisons

The [original excerpts](additional_sources.tex) use the table numbering of the next revision, before removal of the Hybrid timing table. All four comparisons below use recorded results from the earlier detector experiments. The policy called Online in the original row-order and table-count files is labeled Batch here to match the revised manuscript.

| Earlier location | Results | Interpretation |
| --- | --- | --- |
| A.7 | [Answer row order](answer_row_order.csv) | On 18 question–seed instances with an outer ORDER BY and multiple reference rows, enforcing row order changed none of the 108 judgments. Each instance has two plan settings and three policies. Both scoring rules count duplicate rows. |
| B, Table 8 | [Hybrid timing and cost](hybrid_timing.csv) and [Offline cost](offline_cost.csv) | On 1,572 instances with generated plans, GPT-5-mini detectors, oracle repair and B = C, Hybrid achieved 38.9% accuracy with deferred repair and 39.0% with interleaved full-column checks. Restricting detection and repair to each operator’s input rows yielded 35.4%. |
| C.3 | [Execution feedback](feedback_priorities.csv) | With reference plans and fixed GPT-5-mini findings, updating SQL-based priorities after repairs improved accuracy by 0.11 percentage points on 1,572 instances at B = C. The 95% interval was [−0.11, 0.35]. |
| D.5 | [Query table counts](bird_query_tables.csv) and [unrelated tables](unrelated_tables.csv) | Only 9 of 372 BIRD instances referenced four tables. The controlled test kept the query fixed and increased the total number of tables. It measures the effect of unrelated tables on action selection. |

Hybrid runs syntactic checks first. In the interleaved variants, the Offline branch repairs flagged cells before the Online branch starts. The Online branch then repairs after each check. The means weight datasets equally. Column overlap counts distinct columns examined by both branches. Both Hybrid and Offline pay the same planning cost. Hybrid uses fewer detection tokens, but schema linking adds 815 tokens per question. Totals use unrounded means.

In the execution feedback test, both policies repair after every check. Once sets priorities from the initial execution. Updated revisits them after repairs. Priorities depend on empty joins or filters, empty groups and SQL NULLs in the first 256 result rows. The separate learned-policy comparison in the paper uses a different budget and sample.

The table-count study used the 370 instances with complete traces, spanning 181 questions and six BIRD sources. The collections contained 4, 8, 16 or 32 tables, with three insertion orders. The query, joins, relevant tables, corruption seed and original action budget stayed fixed. Offline accuracy fell from 44.7% to 40.8%, while Batch stayed at 74.9%. Detector tokens exclude planning and schema linking. The extra tables came from other database snapshots.

## Further analyses and prompt templates

See the [extended results](extended/README.md) for the full Hybrid comparisons, scope tests, execution feedback, figures and per-dataset tables. The [prompt archive](../../prompts/README.md) includes all seven numbered templates and the separate validation and screening calls.

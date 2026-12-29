# Results by research question

[Overview](../README.md) · [Check the numbers](../docs/REPRODUCIBILITY.md) · [Column definitions and policy names](../docs/RESULT_FORMATS.md)

Start with the [sample counts](shared/mixed_population.csv) and [main results](shared/main_summary.csv). For the headline comparison, use `dataset=Macro` and `budget=C`. The rows `offline`, `question_only` and `active` correspond to Offline, Question-only and Online. For generated plans use `gen_offline`, `gen_question_only` and `gen`. Accuracy uses 1,572 instances. Recall uses the 1,497 with corrupted cells in the answer-supporting scope.

## RQ1

**How does detection affect answer accuracy?** [Figure 2](figures/mixed_and_single.pdf) compares the three policies. [Figure 5](figures/repair_by_type.pdf) shows restoration by error type.

| Experiment | Summary and comparisons | Per-instance data |
| --- | --- | --- |
| Mixed errors and generated plans | [Policy means](shared/main_summary.csv) · [Paired differences](shared/paired.csv) | [Mixed](records/mixed.csv.gz) |
| Effect of interleaving | [Immediate vs. deferred repair](rq1/timing.csv) | [Mixed](records/mixed.csv.gz), `active` vs. `deferred` |
| Single errors | [6,134 corrupted instances](rq1/single_summary.csv) · [By dataset](rq1/single_error/datasets.csv) · [Intervals](rq1/single_error/means.csv) | [Single error](records/single_error.csv.gz) |
| LLM-based repair | [Answer accuracy and cost](rq1/practical_summary.csv) · [Restoration](rq1/repair_by_type.csv) | [Repair](records/practical_averaged.csv.gz) |
| Detector model | [Model comparison](rq1/detector_models.csv) | [Models](records/detector_models.csv.gz) |
| Detector stages | [Accuracy](rq1/detector_stages.csv) · [Confirmation](rq1/detector_confirmation.csv) | [Stages](records/detector_stages.csv.gz) |

## RQ2

**When do policies perform well?** [Figure 3](figures/sensitivity.pdf) varies the budget, context and data properties. [Table 4](rq2/table4.csv) compares six action orders under the same budget.

| Experiment | Summary and comparisons | Per-instance data |
| --- | --- | --- |
| Action budget | [Budget sweep](shared/main_summary.csv) · [Source counts for Figure 3a](rq2/figure3a_sources.csv) | [Mixed](records/mixed.csv.gz) |
| Token budget | [Completed actions and accuracy](rq2/caps_summary.csv) · [Paired results](rq2/caps_paired.csv) | Aggregate results only |
| Query context | [Four context levels](rq2/context/means.csv) · [Differences](rq2/context/contrasts.csv) | [Context](records/context.csv.gz) |
| Error density | [Estimates](rq2/density_summary.csv) · [Paired differences](rq2/density_paired.csv) | [Density](records/density.csv.gz) |
| Database width | [Estimates](rq2/width_summary.csv) · [Paired differences](rq2/width_paired.csv) | [Width](records/width.csv.gz) |
| Query scope | [Plotted values](shared/chart.csv), `panel=scope` | Aggregate results by group |
| Row count | [120 questions](rq2/row_count_summary.csv) · [Paired differences](rq2/row_count_paired.csv) | [Three sizes](records/row_count.csv.gz) |
| Interleaved action selection | [Table 4](rq2/table4.csv) · [Random comparisons](rq2/random_paired.csv) | [Mixed](records/mixed.csv.gz) · [Random draws](records/random_draws.csv.gz) |
| Fixed-output oracle | [Accuracy and cost](rq2/fixed_summary.csv) · [Role controls](rq2/role_controls.csv) | [Fixed actions](records/fixed.csv.gz) · [Roles](records/role.csv.gz) |

The [ranker tutorial](../scripts/action_selection/README.md) uses the recorded GPT-5-mini training and replay data. Table 4 and the fixed-output oracle use GPT-5.4-mini for detection. Table 4 allows earlier repairs to change later checks. The oracle comparison freezes the detector outputs before repair.

## RQ3

**When does reuse lower costs?** [Figure 4](figures/reuse.pdf) covers static sources. The update study uses a separate schedule for the same set of changes.

| Experiment | Summary and comparisons | Per-question data |
| --- | --- | --- |
| Cost without reuse | [Tokens and USD per 1,000 questions](shared/main_summary.csv) | [Mixed](records/mixed.csv.gz) |
| Repeated questions | [Costs by prefix length](rq3/reuse.csv) · [First cost crossover](rq3/crossovers.csv) | [Static workload](records/static_reuse.csv.gz) |
| Changing databases | [Means](rq3/dynamic/summary.csv) · [Paired comparisons](rq3/dynamic/paired.csv) · [Crossovers](rq3/dynamic/crossovers.csv) | [Update streams](rq3/dynamic/questions.csv) |

For updates, compare `schedule=paired` with `spread` at `dataset=all`. A paired schedule combines adjacent updates. A spread schedule applies them between successive questions. See [the workload definitions](../docs/RESULT_FORMATS.md) for aggregation and units.

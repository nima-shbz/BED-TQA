# Validation review: held-out policy choice and practical repair

## Scope and provenance

This package evaluates the two extensions requested after the main study. It is generated entirely from frozen outputs: no detector, policy, selector, prompt, threshold, benchmark entry, or repair decision is changed. The script performs no provider calls and does not edit the manuscript.

- **Held-out policy choice:** the selector is frozen before the sealed test is scored. Its inputs are normalized budget, workload reuse, and the requested quality threshold; dataset identity is not a feature. The test covers held-out physical sources from SQuALL and WikiSQL.
- **Practical repair:** 120 mixed-error conditions held out by physical source from repair calibration (30 per dataset; within each dataset, 15 dirty-answer-affected and 15 unaffected) are evaluated under all four policies at B=C and A=1. The original frozen detector outputs are retained, while oracle restoration is replaced by GPT-5 mini repair proposals accepted only at confidence at least 0.9. The 480 policy conditions contain 17,243 flagged cells.

## Executive assessment

The two extensions strengthen the paper, but they support narrower claims than a simple success/failure summary would suggest.

1. **The policy selector is empirically Pareto-valid but not a universal quality guarantee.** Every selected recommendation lies on the point-estimate held-out Pareto set. At dataset-macro operating points, 88.7% also meet the requested quality threshold. The 16 misses fall short by 2.26 percentage points on average and at most 6.67 points. Dataset-specific satisfaction is 100% on WikiSQL and 63.1% on SQuALL; SQuALL's 52 misses average 7.57 points and reach 22.5 points. The selector is therefore defensible as a conservative decision aid with abstention, not as a distribution-free guarantee.
2. **Imperfect repair preserves the cost advantage more clearly than the accuracy advantage.** Online and question-only remain substantially cheaper than offline in the paired macro analysis. Practical exact accuracy is 52.5% for online and hybrid, 51.7% for question-only, and 50.8% for offline, against a deliberately balanced 50% dirty baseline. These improvements are small; only the hybrid-minus-offline interval has a nonnegative lower endpoint, while the other accuracy contrasts cross zero.
3. **Repair quality is a genuine downstream bottleneck.** Oracle detection-plus-restoration reaches 75.0% for question-only and online, but practical repair reaches only 51.7% and 52.5%. The gap does not invalidate the original oracle-repair comparison; it shows that detection scope and repair reliability are separate system components.
4. **The policies expose different practical risks.** Online recovers the most initially wrong answers (10.0%) but preserves 95.0% of initially correct answers. Hybrid recovers 5.0%, preserves 100%, and has the best tuple F1 and applied-repair precision, but costs almost as much as offline.

## Held-out policy recommendation

| Evaluation population | Pareto hit | Quality met | Mean shortfall | Abstention |
| --- | --- | --- | --- | --- |
| Dataset-macro surface | 100.0% | 88.7% | 0.3% | 25.4% |
| SQuALL | 100.0% | 63.1% | 2.8% | 25.4% |
| WikiSQL | 100.0% | 100.0% | 0.0% | 25.4% |

The 189 selector decisions are nine budget--reuse operating points crossed with 21 quality thresholds, not independent experiments. Pareto hit, quality met, and mean shortfall are computed over 141 selected decisions; abstention is computed over all 189. The first row is the actual decision surface used by the selector: answer quality and cost are averaged across the two held-out datasets before Pareto and feasibility judgments are made. It must not be described as the arithmetic average of the two dataset-specific success rates. The per-dataset rows are a stress test of transfer. SQuALL failures emerge mainly for reuse 4 or 16 and for thresholds above 0.35; WikiSQL meets every selected threshold. All 48 dataset-macro abstentions are correctly infeasible on the sealed test, while six dataset-specific WikiSQL decisions would have had a qualifying policy. This is conservative rather than unsafe behavior.

[Held-out selector validation](../rq4/heldout_selector_summary_v1.csv)

### Safe claim

> A selector frozen on calibration regimes chose a held-out Pareto-optimal policy at every non-abstaining dataset-macro operating point and met the requested quality threshold in 88.7% of them. Dataset-specific analysis reveals weaker transfer to SQuALL at strict thresholds, so the framework should expose abstention and be recalibrated after material workload shift.

## Practical repair

| Policy | Dirty | Oracle repair of flags | Practical repair | Tuple F1 | Recover | Preserve | Cost/condition |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Offline | 50.0% | 56.7% | 50.8% | 59.7% | 1.7% | 100.0% | $0.0212 |
| Question-only | 50.0% | 75.0% | 51.7% | 59.4% | 5.0% | 98.3% | $0.0085 |
| Online | 50.0% | 75.0% | 52.5% | 60.3% | 10.0% | 95.0% | $0.0073 |
| Hybrid | 50.0% | 68.3% | 52.5% | 60.9% | 5.0% | 100.0% | $0.0209 |

“Recover” is the fraction of initially wrong answers made correct; “preserve” is the fraction of initially correct answers left correct. End-to-end cost at B=C, A=1 includes the frozen detection cost and the added repair-agent cost.

[Practical repair macro results](practical_repair_macro_v1.csv)

### Per-dataset exact accuracy

| Dataset | Offline | Question-only | Online | Hybrid |
| --- | --- | --- | --- | --- |
| MMQA | 50.0% | 50.0% | 50.0% | 50.0% |
| WikiSQL | 53.3% | 50.0% | 50.0% | 56.7% |
| SQuALL | 50.0% | 56.7% | 63.3% | 53.3% |
| BIRD | 50.0% | 50.0% | 46.7% | 50.0% |

[Practical repair by dataset](practical_repair_per_dataset_v1.csv)

The macro pattern is driven primarily by SQuALL, where online reaches 63.3% practical accuracy versus 50.0% offline while also costing less. Hybrid reaches 56.7% on WikiSQL. MMQA shows no exact-answer gain, and BIRD provides only five physical-source clusters, so its interval is necessarily weak. Dataset heterogeneity should remain visible in any manuscript presentation.

At this non-amortized operating point, repair cost also tracks submitted flag volume. Offline and Hybrid send 6,989 and 6,603 candidates to the repairer, versus 1,914 for Question-only and 1,737 for Online; 5,474 and 5,102 of the broader policies' flags are false positives.

### Repair behavior by error type

The following semantic results report exact restoration among cells that were both truly corrupted and flagged by the detector. They measure repairability conditional on detection, not end-to-end detection recall.

| Policy | Synonym recall (n) | Abbreviation recall (n) |
| --- | --- | --- |
| Offline | 5.1% (n=39) | 6.2% (n=32) |
| Question-only | 3.8% (n=79) | 20.0% (n=25) |
| Online | 24.5% (n=49) | 4.8% (n=21) |
| Hybrid | 9.6% (n=52) | 6.7% (n=30) |

[Practical repair by error type](practical_repair_error_type_v1.csv)

The full error-type table is in `practical_repair_error_type_v1.csv`. The variation confirms that a single aggregate repair rate hides important differences between structural and semantic corruption mechanisms.

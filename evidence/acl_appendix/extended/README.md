# Additional BED-TQA results and protocols

The table numbers below refer to the longer ACL appendix. The [original text and tables](sources.tex) preserve all of the reported comparisons and confidence intervals, the scope tests, benchmark record description and Hybrid configuration. The TeX excerpts use the paper's macros. See the [prompt archive](../../../prompts/acl/README.md) for the complete templates.

| Earlier location | Saved evidence |
| --- | --- |
| A.6, A.8 and B | [Operator tests, benchmark records and Hybrid policy](sources.tex) |
| C.3, Table 12 | [Feedback and error placement](execution_feedback.csv) |
| C.4, Tables 13 and 14 | [Accuracy](single_summary.csv), [paired contrasts](single_paired.csv) and [typed detection](single_detection.csv) |
| D.1, Table 16 | [Four levels of detector context](context.csv) |
| D.4 and D.5, Figures 5 and 6 | [Query scope](scope.pdf), [database width](width.pdf) and [plotted values with confidence bounds](scope_width.csv) |
| E.1, Table 21 | [Within-operator and plan-wide selection](selection.csv) |
| H, Table 28 | [Gemini minus GPT-5.4-mini by dataset](model_deltas.csv) and [aggregate results](sources.tex) |
| I, Table 30 | [LLM-based repair with reference and generated plans](repair.csv) |
| J, Table 32 | [Detector stages](detector_stages.csv) and [confirmation counts](detector_confirmation.csv) |

The four-policy comparisons use deferred repair for Hybrid. It allocates 75% of the action cap, rounded down, to Offline syntactic checks and the balance to plan-referenced synonym, abbreviation and embedded-value checks. It repairs after both branches finish. The earlier timing variants in the parent directory are distinct experiments.

The feedback experiment changes priorities after repairs. Both Once and Updated repair after each check. Its detection tokens exclude linking. The timing ablation in the paper holds operator order fixed.

Accuracy and detection scores are fractions unless marked as percentages. Columns ending in pp give percentage-point differences. In the plot data, active denotes interleaved Online. The horizontal coordinate is median column scope or the number of added columns. The single-error files use fixed for Batch. The original precision comparison pools flags over all four policies. The paper pools the three retained policies.

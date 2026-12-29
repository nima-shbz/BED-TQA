# Claim-to-evidence map

This file links the paper's research questions to immutable summary files in
this repository. Internal development experiment numbers are intentionally not
used: the research questions in the manuscript are the organizing structure.

## ACL supplementary results

The [additional appendix results](../evidence/acl_appendix/README.md) include mixed-suite counts, single-error answer F1, GPT-5-mini token budgets, the Hybrid allocation sweep and the held-out deployment study. The same folder includes row-order scoring, Hybrid timing and costs, execution feedback and the effect of unrelated tables. The entries below document the original experiments.

## RQ1 — policy performance

- Mixed-error answer accuracy and clean/oracle endpoints:
  `evidence/rq1/rq1_primary_by_dataset_v1.csv`.
- Answer F1, answer-supporting recall, typed F1, cost, and waste:
  `evidence/rq1/rq1_supporting_by_dataset_v1.csv`.
- Isolated-error results by dataset and error type:
  `evidence/rq1/rq1_single_error_by_dataset_type_v2.csv` and
  `evidence/rq1/rq1_single_error_macro_by_type_v2.csv`.
- Main figure: `artifacts/figures/rq1_core_evidence_compact_v1.pdf`.

## RQ2 — regime sensitivity

- Budget curves: `evidence/rq2/rq2_budget_by_dataset_v1.csv`.
- Fixed-scope context ladder: `evidence/rq2/rq2_context_by_dataset_v1.csv`.
- Error density, distractor-column width, error composition, and Hybrid split:
  the correspondingly named `evidence/rq2/rq2_*_v2.csv` files.
- Query footprint, database scale, role balance, and query complexity:
  the observational `evidence/rq2/rq2_*_v2.csv` files. These are descriptive or
  adjusted analyses, not randomized interventions.
- Main figure: `artifacts/figures/rq2_regime_summary_compact_v1.pdf`.

## RQ3 — cost and reuse

- One-question cost and waste:
  `evidence/rq3/rq3_default_cost_waste_v1.csv`.
- Nested source-reuse curves, crossovers, and Pareto sets:
  `evidence/rq3/reuse_operating_points_v1.csv`,
  `evidence/rq3/reuse_crossovers_v1.csv`, and
  `evidence/rq3/quality_cost_pareto_v1.csv`.
- Query-scope/reuse interaction:
  `evidence/rq3/rq3_scope_overlap_matched_summary_v1.csv` and related files.
- Main figure: `artifacts/figures/rq3_reuse_compact_v1.pdf`.

## RQ4 — deployment decision rule

- Frozen decision atlas and leave-one-dataset-out checks:
  `evidence/rq4/rq4_decision_atlas_v3.csv` and
  `evidence/rq4/rq4_lodo_pareto_v3.csv`.
- Source-disjoint audit/test evaluation:
  `evidence/rq4/heldout_selector_summary_v1.csv` and
  `evidence/rq4/heldout_selector_by_threshold_v1.csv`.
- Main table: `artifacts/tables/rq4_heldout_compact_v2.tex`.

## Appendix robustness

- Generated-plan robustness: `evidence/robustness/a1_plan_robustness_v2.json`
  and `a1_by_dataset_policy_v2.csv`.
- Detector-model robustness: `evidence/robustness/a2_model_robustness_v2.json`
  and `a2_by_dataset_policy_v2.csv`.
- Practical non-oracle repair:
  `evidence/robustness/practical_repair_macro_v1.csv` and its per-dataset,
  error-type, contrast, and uncertainty companions.

Run `python scripts/verify_claims.py` to check the headline values used in the
main text. Run `python scripts/regenerate_main_assets.py` to recreate the three
main figures and compact RQ4 table from these frozen summaries without network
access or provider calls.

The [additional evaluations](../evidence/acl_appendix/extended/README.md) cover Hybrid, execution feedback, scope validation, query scope, database width, detector stages, action selection and robustness by dataset. The [prompt archive](../prompts/acl/README.md) includes the benchmark and evaluation templates.

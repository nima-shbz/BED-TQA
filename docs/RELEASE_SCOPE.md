# Scope of the supplement

The [results guide](../results/README.md) identifies which experiments include per-instance outcomes.

| Available locally | What the files support |
| --- | --- |
| Numerical outcomes | Recompute policy means, action counts, costs and selected intervals from recorded evaluations. |
| Synthetic examples | Construct a benchmark, execute policies, apply oracle repairs and inspect detector inputs. |
| Training features, labels and split identifiers | Refit the rankers and replay the fixed GPT-5-mini actions. |
| Model settings and prompts | Inspect the inputs for generation, validation, planning, detection and repair. |

The offline checks use recorded correctness indicators. They do not rerun hosted models or reconstruct original databases. Original tables, validated semantic ledgers, provider logs and credentials are excluded. The [dataset guide](DATASETS.md) records available checksums and the limits on reconstructing normalized inputs. The [license notice](LICENSE_STATUS.md) covers the code.

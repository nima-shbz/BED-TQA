# Release scope

The main supplement covers the revised three-policy evaluation. The figure PDFs, numerical evidence, prompt templates and implementation can be inspected without paid inference. The [evidence map](CLAIM_EVIDENCE_MAP.md) lists the supporting files.

- **Executable locally.** Unit tests, synthetic benchmark construction and oracle repair, policy demonstrations, case-level result checks, selected uncertainty calculations, plot generation, ranker refitting and fixed-output replay.
- **Available as saved measurements.** Model outputs are summarized by anonymous correctness, usage and detection measures. Generated plans, token limits and LLM-based repair use the archived measurements for verification. The current verification scripts do not recreate all model traces or all bootstrap intervals.
- **External inputs.** Fresh full-scale runs need local datasets, validated semantic candidates and provider access. The [dataset notes](DATASETS.md) explain version and redistribution limits. Code licensing is described [separately](LICENSE_STATUS.md).
- **Prior work.** The [archive](historical/README.md) keeps earlier baselines and figures separate. [Extended comparisons](evidence/acl_appendix/README.md) preserve material removed from longer drafts.

This repository contains no manuscript build. The release checker is a safeguard against common identifiers. The hosting account, remote URL and commit history must be considered separately when providing anonymous access.

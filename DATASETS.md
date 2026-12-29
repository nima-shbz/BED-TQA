# Dataset acquisition and redistribution

The study constructs benchmark instances from MMQA short, WikiSQL, SQuALL,
and BIRD. BIRD contributes only the four structural error types. Spider,
MMQA long, and KaggleDBQA are not part of the final benchmark. Machine-readable
provenance, hashes, and exclusions are recorded in `configs/datasets.json`.

This repository does not redistribute upstream data or derived materialized
tables. Obtain each dataset from its official maintainers and comply with its
current license or terms of use before running the adapters.

Pinned sources are available for two datasets:

- WikiSQL: `https://github.com/salesforce/WikiSQL.git` at commit
  `cffb423077756d04c1bac5bcd45167c86903fbcb`; `data.tar.bz2` has SHA-256
  `755c728ab188e364575705c8641f3fafd86fb089cb8b08e8c03f01832aae0881`.
- SQuALL: `https://github.com/tzshi/squall.git` at commit
  `ee6dda91eacafd5ee800eb3fdc5d3a6575dc47e7`; `data/squall.json` has SHA-256
  `ceb244393916dc035a2f71a784c634d6a5fd4595b63e05d3b2fa58883af4f5cd`.

MMQA refers specifically to Jian Wu et al.'s ICLR 2025 multi-table,
multi-hop benchmark, not the earlier multimodal dataset with the same acronym.
The study used a 465-entry normalized short-table snapshot (SHA-256
`cd9045912c088dda7519f87db0f1dae6c0d134f60f0cb4fa7b58d350e7ee7f53`).
The BIRD normalized snapshot contains 400 entries (SHA-256
`a06198d87eb3477aca1ad02dcbc5cbf454952f40ee4f927ea49e11e902f1fece`).
The exact upstream release identifiers and full normalization recipes for
these two inherited snapshots were not preserved. A byte-identical rebuild of
those normalized inputs is therefore not claimed.

The code expects normalized entries with `id_`, `Question`, `SQL`, and a
`tables` container. See the root README and `source_adapters.py` for the exact
schema. Paths in configuration files are deliberately relative and contain no
machine-specific locations.

Before a public data release, review redistribution separately for every source
and preserve all required attribution and share-alike notices. A license for
this repository's original code would not relicense upstream or transformed
dataset content.

# Frozen result evidence

This directory contains the aggregate evidence used by the anonymous paper.
Files are grouped by the manuscript's research questions, with a separate
directory for appendix robustness checks. They preserve per-dataset results,
condition and cluster counts, and confidence bounds where available.

The release intentionally excludes provider credentials, raw provider
requests and responses, upstream dataset copies, and derived materialized
tables. The summaries are sufficient to verify headline numerical claims and
regenerate the main presentation assets. See `../CLAIM_EVIDENCE_MAP.md` for a
file-by-file map and `../README.md` for commands.

All released files are covered by `../../../SHA256SUMS`.

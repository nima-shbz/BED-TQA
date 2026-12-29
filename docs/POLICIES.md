# Detection policies

## Shared contract

A probe is one detector applied to one target column of one physical database.
All policies use the same seven-detector bank and the same total probe budget.
Inapplicable detector-column pairs do not consume budget. Columns longer than
200 rows are processed in independent chunks but remain one logical probe;
token and monetary cost sum over all resulting model calls.

The study default budget equals the number of columns in the physical database
associated with a question. Oracle repair restores each genuinely corrupted
cell flagged by any detector exactly once. Typed detection metrics still require
the predicted error type to be correct.

## Offline

Offline never receives the question, SQL, query plan, or query literals. It
ranks database columns from data-only anomaly evidence and spends the budget
over applicable detector-column pairs. Its output can be reused by every
question over the same physical database.

## Question-only

Question-only receives the natural-language question and schema-linking output,
but no SQL or query plan. It spends probes only on linked columns. Question
value mentions may be passed as evidence when the policy interface permits it.

## Online

Online uses the question, schema links and the plan. At each operator, the detector can inspect the full current column. A finding can trigger repair only on a row reaching that operator. For example, after a filter is repaired, more rows may contribute to an aggregate. Online recomputes those inputs before the next action. An empty input consumes no action. Unresolved SQL prefixes fall back to the current full column and the trace records the fallback.

The default `OnlinePolicy` in `tqa_experiments` returns the repaired state, probe records and events. The experiment runner wraps this execution in a `PolicyRun` for scoring. `mode="deferred"` retains the same eligibility rule and applies repairs at the end. `BatchPolicy` is the distinct fixed-order control.

To change the order, pass `priority_fn` to `OnlinePolicy.run`. It receives the proposed candidates and returns one numerical priority per candidate key, with smaller values first. By default priorities apply within an operator. With `plan_wide=True` the policy first reserves up to the budget across all initially eligible candidates, then executes them in operator order. A skipped check leaves its slot unused.

## Repeated questions and updates

Use `dynamic.run_stream` with a fresh `StatefulBank` for each independent stream. Supply clean tables, ordered queries, atomic corruption operations and one schema-link result per query. The three schedules are `spread`, `early` and `late`. Incremental Offline refreshes tables affected by updates. Online with reuse carries repairs forward and checks for identical source, table contents, column, detector and settings. Semantic checks additionally require the same context. A valid cache hit consumes one action and incurs no fresh detector tokens.

## Earlier variants

Hybrid is retained for [archived comparisons](../evidence/acl_appendix/extended/README.md). The default experiment runner compares Offline, Question-only and Online.

## Context boundary

Context is policy-specific, not a fixed property of a detector. Missing,
typographical, format/syntax, misfielded, and embedded-value prompts use column
or same-row evidence after a policy selects a probe. Synonym and abbreviation
prompts run in data-only mode unless the policy supplies a question mention or
linked plan literal as comparison evidence. Such an anchor is evidence, not an
automatic canonical value.

The implementation is centered in `policies.py`, `policy_types.py`,
`detector_bank.py`, `detector_agents.py`, and `plan_scope.py`.

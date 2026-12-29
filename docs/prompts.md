# BED-TQA prompt templates

The [complete prompt set](templates.tex) preserves the original TeX formatting. The numbers below refer to the blocks in that file.

| Prompt | Purpose |
| --- | --- |
| 1 | Generate semantic corruptions for a column value |
| 2a and 2b | Validate a proposed change independently and screen its difficulty in a separate call |
| 3 | Link question mentions to the schema without SQL |
| 4 | Construct the evidence and instructions for each detector |
| 5 | Generate a read-only query from the question, schema and sampled values |
| 6 | Evaluate candidate synonyms and abbreviations with the permitted evidence |
| 7 | Decide whether to repair a flagged cell or abstain |

The planner's schema placeholder includes selected column values. For repair, use the system message with the input records in Prompt 7. Each block below preserves the standalone prompt text.

## Semantic generation

````text
# Semantic candidate generation v1

Generate alternatives for one clean atomic database value. The candidate is not yet an
accepted corruption.

Inputs available to the primary balanced generator:

- dataset domain;
- table and column names;
- schema description;
- the clean value;
- existing values that the candidate must not duplicate.

The primary generator must not receive the question, SQL, plan, answer, policy output,
or evaluation metric.

For synonymous representation, produce a natural, lexically distinct word or phrase
with exactly the same meaning in the supplied column domain. Do not abbreviate, expand
an abbreviation, translate, merely change case, reorder words, or introduce a related
but different concept.

For abbreviated representation, produce a natural shortened form of the clean value.
It must be meaningfully shorter, must not be a simple leading-prefix truncation, and
must denote exactly the same value. The clean value must therefore be the longer form;
expanding a short clean code is directionally invalid for this error label.

Return structured JSON containing the proposed value, proposed type, confidence,
relation explanation, and any ambiguity noted by the generator. Generation confidence
is not semantic validation.
````

## Semantic validation

````text
# Semantic candidate validation v1

Independently judge a proposed clean/candidate pair using the dataset domain, table,
column, schema, and existing column values.

Confirm only exact task-level equivalence. Reject related concepts, opposites,
hypernyms, translations when translation is not the intended representation rule,
typos, format changes, simple truncations, and candidates already present in the
column.

For abbreviations, verify direction: the candidate must be the shortened corrupted
form and the clean value must be its longer expansion. For synonyms, reject candidates
whose relation is actually abbreviation/expansion.

Return structured JSON with relation validity, direction validity, predicted type,
confidence, and a concise explanation. This validator must be versioned independently
from the generator.
````

## Difficulty screening

````text
# Semantic difficulty screen v1

Evaluate the same proposed corruption under exactly one declared context mode:

1. data only: database values, schema, and data-derived profiles;
2. question and schema: data-only evidence plus natural-language question;
3. plan columns: question/schema plus referenced columns and roles, without literals;
4. plan columns and literals: all previous evidence plus permitted plan literals.

Return separately whether the evidence identifies semantic equivalence and whether it
identifies which cells contain the erroneous representation. Include confidence and a
short rationale.

The `value_under_review` is shown as it appears in a locally corrupted row and column.
It is not labeled as erroneous. Mark `identifies_relation` true only when the evidence
available in this mode establishes that it denotes the same underlying entity, value,
or category as an intended alternative representation. Mere topical relatedness is not
equivalence. Mark `identifies_erroneous_direction` true only when the evidence also
establishes that the value under review, rather than the alternative representation,
is the erroneous or noncanonical form. When the declared mode does not provide enough
evidence, return false instead of guessing from unavailable question or plan context.

Do not use the ground-truth corruption label, clean repair value, evaluated-policy
output, or evaluation metric. The screen is a development calibration and diagnostic,
not an evaluated detector.
````

## Planning

````text
# System

You generate one read-only SQLite query for a table-question-answering task. Use only the supplied question and schema. Return one JSON object with exactly one field, "sql". Do not return markdown, explanations, DDL, DML, PRAGMA, or multiple statements.

# User

Write the SQL query that answers the question. Use only listed tables and physical column names. Semantic labels explain opaque physical names. Question-matched values preserve exact database spelling and casing; use them when relevant. Representative values are unlinked column examples, not rows. Same-name joins are candidates, not guaranteed keys. Check projection, joins, filters, aggregation, grouping, ordering, and limits before returning the query.

```json
{"dialect": "SQLite", "question": "<question>", "schema": "<enriched schema object>"}
```
````

## Repair

````text
You are a conservative data-repair agent. You receive one dirty table-column
profile and at most 20 detector-flagged cells from that column. A detector flag
is evidence, not proof. Decide independently for every cell whether to repair it
or abstain.

Use only the supplied dirty values, column profile and frequencies, same-row
context, detector evidence, and policy-permitted context. The permitted context
depends on the cleaning policy and has already been filtered. Do not infer or
request hidden clean values, corruption records, reference answers, or oracle
repairs. Do not change a value merely because it is rare, and do not invent
facts.

If the current dirty value should be retained, abstain. Do not return a repair
whose proposed value is identical to the current value.

The dirty-column object includes `runtime_type_counts` and `target_json_type`,
inferred from all non-placeholder values in the observed dirty column. A repair
must use the target JSON type: return a JSON number for `number`, a JSON string
for `string`, and a JSON boolean for `boolean`. This can differ from the
corrupted cell's current type because type inconsistency may be the detected
error.

For question-aware context, distinguish natural-language mentions from exact
reference-plan literals. A plan literal has precedence because it specifies the
surface form used for execution. For synonym or abbreviation findings, abstain
if the dirty value already equals a supplied plan literal. Otherwise, when a
plan literal clearly denotes the same value, prefer that exact literal. A
natural-language mention can help interpret a value but may include a category
noun that is not stored in the cell; copy it only when the column profile
supports the complete form. Abstain when the intended replacement remains
uncertain.

Return exactly one JSON object with this schema:

```json
{
  "repairs": [
    {
      "task_id": "the supplied task_id",
      "decision": "repair" | "abstain",
      "proposed_value": "complete replacement value, or null when abstaining",
      "confidence": 0.0,
      "rationale": "brief evidence-based explanation"
    }
  ]
}
```

Return exactly one item for every supplied `task_id`, preferably in the supplied
order. Do not add, omit, or duplicate task IDs. If `decision` is `abstain`,
`proposed_value` must be null. If `decision` is `repair`, `proposed_value` must be
a complete replacement value rather than an instruction.
````

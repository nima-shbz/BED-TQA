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

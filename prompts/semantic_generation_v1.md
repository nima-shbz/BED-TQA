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

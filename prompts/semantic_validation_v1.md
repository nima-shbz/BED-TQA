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

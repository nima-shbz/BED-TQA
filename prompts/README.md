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

For the planner, use the [system and user messages](sql_planner.md) and replace the schema placeholder with the enriched schema. For repair, the [system message](llm_repair_system.md) accompanies the policy, column and cell records specified in Prompt 7. The examples describe the inputs without exposing table contents. The reference to the repair appendix in the original template refers to the section titled *Repair Robustness*.

The standalone templates cover [generation](semantic_generation_v1.md), [validation](semantic_validation_v1.md) and [difficulty screening](semantic_difficulty_screen_v1.md).

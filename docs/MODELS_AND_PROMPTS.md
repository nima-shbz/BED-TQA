# Models and prompts

| Component | Study setting |
| --- | --- |
| Primary detection | `gpt-5.4-mini-2026-03-17`, seed 42, reasoning disabled, temperature omitted, up to 2,048 completion tokens |
| Embeddings where required | `text-embedding-3-small` |
| Schema linking and plan generation | Recorded GPT-5-mini outputs reused across the comparisons |
| LLM-based repair | `gpt-5.4-mini-2026-03-17`, seed 42, low reasoning, up to 4,096 output tokens, confidence threshold 0.9 and one retry for invalid or missing decisions |
| Additional detector comparison | `gemini-3.8-flash` with the same reference plans and frozen links |
| Ranker training and offline replay | Recorded GPT-5-mini actions with one dataset held out at a time |

The [prompt archive](../prompts/acl/README.md) includes the templates, [planner messages](../prompts/acl/sql_planner.md) and [repair instructions](../prompts/acl/llm_repair_system.md). The question linker receives the schema and question. The planner also receives selected values. The main comparison uses reference plans and oracle repair. See [policy inputs](POLICIES.md).

The recorded detector configuration appears in [the study design](../configs/paper/study_design.json). The detector implementations and parsers live in `src/tqa_experiments/detector_agents.py`. The example runner defaults to lexical linking. If configured for live LLM linking, it uses its allowed chat model. That choice does not reconstruct the stored links.

The supplement excludes credentials, provider transcripts, model request caches and original table contents. The [reproduction guide](../REPRODUCIBILITY.md) describes the offline checks.

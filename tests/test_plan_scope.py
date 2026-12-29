from __future__ import annotations

from tqa_experiments.plan_scope import (
    LexicalSchemaLinker,
    LLMSchemaLinker,
    analyze_plan,
    analyze_reference_plan,
    analyze_reference_plan_v2,
)
from tqa_experiments.policy_types import ColumnRef, PlanRole, UsageRecord


def _entry() -> dict:
    return {
        "id_": "e",
        "Question": "Which customer named Alice has the highest total?",
        "SQL": (
            "SELECT c.name, SUM(o.amount) FROM customers AS c "
            "JOIN orders AS o ON c.id = o.customer_id "
            "WHERE c.name = 'Alice' GROUP BY c.name ORDER BY SUM(o.amount) DESC"
        ),
        "tables": {
            "table_names": ["customers", "orders"],
            "tables": [
                {
                    "table_columns": ["id", "name"],
                    "table_content": [[1, "Alice"], [2, "Bob"]],
                },
                {
                    "table_columns": ["customer_id", "amount"],
                    "table_content": [[1, 5], [1, 7], [2, 3]],
                },
            ],
        },
    }


def test_plan_analysis_extracts_roles_and_literals() -> None:
    analysis = analyze_reference_plan(_entry())
    assert PlanRole.JOIN in analysis.roles[ColumnRef("customers", "id")]
    assert PlanRole.JOIN in analysis.roles[ColumnRef("orders", "customer_id")]
    assert PlanRole.FILTER in analysis.roles[ColumnRef("customers", "name")]
    assert PlanRole.GROUP_AGGREGATE in analysis.roles[ColumnRef("orders", "amount")]
    assert analysis.literals[ColumnRef("customers", "name")] == ("Alice",)


def test_explicit_plan_analysis_does_not_read_reference_sql() -> None:
    entry = _entry()
    analysis = analyze_plan(entry, "SELECT amount FROM orders WHERE customer_id = 2")
    assert set(analysis.referenced_columns) == {
        ColumnRef("orders", "amount"),
        ColumnRef("orders", "customer_id"),
    }
    assert ColumnRef("customers", "name") not in analysis.referenced_columns


def test_v2_resolves_unqualified_columns_within_nested_select_scope() -> None:
    entry = {
        "SQL": (
            "SELECT language FROM set_translations WHERE id IN "
            "(SELECT id FROM sets WHERE name = 'Battlebond')"
        ),
        "tables": {
            "table_names": ["set_translations", "sets"],
            "tables": [
                {
                    "table_columns": ["id", "language"],
                    "table_content": [[1, "English"]],
                },
                {
                    "table_columns": ["id", "name"],
                    "table_content": [[1, "Battlebond"]],
                },
            ],
        },
    }

    legacy = analyze_reference_plan(entry)
    corrected = analyze_reference_plan_v2(entry)

    assert ColumnRef("set_translations", "id") not in legacy.referenced_columns
    assert ColumnRef("sets", "id") not in legacy.referenced_columns
    assert corrected.referenced_columns == {
        ColumnRef("set_translations", "language"),
        ColumnRef("set_translations", "id"),
        ColumnRef("sets", "id"),
        ColumnRef("sets", "name"),
    }
    assert corrected.literals[ColumnRef("sets", "name")] == ("Battlebond",)


def test_v2_resolves_scalar_subquery_order_and_outer_key() -> None:
    entry = {
        "SQL": (
            "SELECT Title FROM posts WHERE Id = "
            "(SELECT PostId FROM comments ORDER BY Score DESC LIMIT 1)"
        ),
        "tables": {
            "table_names": ["posts", "comments"],
            "tables": [
                {"table_columns": ["Id", "Title"], "table_content": [[1, "A"]]},
                {
                    "table_columns": ["PostId", "Score"],
                    "table_content": [[1, 10]],
                },
            ],
        },
    }

    corrected = analyze_reference_plan_v2(entry)

    assert corrected.referenced_columns == {
        ColumnRef("posts", "Id"),
        ColumnRef("posts", "Title"),
        ColumnRef("comments", "PostId"),
        ColumnRef("comments", "Score"),
    }


def test_lexical_schema_linker_uses_question_not_sql() -> None:
    entry = _entry()
    entry["SQL"] = "SELECT customer_id FROM orders"
    linked = LexicalSchemaLinker().link(entry["Question"], entry)
    assert ColumnRef("customers", "name") in linked.columns
    assert linked.value_mentions[ColumnRef("customers", "name")] == ("Alice",)


class _SchemaLinkGateway:
    def __init__(self, response: dict) -> None:
        self.response = response

    def complete_json(self, prompt, model, system, max_retries):
        return self.response, UsageRecord(calls=1)

    def embed(self, values, model):
        raise AssertionError("schema linking must not request embeddings")


def test_llm_schema_linker_treats_single_string_mention_as_one_value() -> None:
    gateway = _SchemaLinkGateway(
        {
            "links": [
                {
                    "table": "customers",
                    "column": "name",
                    "score": 0.95,
                    "question_value_mentions": "Alice",
                }
            ]
        }
    )

    linked = LLMSchemaLinker(gateway, "gpt-5-mini").link(_entry()["Question"], _entry())

    assert linked.value_mentions[ColumnRef("customers", "name")] == ("Alice",)


def test_llm_schema_linker_accepts_lists_and_rejects_invalid_mention_shapes() -> None:
    gateway = _SchemaLinkGateway(
        {
            "links": [
                {
                    "table": "customers",
                    "column": "name",
                    "score": 0.95,
                    "question_value_mentions": ["Alice", "not verbatim", 7],
                },
                {
                    "table": "orders",
                    "column": "amount",
                    "score": 0.8,
                    "question_value_mentions": {"value": "highest total"},
                },
            ]
        }
    )

    linked = LLMSchemaLinker(gateway, "gpt-5-mini").link(_entry()["Question"], _entry())

    assert linked.value_mentions[ColumnRef("customers", "name")] == ("Alice",)
    assert ColumnRef("orders", "amount") not in linked.value_mentions


def test_llm_schema_linker_rejects_whole_question_as_value_mention() -> None:
    question = _entry()["Question"]
    gateway = _SchemaLinkGateway(
        {
            "links": [
                {
                    "table": "customers",
                    "column": "name",
                    "score": 0.95,
                    "question_value_mentions": question,
                }
            ]
        }
    )

    linked = LLMSchemaLinker(gateway, "gpt-5-mini").link(question, _entry())

    assert ColumnRef("customers", "name") not in linked.value_mentions

"""Reproducible three-policy runner over a materialized benchmark."""

from __future__ import annotations

import argparse
import json
from collections.abc import Callable
from pathlib import Path
from typing import Any

from .conditions import FrozenBenchmark, FrozenCondition
from .detector_bank import DetectorBankConfig, InMemoryProbeCache, SharedDetectorBank
from .detector_support import LLMGateway
from .entries import cell_value, set_cell_value
from .llm_gateway import LiteLLMGateway, ProviderCallGuard
from .plan_scope import LexicalSchemaLinker, LLMSchemaLinker, analyze_reference_plan
from .policies import OfflinePolicy, OnlinePolicy, QuestionOnlyPolicy
from .policy_evaluation import evaluate_policy_run
from .taxonomy import CONTEXT_SENSITIVE_TYPES


def _load_json(path: str | Path) -> dict[str, Any]:
    with Path(path).open(encoding="utf-8") as handle:
        return json.load(handle)


def condition_features(condition: FrozenCondition) -> dict[str, Any]:
    """Precompute regime coordinates without using policy outputs."""

    analysis = analyze_reference_plan(condition.clean_entry)
    all_columns = sum(
        len(table["table_columns"]) for table in condition.clean_entry["tables"]["tables"]
    )
    error_counts: dict[str, int] = {}
    role_counts: dict[str, int] = {}
    semantic_count = 0
    for change in condition.changes:
        error_counts[change.error_type.value] = error_counts.get(change.error_type.value, 0) + 1
        role = change.dependency_role or "unknown"
        role_counts[role] = role_counts.get(role, 0) + 1
        semantic_count += change.error_type in CONTEXT_SENSITIVE_TYPES
    total_errors = len(condition.changes)
    return {
        "total_cells": condition.total_cells,
        "total_columns": all_columns,
        "query_footprint_columns": len(analysis.referenced_columns),
        "query_footprint_fraction": (
            len(analysis.referenced_columns) / all_columns if all_columns else 0.0
        ),
        "answer_scope_cells": len(condition.answer_scope),
        "answer_scope_fraction": (
            len(condition.answer_scope) / condition.total_cells if condition.total_cells else 0.0
        ),
        "error_count": total_errors,
        "error_density": total_errors / condition.total_cells if condition.total_cells else 0.0,
        "error_composition": dict(sorted(error_counts.items())),
        "semantic_representation_share": semantic_count / total_errors if total_errors else 0.0,
        "dependency_role_composition": dict(sorted(role_counts.items())),
        "role_concentration": max(role_counts.values()) / total_errors if total_errors else 0.0,
        "applicable_error_types": [value.value for value in condition.applicable_error_types],
    }


def run_condition(
    condition: FrozenCondition,
    *,
    budget: int,
    detector_config: DetectorBankConfig,
    gateway_factory: Callable[[], LLMGateway],
    schema_linker: str = "llm",
    online_include_literals: bool = True,
    seed: int = 42,
) -> list[dict[str, Any]]:
    """Run all policies independently so cache state cannot bias realized cost."""

    question = str(condition.dirty_entry.get("Question") or "")
    outputs = []
    for policy_name in ("offline", "question_only", "online"):
        gateway = gateway_factory()
        bank = SharedDetectorBank(detector_config, gateway=gateway, cache=InMemoryProbeCache())
        if policy_name == "offline":
            run = OfflinePolicy(bank, seed).run(
                condition.dirty_entry,
                entry_id=condition.entry_id,
                physical_source=condition.physical_source,
                budget=budget,
            )
        elif policy_name in ("question_only", "online"):
            linker = (
                LLMSchemaLinker(gateway, detector_config.model_name)
                if schema_linker == "llm"
                else LexicalSchemaLinker()
            )
            common = dict(
                entry_id=condition.entry_id,
                physical_source=condition.physical_source,
                question=question,
                budget=budget,
            )
            if policy_name == "question_only":
                run = QuestionOnlyPolicy(bank, linker, seed).run(condition.dirty_entry, **common)
            else:

                def oracle_repair(state, flags):
                    for cell in flags:
                        set_cell_value(state, cell, cell_value(condition.clean_entry, cell))

                run = OnlinePolicy(bank, seed, online_include_literals, linker).run(
                    condition.dirty_entry, repair=oracle_repair, **common
                )
        evaluation = evaluate_policy_run(condition, run)
        outputs.append(
            {
                "schema_version": 1,
                "suite_id": condition.suite_id,
                "suite_kind": condition.suite_kind,
                "dataset": condition.dataset,
                "benchmark_seed": condition.benchmark_seed,
                "entry_id": condition.entry_id,
                "physical_source": condition.physical_source,
                "scale": condition.scale,
                "condition_features": condition_features(condition),
                "policy": policy_name,
                "detector_model": detector_config.model_name,
                "schema_linker": schema_linker if policy_name != "offline" else None,
                "budget": budget,
                "run_metadata": dict(run.metadata),
                "evaluation": evaluation.as_dict(),
            }
        )
    return outputs


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Validate a BED-TQA benchmark or evaluate policies on a frozen suite.",
        epilog="Try bed-tqa --config examples/config.json --validate-only from the project root.",
    )
    parser.add_argument("--config", required=True, help="path to a JSON run configuration")
    parser.add_argument("--output", help="write policy results here (required for inference)")
    parser.add_argument(
        "--suite-id", action="append", default=[], help="select a case by ID, repeat to select more"
    )
    parser.add_argument("--limit", type=int, help="load only the first N selected cases")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument(
        "--allow-paid-api",
        action="store_true",
        help="allow hosted inference with the configured spending limits",
    )
    mode.add_argument(
        "--validate-only",
        action="store_true",
        help="validate selected cases locally without provider calls",
    )
    args = parser.parse_args()
    config = _load_json(args.config)
    benchmark = FrozenBenchmark(config["benchmark_root"])
    suite_kind = config.get("suite_kind", "mixed")
    suite_ids = args.suite_id or list(benchmark.suite_ids(suite_kind))
    if args.limit is not None:
        suite_ids = suite_ids[: args.limit]
    conditions = [benchmark.load(suite_id) for suite_id in suite_ids]
    if args.validate_only:
        print(json.dumps({"validated_conditions": len(conditions), **benchmark.counts()}))
        return
    if not args.allow_paid_api:
        raise SystemExit(
            "Refusing to execute detectors without --allow-paid-api. "
            "Use --validate-only for a zero-cost artifact check."
        )
    if not args.output:
        raise SystemExit("--output is required when executing detectors")
    detector = config["detector"]
    detector_config = DetectorBankConfig(
        model_name=str(detector["model_name"]),
        max_preview_rows=int(detector["max_preview_rows"]),
        max_rows_per_chunk=int(detector["max_rows_per_chunk"]),
        misfielded_llm=bool(detector["misfielded_llm"]),
        prompt_version=str(detector["prompt_version"]),
    )
    guard_config = config.get("provider_guard")
    if not isinstance(guard_config, dict):
        raise SystemExit(
            "Paid execution requires a provider_guard block with explicit model, call, "
            "and reserved-cost ceilings. See examples/config.json."
        )
    guard = ProviderCallGuard(
        allowed_chat_model=str(guard_config["allowed_chat_model"]),
        allowed_embedding_model=str(guard_config["allowed_embedding_model"]),
        chat_input_usd_per_million=float(guard_config["chat_input_usd_per_million"]),
        chat_output_usd_per_million=float(guard_config["chat_output_usd_per_million"]),
        embedding_input_usd_per_million=float(guard_config["embedding_input_usd_per_million"]),
        maximum_provider_calls=int(guard_config["maximum_provider_calls"]),
        maximum_reserved_cost_usd=float(guard_config["maximum_reserved_cost_usd"]),
        checkpoint_path=guard_config.get("checkpoint_path"),
    )
    if guard.allowed_chat_model != detector_config.model_name:
        raise SystemExit("provider_guard.allowed_chat_model must match detector.model_name exactly")

    gateway_factory: Callable[[], LLMGateway] = lambda: LiteLLMGateway(
        temperature=float(config["generation"]["temperature"]),
        seed=int(config["generation"]["seed"]),
        max_completion_tokens=int(config["generation"].get("max_completion_tokens", 2048)),
        reasoning_effort=config["generation"].get("reasoning_effort", "none"),
        guard=guard,
    )
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", encoding="utf-8") as handle:
        for condition in conditions:
            for budget in config["budgets"]:
                for row in run_condition(
                    condition,
                    budget=(
                        sum(
                            len(table["table_columns"])
                            for table in condition.dirty_entry["tables"]["tables"]
                        )
                        if budget == "C"
                        else int(budget)
                    ),
                    detector_config=detector_config,
                    gateway_factory=gateway_factory,
                    schema_linker=str(config["question_only_schema_linker"]),
                    online_include_literals=bool(config["online_include_literals"]),
                    seed=int(config["allocation_seed"]),
                ):
                    handle.write(json.dumps(row, ensure_ascii=False, default=str) + "\n")
    print(json.dumps({"output": str(output), "provider_guard": guard.as_dict()}, indent=2))


if __name__ == "__main__":
    main()

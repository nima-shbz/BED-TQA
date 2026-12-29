"""Independent semantic validation request construction and direct execution."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from collections.abc import Mapping
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

from .semantic_batch import _request_json, _response_output_text, write_jsonl
from .semantic_costs import response_cost

VALIDATION_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "relation_valid": {"type": "boolean"},
        "direction_valid": {"type": "boolean"},
        "predicted_type": {
            "type": "string",
            "enum": [
                "synonymous_representation",
                "abbreviated_representation",
                "invalid_or_other",
            ],
        },
        "confidence": {"type": "number", "minimum": 0, "maximum": 1},
        "explanation": {"type": "string"},
    },
    "required": [
        "relation_valid",
        "direction_valid",
        "predicted_type",
        "confidence",
        "explanation",
    ],
    "additionalProperties": False,
}


ALLOWED_VALIDATOR_KEYS = {
    "dataset_domain",
    "table_name",
    "column_name",
    "schema_description",
    "clean_value",
    "candidate_value",
    "existing_column_values",
    "requested_error_type",
}


def build_validation_requests(
    config: Mapping[str, Any],
    candidates: list[Mapping[str, Any]],
    generation_requests: list[Mapping[str, Any]],
    prompt: str,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    generation_payloads = {
        str(request["custom_id"]): json.loads(request["body"]["input"][1]["content"])
        for request in generation_requests
    }
    validation = config["semantic_validation"]
    requests: list[dict[str, Any]] = []
    audit: list[dict[str, Any]] = []
    accepted = [row for row in candidates if row["mechanically_accepted"]]
    for row in sorted(accepted, key=lambda value: str(value["candidate_id"])):
        source = generation_payloads[str(row["generator_custom_id"])]
        payload = {
            "dataset_domain": source["dataset_domain"],
            "table_name": source["table_name"],
            "column_name": source["column_name"],
            "schema_description": source["schema_description"],
            "clean_value": row["clean_value"],
            "candidate_value": row["candidate_value"],
            "existing_column_values": source["existing_column_values"],
            "requested_error_type": row["error_type"],
        }
        if set(payload) != ALLOWED_VALIDATOR_KEYS:
            raise AssertionError("validator input boundary changed")
        candidate_id = str(row["candidate_id"])
        requests.append(
            {
                "custom_id": candidate_id,
                "method": "POST",
                "url": "/v1/responses",
                "body": {
                    "model": validation["model"],
                    "reasoning": {"effort": validation["reasoning_effort"]},
                    "input": [
                        {"role": "system", "content": prompt},
                        {
                            "role": "user",
                            "content": json.dumps(payload, ensure_ascii=False, sort_keys=True),
                        },
                    ],
                    "max_output_tokens": int(validation["max_output_tokens"]),
                    "store": False,
                    "text": {
                        "format": {
                            "type": "json_schema",
                            "name": "semantic_validation_v1",
                            "strict": True,
                            "schema": VALIDATION_SCHEMA,
                        }
                    },
                },
            }
        )
        audit.append(dict(row))
    return requests, audit


def prepare_validation(
    config_path: Path,
    candidates_path: Path,
    generation_requests_path: Path,
    output_dir: Path,
) -> dict[str, Any]:
    config = json.loads(config_path.read_text())
    candidates = [json.loads(line) for line in candidates_path.read_text().splitlines() if line]
    generation_requests = [
        json.loads(line) for line in generation_requests_path.read_text().splitlines() if line
    ]
    prompt = (config_path.parents[2] / config["semantic_validation"]["prompt"]).read_text()
    requests, audit = build_validation_requests(
        config, candidates, generation_requests, prompt
    )
    request_path = output_dir / "validation_requests.jsonl"
    audit_path = output_dir / "validation_request_audit.jsonl"
    request_sha = write_jsonl(request_path, requests)
    audit_sha = write_jsonl(audit_path, audit)
    validation = config["semantic_validation"]
    maximum_cost = len(requests) * (
        int(validation["max_input_tokens"])
        * float(validation["input_usd_per_million_tokens"])
        * max(float(validation.get("cache_write_input_multiplier", 1.0)), 1.0)
        + int(validation["max_output_tokens"])
        * float(validation["output_usd_per_million_tokens"])
    ) / 1_000_000
    cap = float(config["execution"]["direct_validation_cost_cap_usd"])
    if maximum_cost > cap:
        raise ValueError(
            f"validation maximum ${maximum_cost:.4f} exceeds stage cap ${cap:.4f}"
        )
    manifest = {
        "schema_version": 1,
        "status": "prepared_direct_validation",
        "requests": len(requests),
        "request_path": str(request_path),
        "request_sha256": request_sha,
        "audit_path": str(audit_path),
        "audit_sha256": audit_sha,
        "model": validation["model"],
        "generator_fields_withheld": [
            "generator_confidence",
            "generator_relation_explanation",
            "generator_ambiguity",
        ],
        "maximum_direct_cost_usd": maximum_cost,
        "stage_cap_usd": cap,
    }
    (output_dir / "validation_preparation.json").write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n"
    )
    return manifest


def _validation_cost(response: Mapping[str, Any], config: Mapping[str, Any]) -> float:
    return response_cost(response, config)


def _execute(request: Mapping[str, Any], validation: Mapping[str, Any]) -> dict[str, Any]:
    custom_id = str(request["custom_id"])
    response: dict[str, Any] | None = None
    try:
        response = _request_json(
            "POST", "/responses", body=request["body"], timeout_seconds=180
        )
        if response.get("status") != "completed":
            raise ValueError(
                f"response status is {response.get('status')!r}: "
                f"{response.get('incomplete_details') or response.get('error')}"
            )
        parsed = json.loads(_response_output_text(response))
        if set(parsed) != set(VALIDATION_SCHEMA["required"]):
            raise ValueError("validation response fields differ from frozen schema")
        return {
            "custom_id": custom_id,
            "status": "completed",
            "model": response.get("model"),
            "response_id": response.get("id"),
            "store": response.get("store"),
            "usage": response.get("usage"),
            "conservative_cost_usd": _validation_cost(response, validation),
            "parsed": parsed,
        }
    except Exception as error:  # noqa: BLE001 - retain per-request failure evidence
        result = {
            "custom_id": custom_id,
            "status": "error",
            "error_type": type(error).__name__,
            "error": str(error)[:4000],
        }
        if response is not None:
            result.update(
                {
                    "model": response.get("model"),
                    "response_id": response.get("id"),
                    "store": response.get("store"),
                    "usage": response.get("usage"),
                    "conservative_cost_usd": _validation_cost(response, validation),
                }
            )
        return result


def _audit_execution_requests(
    requests: list[Mapping[str, Any]], expected_count: int, expected_model: str
) -> None:
    if len(requests) != expected_count:
        raise ValueError("validation request count differs from approved artifact")
    identifiers = [str(row["custom_id"]) for row in requests]
    if len(identifiers) != len(set(identifiers)):
        raise ValueError("validation request IDs must be unique")
    for row in requests:
        if row["method"] != "POST" or row["url"] != "/v1/responses":
            raise ValueError("validation endpoint or method changed")
        body = row["body"]
        if body["model"] != expected_model or body.get("store") is not False:
            raise ValueError("validation model or storage policy changed")
        user_messages = [
            message for message in body["input"] if message.get("role") == "user"
        ]
        if len(user_messages) != 1:
            raise ValueError("validation request must contain one user payload")
        payload = json.loads(user_messages[0]["content"])
        if set(payload) != ALLOWED_VALIDATOR_KEYS:
            raise ValueError("validation request crossed its information boundary")


def run_validation(
    config_path: Path,
    requests_path: Path,
    output_path: Path,
    generation_summary_path: Path,
    *,
    limit: int | None = None,
    concurrency: int = 1,
) -> dict[str, Any]:
    config = json.loads(config_path.read_text())
    validation = config["semantic_validation"]
    execution = config["execution"]
    if config.get("status") != "user_approved_capped_validation":
        raise ValueError("configuration does not record approval for validation")
    if execution.get("active_transport") != "direct_responses" or execution.get("batch"):
        raise ValueError("configuration does not authorize direct Responses transport")
    if not execution.get("submission_enabled") or not execution.get("api_calls_enabled"):
        raise ValueError("configuration does not authorize validation submission")
    if not execution.get("semantic_validation_authorized"):
        raise ValueError("configuration does not authorize semantic validation")
    if execution.get("difficulty_screening_authorized"):
        raise ValueError("validation execution must not authorize difficulty screening")
    if not execution.get("user_spend_approval_recorded_at"):
        raise ValueError("configuration does not record when user approval was received")

    root = next(
        (
            parent
            for parent in (config_path.resolve().parent, *config_path.resolve().parents)
            if (parent / "pyproject.toml").is_file()
        ),
        None,
    )
    if root is None:
        raise ValueError("could not locate project root from validation config")
    request_artifact = config.get("request_artifact")
    if not isinstance(request_artifact, Mapping):
        raise TypeError("approved execution requires a pinned validation artifact")
    approved_request_path = (root / str(request_artifact["path"])).resolve()
    if requests_path.resolve() != approved_request_path:
        raise ValueError("requested input path differs from the approved artifact path")
    expected_request_sha = str(request_artifact["sha256"])
    if hashlib.sha256(requests_path.read_bytes()).hexdigest() != expected_request_sha:
        raise ValueError("validation request file differs from approved artifact")
    preflight = json.loads(
        (root / str(request_artifact["preflight_manifest"])).read_text()
    )
    if (
        preflight.get("status") != "validation_requests_frozen_not_submitted"
        or preflight.get("request_sha256") != expected_request_sha
        or int(preflight.get("api_calls", -1)) != 0
    ):
        raise ValueError("validation artifact does not match its frozen preflight")

    generation_artifact = config.get("generation_summary_artifact")
    if not isinstance(generation_artifact, Mapping):
        raise TypeError("approved execution requires a pinned generation summary")
    approved_generation_path = (root / str(generation_artifact["path"])).resolve()
    if generation_summary_path.resolve() != approved_generation_path:
        raise ValueError("generation summary differs from the approved path")
    if (
        hashlib.sha256(generation_summary_path.read_bytes()).hexdigest()
        != generation_artifact["sha256"]
    ):
        raise ValueError("generation summary differs from the approved artifact")
    generation_spend = float(
        json.loads(generation_summary_path.read_text())["conservative_generation_cost_usd"]
    )
    stage_cap = float(execution["direct_validation_cost_cap_usd"])
    hard_cap = float(execution["hard_cost_cap_usd"])
    user_approval = float(execution.get("user_spend_approval_usd", 0))
    if stage_cap <= 0 or stage_cap > hard_cap or hard_cap > user_approval:
        raise ValueError("validation cap must be positive and within user approval")
    requests = [json.loads(line) for line in requests_path.read_text().splitlines() if line]
    _audit_execution_requests(
        requests,
        int(request_artifact["requests"]),
        str(validation["model"]),
    )
    existing = [
        json.loads(line) for line in output_path.read_text().splitlines() if line
    ] if output_path.exists() else []
    latest = {str(row["custom_id"]): row for row in existing}
    completed = {
        key for key, row in latest.items() if row.get("status") == "completed"
    }
    spent = sum(float(row.get("conservative_cost_usd", 0)) for row in existing)
    maximum_request_cost = (
        int(validation["max_input_tokens"])
        * float(validation["input_usd_per_million_tokens"])
        * max(float(validation.get("cache_write_input_multiplier", 1.0)), 1.0)
        + int(validation["max_output_tokens"])
        * float(validation["output_usd_per_million_tokens"])
    ) / 1_000_000
    pending = [row for row in requests if str(row["custom_id"]) not in completed]
    if limit is not None:
        pending = pending[:limit]
    if concurrency <= 0:
        raise ValueError("concurrency must be positive")
    affordable = max(
        math.floor((stage_cap - spent + 1e-12) / maximum_request_cost),
        0,
    )
    pending = pending[:affordable]
    output_path.parent.mkdir(parents=True, exist_ok=True)
    attempted = 0
    newly_completed = 0
    with output_path.open("a") as sink, ThreadPoolExecutor(max_workers=concurrency) as pool:
        futures = {
            pool.submit(_execute, request, validation): request for request in pending
        }
        for future in as_completed(futures):
            result = future.result()
            attempted += 1
            spent += float(result.get("conservative_cost_usd", 0))
            if result["status"] == "completed":
                newly_completed += 1
            sink.write(json.dumps(result, ensure_ascii=False, separators=(",", ":")) + "\n")
            sink.flush()
            if attempted % 10 == 0 or result["status"] == "error":
                print(
                    json.dumps(
                        {
                            "attempted_this_run": attempted,
                            "completed_this_run": newly_completed,
                            "validation_spend_usd": round(spent, 6),
                            "cumulative_spend_usd": round(generation_spend + spent, 6),
                            "last_status": result["status"],
                        }
                    ),
                    flush=True,
                )
    return {
        "status": "completed" if len(completed) + newly_completed == len(requests) else "partial",
        "requests_total": len(requests),
        "completed_before_run": len(completed),
        "completed_this_run": newly_completed,
        "completed_total": len(completed) + newly_completed,
        "validation_spend_usd": spent,
        "generation_spend_usd": generation_spend,
        "cumulative_spend_usd": generation_spend + spent,
        "hard_cap_usd": hard_cap,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    subparsers = parser.add_subparsers(dest="command", required=True)
    prepare_parser = subparsers.add_parser("prepare")
    prepare_parser.add_argument("--config", type=Path, required=True)
    prepare_parser.add_argument("--candidates", type=Path, required=True)
    prepare_parser.add_argument("--generation-requests", type=Path, required=True)
    prepare_parser.add_argument("--output-dir", type=Path, required=True)
    run_parser = subparsers.add_parser("run")
    run_parser.add_argument("--config", type=Path, required=True)
    run_parser.add_argument("--requests", type=Path, required=True)
    run_parser.add_argument("--output", type=Path, required=True)
    run_parser.add_argument("--generation-summary", type=Path, required=True)
    run_parser.add_argument("--limit", type=int)
    run_parser.add_argument("--concurrency", type=int, default=1)
    arguments = parser.parse_args()
    if arguments.command == "prepare":
        result = prepare_validation(
            arguments.config,
            arguments.candidates,
            arguments.generation_requests,
            arguments.output_dir,
        )
    else:
        result = run_validation(
            arguments.config,
            arguments.requests,
            arguments.output,
            arguments.generation_summary,
            limit=arguments.limit,
            concurrency=arguments.concurrency,
        )
    print(json.dumps(result, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()

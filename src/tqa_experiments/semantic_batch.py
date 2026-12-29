"""Build, audit, submit, and inspect semantic-calibration Batch API jobs."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import mimetypes
import os
import secrets
import time
import urllib.error
import urllib.request
from collections import Counter
from collections.abc import Iterable, Mapping
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

from .entries import entry_id, iter_tables
from .semantic_calibration import estimate_calibration
from .semantic_costs import response_cost

API_ROOT = "https://api.openai.com/v1"
ALLOWED_GENERATOR_INPUT_KEYS = {
    "dataset_domain",
    "table_name",
    "column_name",
    "schema_description",
    "clean_value",
    "existing_column_values",
    "requested_error_type",
    "requested_variant_count",
}
FORBIDDEN_GENERATOR_KEYS = {
    "question",
    "sql",
    "plan",
    "answer",
    "scope",
    "role",
    "policy_output",
    "evaluation_metric",
}


GENERATION_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "candidates": {
            "type": "array",
            "minItems": 3,
            "maxItems": 3,
            "items": {
                "type": "object",
                "properties": {
                    "candidate_value": {"type": "string"},
                    "proposed_type": {
                        "type": "string",
                        "enum": [
                            "synonymous_representation",
                            "abbreviated_representation",
                        ],
                    },
                    "confidence": {"type": "number", "minimum": 0, "maximum": 1},
                    "relation_explanation": {"type": "string"},
                    "ambiguity": {"type": "string"},
                },
                "required": [
                    "candidate_value",
                    "proposed_type",
                    "confidence",
                    "relation_explanation",
                    "ambiguity",
                ],
                "additionalProperties": False,
            },
        }
    },
    "required": ["candidates"],
    "additionalProperties": False,
}


def _load_entries(path: Path) -> dict[str, dict[str, Any]]:
    rows = json.loads(path.read_text())
    return {entry_id(row): row for row in rows}


def _relevant_table(entry: Mapping[str, Any], table_name: str) -> dict[str, Any]:
    for current_name, table in iter_tables(dict(entry)):
        if current_name == table_name:
            return table
    raise KeyError(f"table {table_name!r} not found")


def _stable_distinct_values(values: Iterable[Any], clean_value: str) -> list[str]:
    serialized = [str(value).strip()[:120] for value in values if str(value).strip()]
    counts = Counter(serialized)
    clean_normalized = " ".join(clean_value.strip().casefold().split())
    candidates = [
        value for value in counts if " ".join(value.casefold().split()) != clean_normalized
    ]
    frequent = sorted(candidates, key=lambda value: (-counts[value], value.casefold()))[:20]
    remaining = [value for value in candidates if value not in set(frequent)]
    sampled = sorted(
        remaining,
        key=lambda value: hashlib.sha256(value.encode()).digest(),
    )[:20]
    return frequent + sampled


def generator_input(
    selected: Mapping[str, Any],
    entry: Mapping[str, Any],
    variants_per_cell: int,
) -> dict[str, Any]:
    table = _relevant_table(entry, str(selected["table"]))
    columns = [str(column) for column in table["table_columns"]]
    column_name = str(selected["column"])
    column_index = columns.index(column_name)
    column_values = [row[column_index] for row in table["table_content"]]
    schema_description = {
        "relevant_table_columns": columns,
        "other_table_names": [
            name for name, _table in iter_tables(dict(entry)) if name != selected["table"]
        ],
        "profiled_structural_type": selected["structural_type"],
        "profiled_semantic_type": selected["semantic_type"],
    }
    payload = {
        "dataset_domain": selected["dataset"],
        "table_name": selected["table"],
        "column_name": column_name,
        "schema_description": schema_description,
        "clean_value": selected["clean_value"],
        "existing_column_values": _stable_distinct_values(
            column_values, str(selected["clean_value"])
        ),
        "requested_error_type": selected["error_type"],
        "requested_variant_count": variants_per_cell,
    }
    audit_generator_input(payload)
    return payload


def audit_generator_input(payload: Mapping[str, Any]) -> None:
    keys = set(payload)
    if keys != ALLOWED_GENERATOR_INPUT_KEYS:
        raise ValueError(f"generator payload keys differ from allowed boundary: {sorted(keys)}")
    forbidden = keys & FORBIDDEN_GENERATOR_KEYS
    if forbidden:
        raise ValueError(f"forbidden generator fields present: {sorted(forbidden)}")


def build_generation_requests(
    config: Mapping[str, Any],
    sample: Mapping[str, Any],
    system_prompt: str,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    generation = config["generation"]
    model = str(generation["model"])
    variants_per_cell = int(generation["variants_per_cell"])
    root = Path.cwd()
    entries_by_source: dict[str, dict[str, dict[str, Any]]] = {}
    requests: list[dict[str, Any]] = []
    audit_rows: list[dict[str, Any]] = []
    for index, selected in enumerate(sample["selected_cells"]):
        source_path = str(selected["source_path"])
        if source_path not in entries_by_source:
            entries_by_source[source_path] = _load_entries(root / source_path)
        entry = entries_by_source[source_path][str(selected["entry_id"])]
        payload = generator_input(selected, entry, variants_per_cell)
        custom_id = f"semgen-v1-{index:04d}"
        request = {
            "custom_id": custom_id,
            "method": "POST",
            "url": "/v1/responses",
            "body": {
                "model": model,
                "reasoning": {"effort": generation["reasoning_effort"]},
                "input": [
                    {"role": "system", "content": system_prompt},
                    {
                        "role": "user",
                        "content": json.dumps(payload, ensure_ascii=False, sort_keys=True),
                    },
                ],
                "max_output_tokens": int(generation["max_output_tokens"]),
                "text": {
                    "format": {
                        "type": "json_schema",
                        "name": "semantic_candidates_v1",
                        "strict": True,
                        "schema": GENERATION_SCHEMA,
                    }
                },
            },
        }
        requests.append(request)
        audit_rows.append(
            {
                "custom_id": custom_id,
                "source_path": source_path,
                "dataset": selected["dataset"],
                "partition": selected["partition"],
                "entry_id": selected["entry_id"],
                "table": selected["table"],
                "column": selected["column"],
                "row": selected["row"],
                "error_type": selected["error_type"],
                "scope": selected["scope"],
                "role": selected["role"],
                "clean_value": selected["clean_value"],
            }
        )
    return requests, audit_rows


def build_generation_requests_from_materialized(
    config: Mapping[str, Any],
    materialized: Mapping[str, Any],
    system_prompt: str,
    *,
    custom_id_prefix: str = "semwave-v2",
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Build generation requests from an already audited, materialized cell manifest."""
    if materialized.get("status") != "materialized_clean_value_diversity_passed":
        raise ValueError("materialized semantic candidates have not passed diversity checks")
    if int(materialized.get("api_calls", -1)) != 0:
        raise ValueError("materialized manifest must record zero API calls")

    generation = config["generation"]
    model = str(generation["model"])
    requests: list[dict[str, Any]] = []
    audit_rows: list[dict[str, Any]] = []
    rows = materialized.get("materialized_candidates")
    if not isinstance(rows, list):
        raise TypeError("materialized_candidates must be a list")

    for index, selected in enumerate(rows):
        payload = selected.get("generator_input")
        if not isinstance(payload, Mapping):
            raise TypeError("each materialized candidate must contain generator_input")
        audit_generator_input(payload)
        custom_id = f"{custom_id_prefix}-{index:04d}"
        requests.append(
            {
                "custom_id": custom_id,
                "method": "POST",
                "url": "/v1/responses",
                "body": {
                    "model": model,
                    "reasoning": {"effort": generation["reasoning_effort"]},
                    "input": [
                        {"role": "system", "content": system_prompt},
                        {
                            "role": "user",
                            "content": json.dumps(payload, ensure_ascii=False, sort_keys=True),
                        },
                    ],
                    "max_output_tokens": int(generation["max_output_tokens"]),
                    "text": {
                        "format": {
                            "type": "json_schema",
                            "name": "semantic_candidates_v1",
                            "strict": True,
                            "schema": GENERATION_SCHEMA,
                        }
                    },
                },
            }
        )
        audit_rows.append(
            {
                "custom_id": custom_id,
                "candidate_id": selected["candidate_id"],
                "dataset": selected["dataset"],
                "entry_id": selected["entry_id"],
                "table": selected["affected_cells"][0]["table"],
                "column": selected["affected_cells"][0]["column"],
                "row": selected["affected_cells"][0]["row"],
                "error_type": selected["error_type"],
                "scope": selected["scope"],
                "role": selected["role"],
                "clean_value": selected["clean_value"],
            }
        )
    return requests, audit_rows


def audit_generation_requests(
    requests: list[Mapping[str, Any]], expected_count: int, expected_model: str
) -> dict[str, Any]:
    if len(requests) != expected_count:
        raise ValueError(f"expected {expected_count} requests, found {len(requests)}")
    custom_ids = [str(row["custom_id"]) for row in requests]
    if len(custom_ids) != len(set(custom_ids)):
        raise ValueError("batch custom IDs must be unique")
    models = {str(row["body"]["model"]) for row in requests}
    urls = {str(row["url"]) for row in requests}
    methods = {str(row["method"]) for row in requests}
    if models != {expected_model} or urls != {"/v1/responses"} or methods != {"POST"}:
        raise ValueError("batch endpoint, method, or model differs from the frozen design")
    for row in requests:
        user_messages = [
            message for message in row["body"]["input"] if message.get("role") == "user"
        ]
        if len(user_messages) != 1:
            raise ValueError("each request must have exactly one user message")
        audit_generator_input(json.loads(user_messages[0]["content"]))
    return {
        "requests": len(requests),
        "custom_ids_unique": True,
        "models": sorted(models),
        "urls": sorted(urls),
        "methods": sorted(methods),
        "generator_input_keys": sorted(ALLOWED_GENERATOR_INPUT_KEYS),
        "forbidden_generator_keys_absent": True,
    }


def write_jsonl(path: Path, rows: Iterable[Mapping[str, Any]]) -> str:
    content = "".join(
        json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n" for row in rows
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content)
    return hashlib.sha256(content.encode()).hexdigest()


def _api_key() -> str:
    key = os.environ.get("OPENAI_API_KEY")
    if not key:
        raise RuntimeError("OPENAI_API_KEY is unavailable")
    return key


def _request_json(
    method: str,
    endpoint: str,
    *,
    body: Mapping[str, Any] | None = None,
    data: bytes | None = None,
    content_type: str = "application/json",
    timeout_seconds: float = 60,
) -> dict[str, Any]:
    if body is not None and data is not None:
        raise ValueError("provide body or data, not both")
    encoded = json.dumps(body).encode() if body is not None else data
    request = urllib.request.Request(
        f"{API_ROOT}{endpoint}",
        data=encoded,
        method=method,
        headers={
            "Authorization": f"Bearer {_api_key()}",
            "Content-Type": content_type,
            "User-Agent": "tqa-budgeted-experiments/0.1",
        },
    )
    try:
        with urllib.request.urlopen(request, timeout=timeout_seconds) as response:
            return json.loads(response.read())
    except urllib.error.HTTPError as error:
        message = error.read().decode(errors="replace")[:4000]
        raise RuntimeError(f"OpenAI API returned HTTP {error.code}: {message}") from error


def upload_batch_file(path: Path) -> dict[str, Any]:
    boundary = f"----tqa-{secrets.token_hex(16)}"
    mime = mimetypes.guess_type(path.name)[0] or "application/jsonl"
    parts = [
        f'--{boundary}\r\nContent-Disposition: form-data; name="purpose"\r\n\r\nbatch\r\n'.encode(),
        (
            f'--{boundary}\r\nContent-Disposition: form-data; name="file"; '
            f'filename="{path.name}"\r\nContent-Type: {mime}\r\n\r\n'
        ).encode(),
        path.read_bytes(),
        f"\r\n--{boundary}--\r\n".encode(),
    ]
    return _request_json(
        "POST",
        "/files",
        data=b"".join(parts),
        content_type=f"multipart/form-data; boundary={boundary}",
    )


def create_batch(input_file_id: str, metadata: Mapping[str, str]) -> dict[str, Any]:
    return _request_json(
        "POST",
        "/batches",
        body={
            "input_file_id": input_file_id,
            "endpoint": "/v1/responses",
            "completion_window": "24h",
            "metadata": dict(metadata),
        },
    )


def retrieve_batch(batch_id: str) -> dict[str, Any]:
    return _request_json("GET", f"/batches/{batch_id}")


def retrieve_file(file_id: str) -> dict[str, Any]:
    return _request_json("GET", f"/files/{file_id}")


def delete_file(file_id: str) -> dict[str, Any]:
    return _request_json("DELETE", f"/files/{file_id}")


def _response_output_text(response: Mapping[str, Any]) -> str:
    texts: list[str] = []
    for item in response.get("output", []):
        if not isinstance(item, Mapping):
            continue
        for content in item.get("content", []):
            if isinstance(content, Mapping) and content.get("type") == "output_text":
                texts.append(str(content["text"]))
    if not texts:
        raise ValueError("response contains no output_text")
    return "".join(texts)


def _direct_cost(response: Mapping[str, Any], generation: Mapping[str, Any]) -> float:
    return response_cost(response, generation)


def _validate_generated_candidates(parsed: Mapping[str, Any]) -> None:
    candidates = parsed.get("candidates")
    if not isinstance(candidates, list) or len(candidates) != 3:
        raise ValueError("generation response must contain exactly three candidates")
    required = {
        "candidate_value",
        "proposed_type",
        "confidence",
        "relation_explanation",
        "ambiguity",
    }
    for candidate in candidates:
        if not isinstance(candidate, Mapping) or set(candidate) != required:
            raise ValueError("candidate fields differ from the frozen schema")


def _execute_direct_generation_request(
    request: Mapping[str, Any], generation: Mapping[str, Any]
) -> dict[str, Any]:
    custom_id = str(request["custom_id"])
    body = dict(request["body"])
    body["store"] = False
    response: dict[str, Any] | None = None
    try:
        response = _request_json("POST", "/responses", body=body, timeout_seconds=180)
        if response.get("status") != "completed":
            raise ValueError(
                f"response status is {response.get('status')!r}: "
                f"{response.get('incomplete_details') or response.get('error')}"
            )
        parsed = json.loads(_response_output_text(response))
        _validate_generated_candidates(parsed)
        cost = _direct_cost(response, generation)
        return {
            "custom_id": custom_id,
            "status": "completed",
            "model": response.get("model"),
            "response_id": response.get("id"),
            "store": response.get("store"),
            "usage": response.get("usage"),
            "conservative_cost_usd": cost,
            "parsed": parsed,
        }
    except Exception as error:  # noqa: BLE001 - record per-request failures for resumption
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
                    "conservative_cost_usd": _direct_cost(response, generation),
                }
            )
        return result


def run_direct_generation(
    config_path: Path,
    request_path: Path,
    output_path: Path,
    *,
    limit: int | None = None,
    concurrency: int = 1,
) -> dict[str, Any]:
    config = json.loads(config_path.read_text())
    generation = config["generation"]
    execution = config["execution"]
    if config.get("status") != "user_approved_capped_generation":
        raise ValueError("configuration does not record approval for this generation stage")
    if execution.get("active_transport") != "direct_responses" or execution.get("batch"):
        raise ValueError("configuration does not authorize direct Responses transport")
    if not execution.get("submission_enabled") or not execution.get("api_calls_enabled"):
        raise ValueError("configuration does not authorize API submission")
    if not execution.get("user_spend_approval_recorded_at"):
        raise ValueError("configuration does not record when user approval was received")
    if execution.get("semantic_validation_authorized"):
        raise ValueError("generation-only execution must not authorize semantic validation")
    stage_cap = float(execution["direct_generation_cost_cap_usd"])
    hard_cap = float(execution["hard_cost_cap_usd"])
    user_approval = float(execution.get("user_spend_approval_usd", 0))
    if stage_cap <= 0 or stage_cap > hard_cap or hard_cap > user_approval:
        raise ValueError("direct generation cap must be positive and within the total cap")
    request_artifact = config.get("request_artifact")
    if not isinstance(request_artifact, Mapping):
        raise TypeError("approved execution requires a pinned request artifact")
    root = next(
        (
            parent
            for parent in (config_path.resolve().parent, *config_path.resolve().parents)
            if (parent / "pyproject.toml").is_file()
        ),
        None,
    )
    if root is None:
        raise ValueError("cannot locate project root for approved request artifact")
    approved_request_path = (root / str(request_artifact["path"])).resolve()
    if request_path.resolve() != approved_request_path:
        raise ValueError("requested input path differs from the approved artifact path")
    expected_sha = str(request_artifact["sha256"])
    actual_sha = hashlib.sha256(request_path.read_bytes()).hexdigest()
    if actual_sha != expected_sha:
        raise ValueError("generation request file differs from the approved artifact")
    preflight_path = (root / str(request_artifact["preflight_manifest"])).resolve()
    preflight = json.loads(preflight_path.read_text())
    if (
        preflight.get("status") != "requests_frozen_not_submitted"
        or preflight.get("request_sha256") != expected_sha
        or int(preflight.get("api_calls", -1)) != 0
    ):
        raise ValueError("approved request artifact does not match its frozen preflight")
    requests = [json.loads(line) for line in request_path.read_text().splitlines() if line]
    expected_requests = int(request_artifact["requests"])
    audit_generation_requests(requests, expected_requests, str(generation["model"]))
    existing_rows = (
        [json.loads(line) for line in output_path.read_text().splitlines() if line]
        if output_path.exists()
        else []
    )
    latest = {str(row["custom_id"]): row for row in existing_rows}
    completed = {custom_id for custom_id, row in latest.items() if row.get("status") == "completed"}
    spent = sum(float(row.get("conservative_cost_usd", 0)) for row in existing_rows)
    maximum_request_cost = (
        int(generation["max_input_tokens"])
        * float(generation["input_usd_per_million_tokens"])
        * max(float(generation.get("cache_write_input_multiplier", 1.0)), 1.0)
        + int(generation["max_output_tokens"]) * float(generation["output_usd_per_million_tokens"])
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
    attempts = 0
    newly_completed = 0
    with output_path.open("a") as sink, ThreadPoolExecutor(max_workers=concurrency) as pool:
        futures = {
            pool.submit(_execute_direct_generation_request, request, generation): request
            for request in pending
        }
        for future in as_completed(futures):
            result = future.result()
            attempts += 1
            spent += float(result.get("conservative_cost_usd", 0))
            if result["status"] == "completed":
                newly_completed += 1
            sink.write(json.dumps(result, ensure_ascii=False, separators=(",", ":")) + "\n")
            sink.flush()
            if attempts % 10 == 0 or result["status"] == "error":
                print(
                    json.dumps(
                        {
                            "attempted_this_run": attempts,
                            "completed_this_run": newly_completed,
                            "conservative_spend_usd": round(spent, 6),
                            "last_status": result["status"],
                        }
                    ),
                    flush=True,
                )
            if concurrency == 1:
                time.sleep(0.05)
    return {
        "status": "completed" if len(completed) + newly_completed == len(requests) else "partial",
        "requests_total": len(requests),
        "completed_before_run": len(completed),
        "completed_this_run": newly_completed,
        "attempted_this_run": attempts,
        "completed_total": len(completed) + newly_completed,
        "conservative_spend_usd": spent,
        "stage_cap_usd": stage_cap,
    }


def prepare(config_path: Path, sample_path: Path, output_dir: Path) -> dict[str, Any]:
    config = json.loads(config_path.read_text())
    estimate = estimate_calibration(config)
    if not estimate.may_submit:
        raise ValueError("calibration config has not passed the approved submission gate")
    approval = float(config["execution"].get("user_spend_approval_usd", 0))
    if approval < estimate.hard_cost_cap_usd:
        raise ValueError("recorded user approval is below the configured hard cost cap")
    sample = json.loads(sample_path.read_text())
    system_prompt = (config_path.parents[2] / config["generation"]["prompt"]).read_text()
    requests, audit_rows = build_generation_requests(config, sample, system_prompt)
    audit = audit_generation_requests(
        requests, estimate.selected_cells, str(config["generation"]["model"])
    )
    request_path = output_dir / "generation_requests.jsonl"
    audit_path = output_dir / "generation_request_audit.jsonl"
    request_sha = write_jsonl(request_path, requests)
    audit_sha = write_jsonl(audit_path, audit_rows)
    manifest = {
        "schema_version": 1,
        "status": "prepared_not_submitted",
        "config": str(config_path),
        "sample": str(sample_path),
        "request_path": str(request_path),
        "request_sha256": request_sha,
        "audit_path": str(audit_path),
        "audit_sha256": audit_sha,
        "audit": audit,
        "cost_gate": estimate.as_dict(),
    }
    (output_dir / "generation_preparation.json").write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n"
    )
    return manifest


def submit(preparation_path: Path) -> dict[str, Any]:
    preparation = json.loads(preparation_path.read_text())
    if preparation["status"] != "prepared_not_submitted":
        raise ValueError("generation preparation is not in a submittable state")
    request_path = Path(preparation["request_path"])
    actual_sha = hashlib.sha256(request_path.read_bytes()).hexdigest()
    if actual_sha != preparation["request_sha256"]:
        raise ValueError("generation request file changed after audit")
    uploaded = upload_batch_file(request_path)
    batch = create_batch(
        str(uploaded["id"]),
        {
            "project": "tqa-budgeted-experiments",
            "stage": "semantic-generation-calibration-v1",
        },
    )
    record = {
        "schema_version": 1,
        "status": "submitted",
        "request_sha256": actual_sha,
        "input_file": uploaded,
        "batch": batch,
    }
    output_path = preparation_path.parent / "generation_batch_submission.json"
    output_path.write_text(json.dumps(record, indent=2, sort_keys=True) + "\n")
    return record


def retry_submission(submission_path: Path) -> dict[str, Any]:
    record = json.loads(submission_path.read_text())
    current = retrieve_batch(str(record["batch"]["id"]))
    if current.get("status") != "failed":
        raise ValueError("only a failed batch may be retried")
    counts = current.get("request_counts") or {}
    if int(counts.get("completed", 0)) or int(counts.get("failed", 0)):
        raise ValueError("will not retry a batch after any request has executed")
    input_file_id = str(record["input_file"]["id"])
    uploaded = retrieve_file(input_file_id)
    if uploaded.get("status") != "processed" or uploaded.get("purpose") != "batch":
        raise ValueError("uploaded input file is not a processed batch file")
    attempts = list(record.get("batch_attempts", []))
    if not attempts:
        attempts.append(current)
    else:
        attempts[-1] = current
    replacement = create_batch(
        input_file_id,
        {
            "project": "tqa-budgeted-experiments",
            "stage": "semantic-generation-calibration-v1",
            "retry_of": str(current["id"]),
        },
    )
    attempts.append(replacement)
    record.update(
        {
            "status": "resubmitted",
            "batch": replacement,
            "batch_attempts": attempts,
        }
    )
    submission_path.write_text(json.dumps(record, indent=2, sort_keys=True) + "\n")
    return record


def sync_submission(submission_path: Path) -> dict[str, Any]:
    record = json.loads(submission_path.read_text())
    current = retrieve_batch(str(record["batch"]["id"]))
    attempts = list(record.get("batch_attempts", []))
    if attempts:
        attempts[-1] = current
    else:
        attempts = [current]
    record.update(
        {
            "status": str(current.get("status", "unknown")),
            "batch": current,
            "batch_attempts": attempts,
        }
    )
    submission_path.write_text(json.dumps(record, indent=2, sort_keys=True) + "\n")
    return record


def main() -> None:
    parser = argparse.ArgumentParser()
    subparsers = parser.add_subparsers(dest="command", required=True)
    prepare_parser = subparsers.add_parser("prepare")
    prepare_parser.add_argument("--config", type=Path, required=True)
    prepare_parser.add_argument("--sample", type=Path, required=True)
    prepare_parser.add_argument("--output-dir", type=Path, required=True)
    submit_parser = subparsers.add_parser("submit")
    submit_parser.add_argument("--preparation", type=Path, required=True)
    retry_parser = subparsers.add_parser("retry")
    retry_parser.add_argument("--submission", type=Path, required=True)
    sync_parser = subparsers.add_parser("sync")
    sync_parser.add_argument("--submission", type=Path, required=True)
    delete_parser = subparsers.add_parser("delete-file")
    delete_parser.add_argument("--submission", type=Path, required=True)
    direct_parser = subparsers.add_parser("direct-generation")
    direct_parser.add_argument("--config", type=Path, required=True)
    direct_parser.add_argument("--requests", type=Path, required=True)
    direct_parser.add_argument("--output", type=Path, required=True)
    direct_parser.add_argument("--limit", type=int)
    direct_parser.add_argument("--concurrency", type=int, default=1)
    status_parser = subparsers.add_parser("status")
    status_parser.add_argument("--batch-id", required=True)
    arguments = parser.parse_args()
    if arguments.command == "prepare":
        result = prepare(arguments.config, arguments.sample, arguments.output_dir)
        print(
            json.dumps(
                {
                    "status": result["status"],
                    "audit": result["audit"],
                    "request_sha256": result["request_sha256"],
                },
                indent=2,
            )
        )
    elif arguments.command == "submit":
        result = submit(arguments.preparation)
        print(
            json.dumps(
                {
                    "status": result["status"],
                    "batch_id": result["batch"]["id"],
                    "batch_status": result["batch"]["status"],
                },
                indent=2,
            )
        )
    elif arguments.command == "retry":
        result = retry_submission(arguments.submission)
        print(
            json.dumps(
                {
                    "status": result["status"],
                    "batch_id": result["batch"]["id"],
                    "batch_status": result["batch"]["status"],
                    "attempts": len(result["batch_attempts"]),
                },
                indent=2,
            )
        )
    elif arguments.command == "sync":
        result = sync_submission(arguments.submission)
        print(
            json.dumps(
                {
                    "status": result["status"],
                    "batch_id": result["batch"]["id"],
                    "errors": result["batch"].get("errors"),
                    "attempts": len(result["batch_attempts"]),
                },
                indent=2,
            )
        )
    elif arguments.command == "delete-file":
        submission = json.loads(arguments.submission.read_text())
        result = delete_file(str(submission["input_file"]["id"]))
        submission["input_file_deletion"] = result
        arguments.submission.write_text(json.dumps(submission, indent=2, sort_keys=True) + "\n")
        print(json.dumps(result, indent=2))
    elif arguments.command == "direct-generation":
        result = run_direct_generation(
            arguments.config,
            arguments.requests,
            arguments.output,
            limit=arguments.limit,
            concurrency=arguments.concurrency,
        )
        print(json.dumps(result, indent=2))
    else:
        result = retrieve_batch(arguments.batch_id)
        print(
            json.dumps(
                {
                    key: result.get(key)
                    for key in ("id", "status", "request_counts", "output_file_id", "error_file_id")
                },
                indent=2,
            )
        )


if __name__ == "__main__":
    main()

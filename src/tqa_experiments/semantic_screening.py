"""Prepare and directly execute the four-rung semantic context screen."""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Iterable, Mapping

import sqlglot
from sqlglot import expressions as exp

from .entries import entry_id, iter_tables
from .profiling import profile_entry
from .screening import validated_scope
from .semantic_batch import _request_json, _response_output_text, write_jsonl
from .semantic_costs import response_cost


CONTEXT_MODES = (
    "data_only",
    "question_schema",
    "plan_columns",
    "plan_columns_literals",
)

SCREEN_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "identifies_relation": {"type": "boolean"},
        "identifies_erroneous_direction": {"type": "boolean"},
        "confidence": {"type": "number", "minimum": 0, "maximum": 1},
        "rationale": {"type": "string"},
    },
    "required": [
        "identifies_relation",
        "identifies_erroneous_direction",
        "confidence",
        "rationale",
    ],
    "additionalProperties": False,
}

COMMON_PAYLOAD_KEYS = {
    "context_mode",
    "dataset_domain",
    "schema_description",
    "table_name",
    "column_name",
    "value_under_review",
    "corrupted_column_evidence",
    "corrupted_row_context",
}
MODE_ADDITIONS = {
    "data_only": set(),
    "question_schema": {"question"},
    "plan_columns": {"question", "referenced_columns_and_roles"},
    "plan_columns_literals": {
        "question",
        "referenced_columns_and_roles",
        "permitted_plan_literals",
    },
}
FORBIDDEN_SCREEN_KEYS = {
    "clean_value",
    "repair_value",
    "error_type",
    "answer",
    "scope",
    "role",
    "generator_confidence",
    "validator_confidence",
    "policy_output",
    "evaluation_metric",
}


def _load_entries(path: Path) -> dict[str, dict[str, Any]]:
    return {entry_id(row): row for row in json.loads(path.read_text())}


def _relevant_table(entry: Mapping[str, Any], table_name: str) -> dict[str, Any]:
    for name, table in iter_tables(dict(entry)):
        if name == table_name:
            return table
    raise KeyError(f"table {table_name!r} not found")


def _trim(value: Any, limit: int = 100) -> str:
    return str(value).strip()[:limit]


def _stable_column_evidence(values: Iterable[Any], value_under_review: str) -> list[str]:
    trimmed = [_trim(value) for value in values if _trim(value)]
    counts = Counter(trimmed)
    ordered = sorted(counts, key=lambda value: (-counts[value], value.casefold()))
    without_review = [value for value in ordered if value != value_under_review]
    return [value_under_review, *without_review[:29]]


def _schema_description(entry: Mapping[str, Any], table_name: str) -> dict[str, Any]:
    table = _relevant_table(entry, table_name)
    profiles = profile_entry(dict(entry))
    return {
        "relevant_table_columns": [_trim(column, 80) for column in table["table_columns"][:40]],
        "other_table_names": [
            _trim(name, 80)
            for name, _table in iter_tables(dict(entry))
            if name != table_name
        ][:20],
        "column_profiles": {
            column: {
                "structural_type": profiles[(table_name, column)].structural_type.value,
                "semantic_type": profiles[(table_name, column)].semantic_type.value,
                "distinct_count": profiles[(table_name, column)].distinct_count,
            }
            for column in [str(value) for value in table["table_columns"][:40]]
        },
    }


def _corrupted_evidence(
    entry: Mapping[str, Any], table_name: str, column_name: str, row_index: int, candidate: str
) -> tuple[list[str], dict[str, str]]:
    table = _relevant_table(entry, table_name)
    columns = [str(column) for column in table["table_columns"]]
    column_index = columns.index(column_name)
    rows = copy.deepcopy(table["table_content"])
    rows[row_index][column_index] = candidate
    column_values = [row[column_index] for row in rows]
    chosen_columns = [column_name, *sorted(column for column in columns if column != column_name)[:11]]
    row_context = {
        column: _trim(rows[row_index][columns.index(column)]) for column in chosen_columns
    }
    return _stable_column_evidence(column_values, candidate), row_context


def _referenced_columns_and_roles(entry: Mapping[str, Any]) -> list[dict[str, Any]]:
    scope = validated_scope(dict(entry))
    roles_by_column: dict[tuple[str, str], set[str]] = {}
    for cell in scope.all_cells():
        table, column, _row = cell
        roles_by_column.setdefault((str(table), str(column)), set()).update(
            scope.roles_for(cell)
        )
    return [
        {"table": table, "column": column, "roles": sorted(roles)}
        for (table, column), roles in sorted(roles_by_column.items())
    ]


def _plan_literals(sql: str) -> list[str]:
    tree = sqlglot.parse_one(sql, dialect="sqlite")
    literals: list[str] = []
    for node in tree.find_all(exp.Literal):
        value = _trim(node.this, 120)
        if value and value not in literals:
            literals.append(value)
    return literals[:30]


def audit_screen_payload(payload: Mapping[str, Any], mode: str) -> None:
    expected = COMMON_PAYLOAD_KEYS | MODE_ADDITIONS[mode]
    if set(payload) != expected:
        raise ValueError(
            f"screen payload keys differ in {mode}: expected={sorted(expected)}, "
            f"actual={sorted(payload)}"
        )
    forbidden = set(payload) & FORBIDDEN_SCREEN_KEYS
    if forbidden:
        raise ValueError(f"forbidden screen fields present: {sorted(forbidden)}")
    if payload["context_mode"] != mode:
        raise ValueError("screen payload mode disagrees with request mode")


def screen_payload(
    candidate: Mapping[str, Any], entry: Mapping[str, Any], mode: str
) -> dict[str, Any]:
    table_name = str(candidate["table"])
    column_name = str(candidate["column"])
    candidate_value = str(candidate["candidate_value"])
    column_evidence, row_context = _corrupted_evidence(
        entry, table_name, column_name, int(candidate["row"]), candidate_value
    )
    payload: dict[str, Any] = {
        "context_mode": mode,
        "dataset_domain": candidate["dataset"],
        "schema_description": _schema_description(entry, table_name),
        "table_name": table_name,
        "column_name": column_name,
        "value_under_review": candidate_value,
        "corrupted_column_evidence": column_evidence,
        "corrupted_row_context": row_context,
    }
    if mode != "data_only":
        payload["question"] = _trim(entry["Question"], 1500)
    if mode in {"plan_columns", "plan_columns_literals"}:
        payload["referenced_columns_and_roles"] = _referenced_columns_and_roles(entry)
    if mode == "plan_columns_literals":
        payload["permitted_plan_literals"] = _plan_literals(str(entry["SQL"]))
    audit_screen_payload(payload, mode)
    return payload


def build_screen_requests(
    config: Mapping[str, Any], candidates: list[Mapping[str, Any]], prompt: str, root: Path
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, Any]]:
    screening = config["difficulty_screening"]
    modes = tuple(screening["context_modes"])
    if modes != CONTEXT_MODES:
        raise ValueError("configured context ladder differs from the frozen four-rung order")
    accepted = sorted(
        (row for row in candidates if row["semantic_accepted"]),
        key=lambda row: str(row["candidate_id"]),
    )
    entries_by_source: dict[str, dict[str, dict[str, Any]]] = {}
    requests: list[dict[str, Any]] = []
    audit: list[dict[str, Any]] = []
    payload_lengths: list[int] = []
    for candidate in accepted:
        source_path = str(candidate["source_path"])
        if source_path not in entries_by_source:
            entries_by_source[source_path] = _load_entries(root / source_path)
        entry = entries_by_source[source_path][str(candidate["entry_id"])]
        for mode in modes:
            payload = screen_payload(candidate, entry, mode)
            payload_text = json.dumps(payload, ensure_ascii=False, sort_keys=True)
            payload_lengths.append(len(payload_text))
            custom_id = f"{candidate['candidate_id']}-screen-{mode}"
            requests.append(
                {
                    "custom_id": custom_id,
                    "method": "POST",
                    "url": "/v1/responses",
                    "body": {
                        "model": screening["model"],
                        "reasoning": {"effort": screening["reasoning_effort"]},
                        "input": [
                            {"role": "system", "content": prompt},
                            {"role": "user", "content": payload_text},
                        ],
                        "max_output_tokens": int(screening["max_output_tokens"]),
                        "store": False,
                        "text": {
                            "format": {
                                "type": "json_schema",
                                "name": "semantic_difficulty_screen_v1",
                                "strict": True,
                                "schema": SCREEN_SCHEMA,
                            }
                        },
                    },
                }
            )
            audit.append(
                {
                    "custom_id": custom_id,
                    "candidate_id": candidate["candidate_id"],
                    "context_mode": mode,
                    "source_path": source_path,
                    "dataset": candidate["dataset"],
                    "partition": candidate["partition"],
                    "entry_id": candidate["entry_id"],
                    "table": candidate["table"],
                    "column": candidate["column"],
                    "row": candidate["row"],
                    "error_type": candidate["error_type"],
                    "scope": candidate["scope"],
                    "role": candidate["role"],
                    "clean_value": candidate["clean_value"],
                    "candidate_value": candidate["candidate_value"],
                }
            )
    return requests, audit, {
        "minimum_payload_characters": min(payload_lengths, default=0),
        "maximum_payload_characters": max(payload_lengths, default=0),
        "mean_payload_characters": (
            sum(payload_lengths) / len(payload_lengths) if payload_lengths else 0
        ),
    }


def prepare_screening(
    config_path: Path, candidates_path: Path, output_dir: Path
) -> dict[str, Any]:
    config = json.loads(config_path.read_text())
    candidates = [json.loads(line) for line in candidates_path.read_text().splitlines() if line]
    prompt = (config_path.parents[2] / config["difficulty_screening"]["prompt"]).read_text()
    requests, audit, sizes = build_screen_requests(config, candidates, prompt, Path.cwd())
    request_path = output_dir / "screening_requests.jsonl"
    audit_path = output_dir / "screening_request_audit.jsonl"
    request_sha = write_jsonl(request_path, requests)
    audit_sha = write_jsonl(audit_path, audit)
    screening = config["difficulty_screening"]
    maximum_cost = len(requests) * (
        int(screening["max_input_tokens"])
        * float(screening["input_usd_per_million_tokens"])
        * max(float(screening.get("cache_write_input_multiplier", 1.0)), 1.0)
        + int(screening["max_output_tokens"])
        * float(screening["output_usd_per_million_tokens"])
    ) / 1_000_000
    cap = float(config["execution"]["direct_screening_cost_cap_usd"])
    if maximum_cost > cap + 1e-12:
        raise ValueError(f"screening maximum ${maximum_cost:.6f} exceeds cap ${cap:.6f}")
    manifest = {
        "schema_version": 1,
        "status": "prepared_approved_direct_screening",
        "accepted_candidate_pairs": len({str(row["candidate_id"]) for row in audit}),
        "requests": len(requests),
        "requests_per_candidate": len(CONTEXT_MODES),
        "context_modes": list(CONTEXT_MODES),
        "request_path": str(request_path),
        "request_sha256": request_sha,
        "audit_path": str(audit_path),
        "audit_sha256": audit_sha,
        "model": screening["model"],
        "store": False,
        "payload_size_characters": sizes,
        "maximum_direct_cost_usd": maximum_cost,
        "stage_cap_usd": cap,
        "requests_transmitted": False,
    }
    (output_dir / "screening_preparation.json").write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n"
    )
    return manifest


def _screen_cost(response: Mapping[str, Any], config: Mapping[str, Any]) -> float:
    return response_cost(response, config)


def _execute(request: Mapping[str, Any], screening: Mapping[str, Any]) -> dict[str, Any]:
    custom_id = str(request["custom_id"])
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
        if set(parsed) != set(SCREEN_SCHEMA["required"]):
            raise ValueError("screen response fields differ from frozen schema")
        return {
            "custom_id": custom_id,
            "status": "completed",
            "model": response.get("model"),
            "response_id": response.get("id"),
            "store": response.get("store"),
            "usage": response.get("usage"),
            "conservative_cost_usd": _screen_cost(response, screening),
            "parsed": parsed,
        }
    except Exception as error:
        return {
            "custom_id": custom_id,
            "status": "error",
            "error_type": type(error).__name__,
            "error": str(error)[:4000],
        }


def run_screening(
    config_path: Path,
    requests_path: Path,
    output_path: Path,
    validation_summary_path: Path,
    *,
    limit: int | None = None,
    concurrency: int = 1,
) -> dict[str, Any]:
    config = json.loads(config_path.read_text())
    screening = config["difficulty_screening"]
    execution = config["execution"]
    prior_spend = float(
        json.loads(validation_summary_path.read_text())["conservative_cumulative_cost_usd"]
    )
    stage_cap = float(execution["direct_screening_cost_cap_usd"])
    hard_cap = float(execution["hard_cost_cap_usd"])
    if prior_spend + stage_cap > hard_cap:
        raise ValueError("prior spend plus screening cap exceeds total approval")
    requests = [json.loads(line) for line in requests_path.read_text().splitlines() if line]
    existing = (
        [json.loads(line) for line in output_path.read_text().splitlines() if line]
        if output_path.exists()
        else []
    )
    latest = {str(row["custom_id"]): row for row in existing}
    completed = {key for key, row in latest.items() if row.get("status") == "completed"}
    spent = sum(
        float(row.get("conservative_cost_usd", 0))
        for key, row in latest.items()
        if key in completed
    )
    maximum_request_cost = (
        int(screening["max_input_tokens"])
        * float(screening["input_usd_per_million_tokens"])
        * max(float(screening.get("cache_write_input_multiplier", 1.0)), 1.0)
        + int(screening.get("retry_max_output_tokens", screening["max_output_tokens"]))
        * float(screening["output_usd_per_million_tokens"])
    ) / 1_000_000
    pending = []
    for row in requests:
        custom_id = str(row["custom_id"])
        if custom_id in completed:
            continue
        request = copy.deepcopy(row)
        previous = latest.get(custom_id) or {}
        if "max_output_tokens" in str(previous.get("error", "")):
            request["body"]["max_output_tokens"] = int(
                screening["retry_max_output_tokens"]
            )
        pending.append(request)
    if limit is not None:
        pending = pending[:limit]
    affordable = max(int((stage_cap - spent + 1e-12) // maximum_request_cost), 0)
    pending = pending[:affordable]
    output_path.parent.mkdir(parents=True, exist_ok=True)
    attempted = 0
    newly_completed = 0
    with output_path.open("a") as sink, ThreadPoolExecutor(max_workers=concurrency) as pool:
        futures = {pool.submit(_execute, request, screening): request for request in pending}
        for future in as_completed(futures):
            result = future.result()
            attempted += 1
            if result["status"] == "completed":
                newly_completed += 1
                spent += float(result["conservative_cost_usd"])
            sink.write(json.dumps(result, ensure_ascii=False, separators=(",", ":")) + "\n")
            sink.flush()
            if attempted % 20 == 0 or result["status"] == "error":
                print(
                    json.dumps(
                        {
                            "attempted_this_run": attempted,
                            "completed_this_run": newly_completed,
                            "screening_spend_usd": round(spent, 6),
                            "cumulative_spend_usd": round(prior_spend + spent, 6),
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
        "screening_spend_usd": spent,
        "prior_spend_usd": prior_spend,
        "cumulative_spend_usd": prior_spend + spent,
        "hard_cap_usd": hard_cap,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    subparsers = parser.add_subparsers(dest="command", required=True)
    prepare = subparsers.add_parser("prepare")
    prepare.add_argument("--config", type=Path, required=True)
    prepare.add_argument("--candidates", type=Path, required=True)
    prepare.add_argument("--output-dir", type=Path, required=True)
    run = subparsers.add_parser("run")
    run.add_argument("--config", type=Path, required=True)
    run.add_argument("--requests", type=Path, required=True)
    run.add_argument("--output", type=Path, required=True)
    run.add_argument("--validation-summary", type=Path, required=True)
    run.add_argument("--limit", type=int)
    run.add_argument("--concurrency", type=int, default=1)
    arguments = parser.parse_args()
    if arguments.command == "prepare":
        result = prepare_screening(arguments.config, arguments.candidates, arguments.output_dir)
    else:
        result = run_screening(
            arguments.config,
            arguments.requests,
            arguments.output,
            arguments.validation_summary,
            limit=arguments.limit,
            concurrency=arguments.concurrency,
        )
    print(json.dumps(result, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()

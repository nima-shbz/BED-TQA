"""No-API audit report for semantic attribute applicability and opportunity rates."""

from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Iterable, Mapping

from .candidates import candidate_inventory
from .cells import CellRef
from .entries import entry_id, iter_tables
from .profiling import ColumnProfile, profile_entry
from .screening import ScopeTimeout, validated_scope
from .semantic_eligibility import (
    SEMANTIC_REPRESENTATION_TYPES,
    attribute_eligibility,
    eligibility_policy,
    value_eligibility,
)
from .taxonomy import ErrorType


def _exclusion_key(error: Exception) -> str:
    if isinstance(error, ScopeTimeout):
        return "timeout"
    message = str(error)
    if "disagrees with SQLite" in message:
        return "interpreter_answer_disagreement"
    if "derived table" in message:
        return "derived_table"
    if "SELECT list" in message:
        return "subquery_in_select_list"
    if "no base table" in message:
        return "no_base_table"
    return type(error).__name__


def _profile_signature(profile: ColumnProfile) -> tuple[str, str, str, str]:
    return (
        profile.table,
        profile.column,
        profile.structural_type.value,
        profile.semantic_type.value,
    )


def _new_attribute_group(
    dataset: str,
    partition: str,
    profile: ColumnProfile,
) -> dict[str, Any]:
    return {
        "dataset": dataset,
        "partition": partition,
        "table": profile.table,
        "column": profile.column,
        "structural_type": profile.structural_type.value,
        "semantic_type": profile.semantic_type.value,
        "attribute_occurrences": 0,
        "row_cells_seen": 0,
        "non_missing_cells_seen": 0,
        "distinct_count_min": profile.distinct_count,
        "distinct_count_max": profile.distinct_count,
        "distinct_ratio_min": profile.distinct_ratio,
        "distinct_ratio_max": profile.distinct_ratio,
        "representative_entry_ids": [],
        "representative_values": [],
        "types": {
            error_type.value: {
                "attribute_eligible_occurrences": 0,
                "attribute_ineligible_occurrences": 0,
                "attribute_reason_counts": Counter(),
                "value_eligible_cells": 0,
                "value_ineligible_cells": 0,
                "eligible_value_examples": [],
                "value_reason_counts": Counter(),
                "answer_supporting_cells": 0,
                "distractor_cells": 0,
                "target_role_counts": Counter(),
            }
            for error_type in SEMANTIC_REPRESENTATION_TYPES
        },
    }


def _append_unique(values: list[str], value: str, limit: int) -> None:
    if value not in values and len(values) < limit:
        values.append(value)


def _serialize_group(group: dict[str, Any]) -> dict[str, Any]:
    result = dict(group)
    result["distinct_ratio_min"] = round(float(result["distinct_ratio_min"]), 6)
    result["distinct_ratio_max"] = round(float(result["distinct_ratio_max"]), 6)
    result["types"] = {
        type_name: {
            **details,
            "attribute_reason_counts": dict(
                sorted(details["attribute_reason_counts"].items())
            ),
            "value_reason_counts": dict(sorted(details["value_reason_counts"].items())),
            "target_role_counts": dict(sorted(details["target_role_counts"].items())),
        }
        for type_name, details in sorted(result["types"].items())
    }
    return result


def _old_sample_index(root: Path) -> dict[tuple[Any, ...], dict[str, Any]]:
    path = root / "results/validation/phase3_semantic_calibration_sample.json"
    if not path.is_file():
        return {}
    rows = json.loads(path.read_text()).get("selected_cells", [])
    return {
        (
            row["source_path"],
            row["entry_id"],
            row["table"],
            row["column"],
            int(row["row"]),
            row["error_type"],
        ): row
        for row in rows
    }


def build_eligibility_manifest(
    config: Mapping[str, Any],
    root: Path,
) -> dict[str, Any]:
    """Audit configured sources without generation, validation, or API calls."""

    sampling = config["sampling"]
    timeout_seconds = float(sampling["scope_timeout_seconds"])
    old_index = _old_sample_index(root)
    prior_decisions: dict[tuple[Any, ...], dict[str, Any]] = {}
    attribute_groups: dict[tuple[str, ...], dict[str, Any]] = {}
    source_reports: list[dict[str, Any]] = []
    aggregate_opportunities: Counter[tuple[str, str, str, str | None]] = Counter()
    aggregate_entries: dict[tuple[str, str, str], set[str]] = defaultdict(set)
    aggregate_values: dict[tuple[str, str, str], set[str]] = defaultdict(set)
    old_census_path = root / "results/validation/phase3_candidate_feasibility_summary.json"
    old_census = json.loads(old_census_path.read_text()) if old_census_path.is_file() else None

    for source in sampling["source_partitions"]:
        source_path = str(source["path"])
        dataset = str(source["dataset"])
        partition = str(source["partition"])
        entries = json.loads((root / source_path).read_text())
        exclusions: Counter[str] = Counter()
        retained = 0
        opportunity_counts: Counter[tuple[str, str, str | None]] = Counter()
        entries_with_opportunity: dict[tuple[str, str], set[str]] = defaultdict(set)
        values_with_opportunity: dict[tuple[str, str], set[str]] = defaultdict(set)
        all_type_counts: Counter[tuple[str, str, str | None]] = Counter()
        eligible_union_cells = 0
        answer_union_cells = 0

        for entry in entries:
            try:
                scope = validated_scope(entry, timeout_seconds)
            except Exception as error:
                exclusions[_exclusion_key(error)] += 1
                continue
            retained += 1
            current_entry_id = entry_id(entry)
            profiles = profile_entry(entry)
            inventory = candidate_inventory(
                entry, profiles, collect_misfield_pairs=False
            )
            scope_cells = scope.all_cells()
            entry_union: set[CellRef] = set()
            entry_answer_union: set[CellRef] = set()
            for error_type, cells in inventory.cells_by_type.items():
                entry_union.update(cells)
                for cell in cells:
                    cell_tuple = cell.as_tuple()
                    if cell_tuple in scope_cells:
                        role = scope.primary_role(cell_tuple)
                        all_type_counts[(error_type.value, "answer_supporting", role)] += 1
                        entry_answer_union.add(cell)
                    else:
                        all_type_counts[(error_type.value, "distractor", None)] += 1
            eligible_union_cells += len(entry_union)
            answer_union_cells += len(entry_answer_union)

            for table_name, table in iter_tables(entry):
                columns = [str(column) for column in table["table_columns"]]
                for column_index, column in enumerate(columns):
                    profile = profiles[(table_name, column)]
                    signature = (
                        dataset,
                        partition,
                        *_profile_signature(profile),
                    )
                    group = attribute_groups.setdefault(
                        signature, _new_attribute_group(dataset, partition, profile)
                    )
                    group["attribute_occurrences"] += 1
                    group["row_cells_seen"] += len(table["table_content"])
                    group["non_missing_cells_seen"] += profile.non_missing_count
                    group["distinct_count_min"] = min(
                        group["distinct_count_min"], profile.distinct_count
                    )
                    group["distinct_count_max"] = max(
                        group["distinct_count_max"], profile.distinct_count
                    )
                    group["distinct_ratio_min"] = min(
                        group["distinct_ratio_min"], profile.distinct_ratio
                    )
                    group["distinct_ratio_max"] = max(
                        group["distinct_ratio_max"], profile.distinct_ratio
                    )
                    _append_unique(
                        group["representative_entry_ids"], current_entry_id, 5
                    )

                    attribute_decisions = {
                        error_type: attribute_eligibility(profile, error_type)
                        for error_type in SEMANTIC_REPRESENTATION_TYPES
                    }
                    for error_type, decision in attribute_decisions.items():
                        type_group = group["types"][error_type.value]
                        eligibility_key = (
                            "attribute_eligible_occurrences"
                            if decision.eligible
                            else "attribute_ineligible_occurrences"
                        )
                        type_group[eligibility_key] += 1
                        type_group["attribute_reason_counts"].update(decision.reasons)

                    for row_index, row in enumerate(table["table_content"]):
                        value = row[column_index]
                        if value is not None:
                            _append_unique(
                                group["representative_values"], str(value), 8
                            )
                        cell = CellRef(table_name, column, row_index)
                        cell_tuple = cell.as_tuple()
                        if cell_tuple in scope_cells:
                            scope_name = "answer_supporting"
                            role = scope.primary_role(cell_tuple)
                        else:
                            scope_name = "distractor"
                            role = None
                        for error_type in SEMANTIC_REPRESENTATION_TYPES:
                            decision = value_eligibility(value, profile, error_type)
                            type_group = group["types"][error_type.value]
                            type_group["value_reason_counts"].update(decision.reasons)
                            if decision.eligible:
                                type_group["value_eligible_cells"] += 1
                                _append_unique(
                                    type_group["eligible_value_examples"], str(value), 8
                                )
                                type_group[f"{scope_name}_cells"] += 1
                                if role is not None:
                                    type_group["target_role_counts"][role] += 1
                                opportunity_counts[(error_type.value, scope_name, role)] += 1
                                aggregate_opportunities[
                                    (partition, error_type.value, scope_name, role)
                                ] += 1
                                entries_with_opportunity[
                                    (error_type.value, scope_name)
                                ].add(current_entry_id)
                                aggregate_entries[
                                    (partition, error_type.value, scope_name)
                                ].add(current_entry_id)
                                normalized_value = " ".join(str(value).casefold().split())
                                values_with_opportunity[
                                    (error_type.value, scope_name)
                                ].add(normalized_value)
                                aggregate_values[
                                    (partition, error_type.value, scope_name)
                                ].add(normalized_value)
                            else:
                                type_group["value_ineligible_cells"] += 1

                            prior_key = (
                                source_path,
                                current_entry_id,
                                table_name,
                                column,
                                row_index,
                                error_type.value,
                            )
                            if prior_key in old_index:
                                old_row = old_index[prior_key]
                                prior_decisions[prior_key] = {
                                    "dataset": dataset,
                                    "partition": partition,
                                    "entry_id": current_entry_id,
                                    "table": table_name,
                                    "column": column,
                                    "row": row_index,
                                    "error_type": error_type.value,
                                    "clean_value": old_row["clean_value"],
                                    "previous_scope": old_row["scope"],
                                    "previous_role": old_row["role"],
                                    "eligible_under_v1": decision.eligible,
                                    "reasons": list(decision.reasons),
                                    "structural_type": profile.structural_type.value,
                                    "semantic_type": profile.semantic_type.value,
                                }

        source_reports.append(
            {
                "dataset": dataset,
                "partition": partition,
                "source_path": source_path,
                "candidate_entries": len(entries),
                "retained_entries": retained,
                "excluded_entries": dict(sorted(exclusions.items())),
                "eligible_union_cells_preliminary": eligible_union_cells,
                "answer_supporting_union_cells_preliminary": answer_union_cells,
                "semantic_opportunities": [
                    {
                        "error_type": error_type,
                        "scope": scope_name,
                        "role": role,
                        "eligible_cells": count,
                        "unique_entries": len(
                            entries_with_opportunity[(error_type, scope_name)]
                        ),
                        "unique_clean_values": len(
                            values_with_opportunity[(error_type, scope_name)]
                        ),
                        "selection_upper_bound": min(
                            count,
                            len(entries_with_opportunity[(error_type, scope_name)]),
                            len(values_with_opportunity[(error_type, scope_name)]),
                        ),
                    }
                    for (error_type, scope_name, role), count in sorted(
                        opportunity_counts.items(), key=lambda item: str(item[0])
                    )
                ],
                "all_error_type_opportunities": [
                    {
                        "error_type": error_type,
                        "scope": scope_name,
                        "role": role,
                        "cells": count,
                    }
                    for (error_type, scope_name, role), count in sorted(
                        all_type_counts.items(), key=lambda item: str(item[0])
                    )
                ],
            }
        )

    prior_rows = sorted(
        prior_decisions.values(),
        key=lambda row: (
            row["partition"], row["error_type"], row["entry_id"], row["table"],
            row["column"], row["row"],
        ),
    )
    prior_reason_counts: Counter[str] = Counter(
        reason for row in prior_rows if not row["eligible_under_v1"] for reason in row["reasons"]
    )
    requested_answer = int(sampling["per_partition_per_type"]["answer_supporting"])
    requested_distractor = int(sampling["per_partition_per_type"]["distractor"])
    quota_checks = []
    for source in sampling["source_partitions"]:
        partition = str(source["partition"])
        for error_type in sorted(SEMANTIC_REPRESENTATION_TYPES, key=lambda value: value.value):
            for scope_name, requested in (
                ("answer_supporting", requested_answer),
                ("distractor", requested_distractor),
            ):
                key = (partition, error_type.value, scope_name)
                cells = sum(
                    count
                    for (candidate_partition, candidate_type, candidate_scope, _role), count
                    in aggregate_opportunities.items()
                    if (candidate_partition, candidate_type, candidate_scope) == key
                )
                unique_entries = len(aggregate_entries[key])
                unique_values = len(aggregate_values[key])
                upper_bound = min(cells, unique_entries, unique_values)
                quota_checks.append(
                    {
                        "partition": partition,
                        "error_type": error_type.value,
                        "scope": scope_name,
                        "requested": requested,
                        "eligible_cells": cells,
                        "unique_entries": unique_entries,
                        "unique_clean_values": unique_values,
                        "selection_upper_bound": upper_bound,
                        "raw_quota_feasible": upper_bound >= requested,
                    }
                )

    prior_total = len(old_index)
    prior_matched = len(prior_rows)
    prior_eligible = sum(row["eligible_under_v1"] for row in prior_rows)
    return {
        "schema_version": 1,
        "status": "semantic_attribute_eligibility_audit_complete_no_api_calls",
        "live_api_calls": 0,
        "eligibility_policy": eligibility_policy(),
        "source_reports": source_reports,
        "calibration_quota_checks": quota_checks,
        "prior_calibration_sample_reaudit": {
            "source_path": "results/validation/phase3_semantic_calibration_sample.json",
            "previous_rows": prior_total,
            "matched_rows": prior_matched,
            "eligible_under_v1": prior_eligible,
            "ineligible_under_v1": prior_matched - prior_eligible,
            "eligible_rate": (
                prior_eligible / prior_matched if prior_matched else None
            ),
            "ineligibility_reason_counts": dict(sorted(prior_reason_counts.items())),
            "decisions": prior_rows,
        },
        "previous_pre_semantic_census": (
            {
                "source_path": "results/validation/phase3_candidate_feasibility_summary.json",
                "status": old_census.get("status"),
                "synonym_target_cells": old_census.get("aggregate_target_opportunities", {})
                .get(ErrorType.SYNONYMOUS_REPRESENTATION.value, {})
                .get("cells"),
                "abbreviation_target_cells": old_census.get("aggregate_target_opportunities", {})
                .get(ErrorType.ABBREVIATED_REPRESENTATION.value, {})
                .get("cells"),
                "warning": (
                    "Previous semantic counts used the superseded broad "
                    "cell-level predicate."
                ),
            }
            if old_census is not None
            else None
        ),
        "error_rate_implications": {
            "uniform_composition_rule": (
                "Use a common feasible injected-cell quota across error types; "
                "do not broaden applicability to fill a quota."
            ),
            "opportunity_normalized_rate_rule": (
                "Report injected cells divided by the final frozen eligible set "
                "for each error type separately."
            ),
            "answer_scope_rule": (
                "Balance error types within answer-supporting scope separately "
                "from distractors."
            ),
            "final_density_status": (
                "pending semantic generation, independent validation, human "
                "approval, and frozen-ledger candidate counts"
            ),
        },
        "attribute_groups": [
            _serialize_group(group)
            for _key, group in sorted(attribute_groups.items(), key=lambda item: item[0])
        ],
    }


def write_human_summary(manifest: Mapping[str, Any], path: Path) -> None:
    reaudit = manifest["prior_calibration_sample_reaudit"]
    quota_checks = manifest["calibration_quota_checks"]
    eligible_groups = []
    for group in manifest["attribute_groups"]:
        eligible_types = [
            type_name
            for type_name, details in group["types"].items()
            if details["value_eligible_cells"] > 0
        ]
        if eligible_types:
            eligible_groups.append((group, eligible_types))
    lines = [
        "# Semantic Eligibility Audit",
        "",
        f"Rule version: `{manifest['eligibility_policy']['rule_version']}`",
        "",
        "No API calls were made. Existing calibration outputs were not modified.",
        "",
        "## Previous calibration sample",
        "",
        f"- Rows re-audited: {reaudit['matched_rows']} of {reaudit['previous_rows']}",
        f"- Eligible under the corrected rules: {reaudit['eligible_under_v1']}",
        f"- Ineligible under the corrected rules: {reaudit['ineligible_under_v1']}",
        "",
        "## Configured calibration quotas",
        "",
        "| Partition | Error type | Scope | Requested | Upper bound | Raw feasible |",
        "|---|---|---:|---:|---:|---|",
    ]
    for row in quota_checks:
        lines.append(
            f"| {row['partition']} | {row['error_type']} | {row['scope']} | "
            f"{row['requested']} | {row['selection_upper_bound']} | "
            f"{'yes' if row['raw_quota_feasible'] else 'no'} |"
        )
    lines.extend(
        [
            "",
            "These are pre-generation upper bounds. Final rates must use the frozen ledger.",
            "",
            "## Provisionally eligible attribute groups",
            "",
            "| Dataset | Partition | Table | Column | Structural | Semantic | "
            "Eligible types | Eligible cells | Example values |",
            "|---|---|---|---|---|---|---|---:|---|",
        ]
    )
    for group, eligible_types in eligible_groups:
        examples = " / ".join(
            f"{type_name}: "
            + "; ".join(
                str(value).replace("|", "\\|")
                for value in group["types"][type_name]["eligible_value_examples"][:3]
            )
            for type_name in eligible_types
        )
        eligible_cells = sum(
            group["types"][type_name]["value_eligible_cells"]
            for type_name in eligible_types
        )
        lines.append(
            f"| {group['dataset']} | {group['partition']} | {group['table']} | "
            f"{group['column']} | {group['structural_type']} | {group['semantic_type']} | "
            f"{', '.join(eligible_types)} | {eligible_cells} | {examples} |"
        )
    lines.extend(
        [
            "",
            "## Approval boundary",
            "",
            "Review the provisionally eligible attribute groups before any semantic generation. "
            "Invalid groups should be excluded by rule or a frozen adjudication override; quotas "
            "must then be recomputed rather than filled from ineligible attributes.",
            "",
        ]
    )
    path.write_text("\n".join(lines))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--config",
        type=Path,
        default=Path("configs/benchmark/semantic_calibration.json"),
    )
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--summary", type=Path)
    arguments = parser.parse_args()
    config_path = arguments.config.resolve()
    root = config_path.parents[2]
    manifest = build_eligibility_manifest(json.loads(config_path.read_text()), root)
    arguments.output.parent.mkdir(parents=True, exist_ok=True)
    arguments.output.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")
    if arguments.summary is not None:
        arguments.summary.parent.mkdir(parents=True, exist_ok=True)
        write_human_summary(manifest, arguments.summary)
    print(
        json.dumps(
            {
                "status": manifest["status"],
                "prior_sample_reaudit": {
                    key: manifest["prior_calibration_sample_reaudit"][key]
                    for key in (
                        "matched_rows", "eligible_under_v1", "ineligible_under_v1"
                    )
                },
                "quota_underfill_risks": [
                    row
                    for row in manifest["calibration_quota_checks"]
                    if not row["raw_quota_feasible"]
                ],
            },
            indent=2,
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()

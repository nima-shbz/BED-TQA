"""Shared seven-detector bank used by every evaluated policy."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping
from dataclasses import dataclass, field, replace
from typing import Any

from .cells import CellRef
from .detector_agents import (
    AbbreviationInvestigator,
    EmbeddedValueInvestigator,
    MisfieldedValueInvestigator,
    MissingValueInvestigator,
    SynonymInvestigator,
    SyntaxViolationInvestigator,
    ValueCorruptionInvestigator,
    entity_representation_embedding_cache,
)
from .detector_support import (
    DenoiseConfig,
    DisabledLLMGateway,
    LLMGateway,
    ProbeCallLedger,
    StepContext,
    TableData,
    detector_call_context,
)
from .entries import entry_id, iter_tables
from .policy_types import (
    DetectionFinding,
    PlanRole,
    ProbeCandidate,
    ProbeRecord,
    ProbeStatus,
)
from .profiling import ColumnProfile, StructuralType, profile_entry
from .semantic_eligibility import attribute_eligibility
from .taxonomy import ErrorType

LEGACY_CATEGORY: Mapping[ErrorType, str] = {
    ErrorType.MISSING_VALUE: "missing_value",
    ErrorType.TYPOGRAPHICAL_CORRUPTION: "value_corruption",
    ErrorType.FORMAT_SYNTAX_INCONSISTENCY: "syntax_violation",
    ErrorType.MISFIELDED_VALUE: "misfielded_value",
    ErrorType.SYNONYMOUS_REPRESENTATION: "entity_representation_synonym",
    ErrorType.ABBREVIATED_REPRESENTATION: "entity_representation_abbreviation",
    ErrorType.EMBEDDED_VALUE: "entity_representation_embedded",
}


DEFAULT_FINDING_CONFIDENCE: Mapping[ErrorType, float] = {
    ErrorType.MISSING_VALUE: 0.97,
    ErrorType.TYPOGRAPHICAL_CORRUPTION: 0.90,
    ErrorType.FORMAT_SYNTAX_INCONSISTENCY: 0.80,
    ErrorType.MISFIELDED_VALUE: 0.85,
    ErrorType.SYNONYMOUS_REPRESENTATION: 0.68,
    ErrorType.ABBREVIATED_REPRESENTATION: 0.74,
    ErrorType.EMBEDDED_VALUE: 0.80,
}


DEFAULT_THRESHOLDS: Mapping[ErrorType, float] = {error_type: 0.5 for error_type in ErrorType}


def _agents() -> dict[ErrorType, Any]:
    return {
        ErrorType.MISSING_VALUE: MissingValueInvestigator(),
        ErrorType.TYPOGRAPHICAL_CORRUPTION: ValueCorruptionInvestigator(),
        ErrorType.FORMAT_SYNTAX_INCONSISTENCY: SyntaxViolationInvestigator(),
        ErrorType.MISFIELDED_VALUE: MisfieldedValueInvestigator(),
        ErrorType.SYNONYMOUS_REPRESENTATION: SynonymInvestigator(),
        ErrorType.ABBREVIATED_REPRESENTATION: AbbreviationInvestigator(),
        ErrorType.EMBEDDED_VALUE: EmbeddedValueInvestigator(),
    }


@dataclass
class InMemoryProbeCache:
    records: dict[str, ProbeRecord] = field(default_factory=dict)

    def get(self, key: str) -> ProbeRecord | None:
        return self.records.get(key)

    def put(self, key: str, record: ProbeRecord) -> None:
        self.records[key] = record


@dataclass(frozen=True)
class DetectorBankConfig:
    model_name: str = "gpt-5.4-mini-2026-03-17"
    thresholds: Mapping[ErrorType, float] = field(default_factory=lambda: dict(DEFAULT_THRESHOLDS))
    max_preview_rows: int = 25
    max_rows_per_chunk: int = 200
    misfielded_llm: bool = True
    prompt_version: str = "ported-per-type-detectors-v1+numeric-format-v1+question-anchor-v1"


def fixed_scope_evidence(candidate: ProbeCandidate) -> str:
    """Serialize only the evidence permitted by this fixed-scope context level."""
    if candidate.budget_partition != "e2_v2_fixed_plan_scope":
        return ""
    context = candidate.context
    if context.question is None:
        return ""
    parts = [
        "\n\nQuery context (use only as evidence for the same detection task):",
        "Masked question: " + context.question,
    ]
    if context.plan_role != PlanRole.UNREFERENCED or context.plan_fragment:
        parts += [
            "Column role: " + context.plan_role.value,
            "Redacted plan fragment: " + (context.plan_fragment or ""),
        ]
        if context.literals:
            parts.append("Filter literals for this column: " + json.dumps(
                context.literals, ensure_ascii=False
            ))
    return "\n".join(parts)


class SharedDetectorBank:
    """The exact detector implementation shared by all four policies."""

    def __init__(
        self,
        config: DetectorBankConfig | None = None,
        *,
        gateway: LLMGateway | None = None,
        cache: InMemoryProbeCache | None = None,
    ) -> None:
        self.config = config or DetectorBankConfig()
        self.gateway = gateway or DisabledLLMGateway()
        self.cache = cache or InMemoryProbeCache()
        self.embedding_cache: dict[tuple[str, str], list[float]] = {}
        self.agents = _agents()
        self._profiled_entry: dict[str, Any] | None = None
        self._profiles: dict[tuple[str, str], ColumnProfile] = {}
        self._table_widths: dict[str, int] = {}

    def _profiles_and_widths(
        self, entry: dict[str, Any]
    ) -> tuple[dict[tuple[str, str], ColumnProfile], dict[str, int]]:
        """Profile an entry once per bank without changing detector decisions."""

        if self._profiled_entry is not entry:
            self._profiles = profile_entry(entry)
            self._table_widths = {
                table_name: len(table["table_columns"])
                for table_name, table in iter_tables(entry)
            }
            self._profiled_entry = entry
        return self._profiles, self._table_widths

    def applicability(
        self,
        entry: dict[str, Any],
        table: str,
        column: str,
        detector: ErrorType,
    ) -> tuple[bool, str]:
        profiles, table_widths = self._profiles_and_widths(entry)
        profile = profiles.get((table, column))
        if profile is None:
            return False, "unknown_column"
        return self._profile_applicability(
            profile,
            table_column_count=table_widths[table],
            detector=detector,
        )

    @staticmethod
    def _profile_applicability(
        profile: ColumnProfile,
        *,
        table_column_count: int,
        detector: ErrorType,
    ) -> tuple[bool, str]:
        if profile.row_count == 0:
            return False, "empty_column"
        if detector is ErrorType.MISSING_VALUE:
            return profile.non_missing_count > 0, "observed_non_missing_values"
        if detector is ErrorType.TYPOGRAPHICAL_CORRUPTION:
            applicable = profile.non_missing_count >= 4 and profile.structural_type in {
                StructuralType.CATEGORICAL,
                StructuralType.FREE_TEXT,
            }
            return applicable, "text_column_with_frequency_evidence"
        if detector is ErrorType.FORMAT_SYNTAX_INCONSISTENCY:
            applicable = profile.non_missing_count >= 4 and (
                profile.dominant_format is not None
                or profile.structural_type
                in {StructuralType.DATE, StructuralType.NUMERIC, StructuralType.IDENTIFIER}
            )
            return applicable, "structured_column_with_format_evidence"
        if detector is ErrorType.MISFIELDED_VALUE:
            applicable = profile.row_count >= 3 and table_column_count >= 2
            return applicable, "multi_column_rows_support_swap_evidence"
        if detector in {
            ErrorType.SYNONYMOUS_REPRESENTATION,
            ErrorType.ABBREVIATED_REPRESENTATION,
        }:
            decision = attribute_eligibility(profile, detector)
            return decision.eligible, decision.reasons[0]
        if detector is ErrorType.EMBEDDED_VALUE:
            applicable = (
                profile.non_missing_count >= 3
                and profile.structural_type != StructuralType.FREE_TEXT
            )
            return applicable, "majority_atomic_column"
        raise AssertionError(f"unhandled detector {detector}")

    def full_applicable_probe_count(self, entry: dict[str, Any]) -> int:
        """Count table-wide applicable column/detector pairs from one profile pass."""

        profiles, table_widths = self._profiles_and_widths(entry)
        return sum(
            self._profile_applicability(
                profile,
                table_column_count=table_widths[table],
                detector=detector,
            )[0]
            for (table, _), profile in profiles.items()
            for detector in ErrorType
        )

    def _table(self, entry: dict[str, Any], table_name: str) -> TableData:
        for name, table in iter_tables(entry):
            if name == table_name:
                return TableData(
                    table_name=name,
                    columns=[str(column) for column in table["table_columns"]],
                    rows=[list(row) for row in table["table_content"]],
                    entry_id=entry_id(entry),
                )
        raise KeyError(table_name)

    def _cache_key(self, entry: dict[str, Any], candidate: ProbeCandidate) -> str:
        table = self._table(entry, candidate.key.table)
        column_index = table.columns.index(candidate.key.column)
        values = [row[column_index] for row in table.rows]
        payload = {
            "physical_source": candidate.key.physical_source,
            "table": candidate.key.table,
            "column": candidate.key.column,
            "detector": candidate.key.detector.value,
            "context": {
                "question": candidate.context.question,
                "plan_fragment": candidate.context.plan_fragment,
                "plan_role": candidate.context.plan_role.value,
                "literals": candidate.context.literals,
                "question_value_mentions": candidate.context.question_value_mentions,
            },
            "values": values,
            "model": self.config.model_name,
            "prompt_version": self.config.prompt_version,
        }
        if candidate.budget_partition == "e2_v2_fixed_plan_scope":
            payload["e2_prompt_version"] = "visible-context-v1"
            payload["evidence"] = fixed_scope_evidence(candidate)
        serialized = json.dumps(payload, sort_keys=True, ensure_ascii=False, default=str)
        return hashlib.sha256(serialized.encode()).hexdigest()

    def run_probe(self, entry: dict[str, Any], candidate: ProbeCandidate) -> ProbeRecord:
        if not candidate.applicable:
            return ProbeRecord(candidate=candidate, status=ProbeStatus.INAPPLICABLE)
        cache_key = self._cache_key(entry, candidate)
        cached = self.cache.get(cache_key)
        if cached is not None:
            return replace(cached, candidate=candidate, cache_hit=True, cache_key=cache_key)

        table = self._table(entry, candidate.key.table)
        processed = tuple(
            CellRef(table.table_name, candidate.key.column, row_index)
            for row_index in range(len(table.rows))
        )
        context = candidate.context
        # A plan-aware policy may carry both sources.  Prefer the same
        # question-derived anchor used by Question-only, while retaining plan
        # literals and fragments in the auditable context.  Fall back to a plan
        # literal when the question linker produced no value mention.
        question_values = tuple(dict.fromkeys(context.question_value_mentions))
        plan_values = tuple(dict.fromkeys(context.literals))
        values = question_values or plan_values
        step_context = None
        if context.question is not None:
            step_context = StepContext(
                question=context.question,
                sql_fragment=context.plan_fragment or "",
                step_type=context.plan_role.value,
                filter_literals={(candidate.key.table, candidate.key.column): values[0]}
                if values
                else {},
                value_evidence_source=(
                    "question_mention" if question_values else "plan_literal"
                ),
            )
        legacy_config = DenoiseConfig(
            model_name=self.config.model_name,
            max_preview_rows=self.config.max_preview_rows,
            step_context=step_context,
            investigator_categories=[LEGACY_CATEGORY[candidate.key.detector]],
            misfielded_llm=self.config.misfielded_llm,
        )
        ledger = ProbeCallLedger()
        try:
            raw_findings = []
            processed_chunks = []
            chunk_usage = []
            chunk_size = max(1, self.config.max_rows_per_chunk)
            for start in range(0, len(table.rows), chunk_size):
                stop = min(start + chunk_size, len(table.rows))
                chunk = TableData(
                    table_name=table.table_name,
                    columns=table.columns,
                    rows=table.rows[start:stop],
                    entry_id=table.entry_id,
                )
                processed_chunks.append(tuple(range(start, stop)))
                current_ledger = ProbeCallLedger()
                try:
                    with (
                        detector_call_context(
                            self.gateway, current_ledger, prompt_suffix=fixed_scope_evidence(candidate)
                        ),
                        entity_representation_embedding_cache(self.embedding_cache),
                    ):
                        current_findings = self.agents[candidate.key.detector].investigate(
                            chunk, candidate.key.column, legacy_config
                        )
                finally:
                    ledger.add(current_ledger.usage)
                    ledger.failures.extend(current_ledger.failures)
                    ledger.traces.extend(current_ledger.traces)
                    chunk_usage.append(current_ledger.usage)
                for finding in current_findings:
                    raw_findings.append(
                        replace(
                            finding,
                            row_indices=[start + row for row in finding.row_indices],
                        )
                    )
            threshold = float(self.config.thresholds[candidate.key.detector])
            findings = []
            for finding in raw_findings:
                if finding.column != candidate.key.column:
                    continue
                confidence = (
                    DEFAULT_FINDING_CONFIDENCE[candidate.key.detector]
                    if finding.confidence is None
                    else min(1.0, max(0.0, float(finding.confidence)))
                )
                if confidence < threshold:
                    continue
                for row in sorted(set(finding.row_indices)):
                    if 0 <= row < len(table.rows):
                        findings.append(
                            DetectionFinding(
                                cell=CellRef(table.table_name, candidate.key.column, row),
                                error_type=candidate.key.detector,
                                confidence=confidence,
                                detector=candidate.key.detector,
                                description=finding.description,
                            )
                        )
            record = ProbeRecord(
                candidate=candidate,
                status=(ProbeStatus.FAILED if ledger.failures else ProbeStatus.EXECUTED),
                findings=tuple(findings),
                usage=ledger.usage,
                processed_cells=processed,
                processed_chunks=tuple(processed_chunks),
                chunk_usage=tuple(chunk_usage),
                cache_key=cache_key,
                error=(
                    "; ".join(f"{failure.kind}: {failure.message}" for failure in ledger.failures)
                    if ledger.failures
                    else None
                ),
                call_failures=tuple(ledger.failures),
                call_traces=tuple(ledger.traces),
            )
        except Exception as error:  # noqa: BLE001 - isolate and account for probe failure
            record = ProbeRecord(
                candidate=candidate,
                status=ProbeStatus.FAILED,
                usage=ledger.usage,
                processed_cells=processed,
                processed_chunks=tuple(processed_chunks),
                chunk_usage=tuple(chunk_usage),
                cache_key=cache_key,
                error=f"{type(error).__name__}: {error}",
                call_failures=tuple(ledger.failures),
                call_traces=tuple(ledger.traces),
            )
        self.cache.put(cache_key, record)
        return record

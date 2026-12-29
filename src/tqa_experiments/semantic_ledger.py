"""Schema and validation for frozen synonym/abbreviation candidate ledgers."""

from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum
from typing import Any, Mapping

from .cells import CellRef
from .corruptions import SemanticVariant
from .taxonomy import ErrorType


class BenchmarkFamily(StrEnum):
    PRIMARY_BALANCED = "primary_balanced"
    CONTEXT_LEVERAGE = "context_leverage"


class DifficultyStratum(StrEnum):
    EASY_CONTEXT_INDEPENDENT = "easy_context_independent"
    HARD_CONTEXT_RESOLVABLE = "hard_context_resolvable"
    UNRESOLVED_OR_INVALID = "unresolved_or_invalid"


class ContextMode(StrEnum):
    DATA_ONLY = "data_only"
    QUESTION_SCHEMA = "question_schema"
    PLAN_COLUMNS = "plan_columns"
    PLAN_COLUMNS_LITERALS = "plan_columns_literals"


@dataclass(frozen=True)
class ScreenResult:
    mode: ContextMode
    identifies_relation: bool
    identifies_erroneous_direction: bool
    confidence: float
    rationale: str
    model_id: str
    prompt_version: str

    def __post_init__(self) -> None:
        if not 0.0 <= self.confidence <= 1.0:
            raise ValueError("screen confidence must lie in [0,1]")
        if not self.rationale or not self.model_id or not self.prompt_version:
            raise ValueError("screen results require rationale, model, and prompt provenance")


@dataclass(frozen=True)
class SemanticLedgerRecord:
    entry_id: str
    dataset: str
    cell: CellRef
    error_type: ErrorType
    clean_value: str
    candidate_value: str
    benchmark_family: BenchmarkFamily
    generator_model_id: str
    generator_prompt_version: str
    generator_seed: int
    semantic_validated: bool
    semantic_validator_id: str
    semantic_validation_evidence: str
    screens: tuple[ScreenResult, ...]
    difficulty_stratum: DifficultyStratum
    difficulty_used_for_selection: bool
    question_or_plan_used_for_generation: bool
    accepted: bool
    rejection_reasons: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if self.error_type not in {
            ErrorType.SYNONYMOUS_REPRESENTATION,
            ErrorType.ABBREVIATED_REPRESENTATION,
        }:
            raise ValueError("ledger supports synonym and abbreviation records only")
        if not all(
            (
                self.entry_id,
                self.dataset,
                self.clean_value,
                self.candidate_value,
                self.generator_model_id,
                self.generator_prompt_version,
                self.semantic_validator_id,
                self.semantic_validation_evidence,
            )
        ):
            raise ValueError("ledger record is missing required provenance")
        modes = [screen.mode for screen in self.screens]
        if len(modes) != len(set(modes)):
            raise ValueError("a ledger record may have at most one screen per context mode")
        if self.benchmark_family is BenchmarkFamily.PRIMARY_BALANCED:
            if self.question_or_plan_used_for_generation:
                raise ValueError("primary generation may not use question or plan information")
            if self.difficulty_used_for_selection:
                raise ValueError("primary test candidates may not be selected by measured context lift")
        if (
            self.benchmark_family is BenchmarkFamily.CONTEXT_LEVERAGE
            and self.difficulty_stratum is DifficultyStratum.HARD_CONTEXT_RESOLVABLE
        ):
            by_mode = {screen.mode: screen for screen in self.screens}
            data_only = by_mode.get(ContextMode.DATA_ONLY)
            full_context = by_mode.get(ContextMode.PLAN_COLUMNS_LITERALS)
            if data_only is None or full_context is None:
                raise ValueError("hard context-resolvable records require endpoint screens")
            if data_only.identifies_erroneous_direction:
                raise ValueError("hard context-resolvable record is already resolved data-only")
            if not (
                full_context.identifies_relation
                and full_context.identifies_erroneous_direction
            ):
                raise ValueError("full context does not resolve the hard candidate")
        if self.accepted and (not self.semantic_validated or self.rejection_reasons):
            raise ValueError("accepted records must pass semantic validation without rejections")
        ratio = len(self.candidate_value.strip()) / max(len(self.clean_value.strip()), 1)
        if (
            self.accepted
            and self.error_type is ErrorType.ABBREVIATED_REPRESENTATION
            and ratio >= 0.75
        ):
            raise ValueError("accepted abbreviation must be meaningfully shorter than clean value")
        if (
            self.accepted
            and self.error_type is ErrorType.SYNONYMOUS_REPRESENTATION
            and ratio < 0.75
        ):
            raise ValueError("accepted synonym cannot be abbreviation-like")
        if (
            self.difficulty_stratum is DifficultyStratum.UNRESOLVED_OR_INVALID
            and self.accepted
        ):
            raise ValueError("unresolved or invalid records cannot be accepted")

    def as_variant(self) -> SemanticVariant:
        if not self.accepted:
            raise ValueError("only accepted ledger records can become injected variants")
        return SemanticVariant(
            entry_id=self.entry_id,
            cell=self.cell,
            error_type=self.error_type,
            clean_value=self.clean_value,
            candidate_value=self.candidate_value,
            generator_id=(
                f"{self.generator_model_id}:{self.generator_prompt_version}:"
                f"seed={self.generator_seed}"
            ),
            semantic_validated=self.semantic_validated,
            validation_evidence=(
                f"{self.semantic_validator_id}:"
                f"{self.semantic_validation_evidence}"
            ),
        )

    @classmethod
    def from_mapping(cls, row: Mapping[str, Any]) -> "SemanticLedgerRecord":
        return cls(
            entry_id=str(row["entry_id"]),
            dataset=str(row["dataset"]),
            cell=CellRef(
                table=str(row["table"]),
                column=str(row["column"]),
                row=int(row["row"]),
            ),
            error_type=ErrorType(str(row["error_type"])),
            clean_value=str(row["clean_value"]),
            candidate_value=str(row["candidate_value"]),
            benchmark_family=BenchmarkFamily(str(row["benchmark_family"])),
            generator_model_id=str(row["generator_model_id"]),
            generator_prompt_version=str(row["generator_prompt_version"]),
            generator_seed=int(row["generator_seed"]),
            semantic_validated=bool(row["semantic_validated"]),
            semantic_validator_id=str(row["semantic_validator_id"]),
            semantic_validation_evidence=str(row["semantic_validation_evidence"]),
            screens=tuple(
                ScreenResult(
                    mode=ContextMode(str(screen["mode"])),
                    identifies_relation=bool(screen["identifies_relation"]),
                    identifies_erroneous_direction=bool(
                        screen["identifies_erroneous_direction"]
                    ),
                    confidence=float(screen["confidence"]),
                    rationale=str(screen["rationale"]),
                    model_id=str(screen["model_id"]),
                    prompt_version=str(screen["prompt_version"]),
                )
                for screen in row.get("screens", [])
            ),
            difficulty_stratum=DifficultyStratum(str(row["difficulty_stratum"])),
            difficulty_used_for_selection=bool(row["difficulty_used_for_selection"]),
            question_or_plan_used_for_generation=bool(
                row["question_or_plan_used_for_generation"]
            ),
            accepted=bool(row["accepted"]),
            rejection_reasons=tuple(map(str, row.get("rejection_reasons", []))),
        )

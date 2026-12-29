"""Frozen seven-type error taxonomy and policy-routing groups."""

from __future__ import annotations

from enum import StrEnum


class ErrorType(StrEnum):
    MISSING_VALUE = "missing_value"
    TYPOGRAPHICAL_CORRUPTION = "typographical_corruption"
    FORMAT_SYNTAX_INCONSISTENCY = "format_syntax_inconsistency"
    MISFIELDED_VALUE = "misfielded_value"
    SYNONYMOUS_REPRESENTATION = "synonymous_representation"
    ABBREVIATED_REPRESENTATION = "abbreviated_representation"
    EMBEDDED_VALUE = "embedded_value"


STRUCTURAL_TYPES = frozenset(
    {
        ErrorType.MISSING_VALUE,
        ErrorType.TYPOGRAPHICAL_CORRUPTION,
        ErrorType.FORMAT_SYNTAX_INCONSISTENCY,
        ErrorType.MISFIELDED_VALUE,
    }
)

CONTEXT_SENSITIVE_TYPES = frozenset(
    {
        ErrorType.SYNONYMOUS_REPRESENTATION,
        ErrorType.ABBREVIATED_REPRESENTATION,
        ErrorType.EMBEDDED_VALUE,
    }
)

ALL_ERROR_TYPES = tuple(ErrorType)

"""Deterministic column profiles used by source screening and candidate generation."""

from __future__ import annotations

import re
from dataclasses import dataclass
from enum import StrEnum
from statistics import mean
from typing import Any

from .corruptions import is_missing
from .entries import iter_tables


class StructuralType(StrEnum):
    NUMERIC = "numeric"
    DATE = "date"
    CATEGORICAL = "categorical"
    IDENTIFIER = "identifier"
    FREE_TEXT = "free_text"


class SemanticType(StrEnum):
    PERSON_NAME = "person_name"
    ORGANIZATION = "organization"
    LOCATION = "location"
    CODE = "code"
    ADDRESS = "address"
    AMOUNT = "amount"
    PERCENTAGE = "percentage"
    DATE = "date"
    PHONE = "phone"
    STATUS = "status"
    TIME = "time"
    IDENTIFIER = "identifier"
    POSTAL_CODE = "postal_code"
    MEASUREMENT = "measurement"
    DESCRIPTION = "description"
    GENERAL = "general"


@dataclass(frozen=True)
class ColumnProfile:
    table: str
    column: str
    structural_type: StructuralType
    semantic_type: SemanticType
    row_count: int
    non_missing_count: int
    distinct_count: int
    distinct_ratio: float
    average_text_length: float
    dominant_format: str | None
    semantic_label: str | None = None


def _numeric(value: Any) -> bool:
    if isinstance(value, bool):
        return False
    if isinstance(value, int | float):
        return True
    if not isinstance(value, str) or not value.strip():
        return False
    try:
        float(value.replace(",", "").replace("$", "").strip())
        return True
    except ValueError:
        return False


def recognized_format(
    value: Any,
    semantic_type: SemanticType | None = None,
) -> str | None:
    from .corruptions import _format_semantics

    parsed = _format_semantics(value)
    if parsed is None:
        return None
    kind, _canonical = parsed
    if kind == "structured_code" and semantic_type not in {
        SemanticType.CODE,
        SemanticType.IDENTIFIER,
        SemanticType.POSTAL_CODE,
    }:
        return None
    return kind


def _semantic_type(column: str) -> SemanticType:
    name = re.sub(r"[^a-z0-9]+", "_", column.casefold()).strip("_")
    rules = (
        (r"(^|_)(id|identifier|uuid|key)($|_)", SemanticType.IDENTIFIER),
        (r"(^|_)(phone|telephone|mobile|fax)($|_)", SemanticType.PHONE),
        (r"(^|_)(date|day|month|year|dob)($|_)", SemanticType.DATE),
        (r"(^|_)(time|timestamp|duration)($|_)", SemanticType.TIME),
        (r"(^|_)(percent|percentage|rate|ratio|share)($|_)", SemanticType.PERCENTAGE),
        (r"(^|_)(amount|price|cost|salary|revenue|fee|total|balance)($|_)", SemanticType.AMOUNT),
        (r"(^|_)(weight|height|length|distance|volume|temperature|measurement|unit)($|_)", SemanticType.MEASUREMENT),
        (r"(^|_)(postal|zip|postcode)($|_)", SemanticType.POSTAL_CODE),
        (r"(^|_)(address|street|postal|zip)($|_)", SemanticType.ADDRESS),
        (r"(^|_)(country|city|state|location|region|province|county)($|_)", SemanticType.LOCATION),
        (r"(^|_)(status|state|result|decision|category|type|class|role|job|position|condition|kind|level|priority|outcome|genre|medium)($|_)", SemanticType.STATUS),
        (r"(^|_)(company|organization|organisation|institution|agency|school|university|department|dept|faculty)($|_)", SemanticType.ORGANIZATION),
        (r"(^|_)(first_?name|last_?name|middle_?name|full_?name|firstname|lastname|middlename|fullname|person_?name|forename|surname|fname|lname|author|director|employee|customer)($|_)", SemanticType.PERSON_NAME),
        (r"(^|_)(code|abbr|abbreviation)($|_)", SemanticType.CODE),
        (r"(^|_)(description|remark|comment|note|text|summary)($|_)", SemanticType.DESCRIPTION),
    )
    for pattern, semantic_type in rules:
        if re.search(pattern, name):
            return semantic_type
    return SemanticType.GENERAL


def _structural_type(
    column: str,
    values: list[Any],
    semantic_type: SemanticType,
) -> tuple[StructuralType, str | None]:
    non_missing = [value for value in values if not is_missing(value)]
    if not non_missing:
        return StructuralType.CATEGORICAL, None
    formats = [recognized_format(value, semantic_type) for value in non_missing]
    formats_present = [value for value in formats if value is not None]
    if formats_present and len(formats_present) / len(non_missing) >= 0.8:
        dominant = min(
            set(formats_present),
            key=lambda value: (-formats_present.count(value), value),
        )
        if dominant == "date":
            return StructuralType.DATE, dominant
        if dominant in {"number", "currency", "percentage", "unit"}:
            return StructuralType.NUMERIC, dominant
        return StructuralType.IDENTIFIER, dominant
    if semantic_type in {SemanticType.IDENTIFIER, SemanticType.CODE}:
        return StructuralType.IDENTIFIER, None
    if sum(_numeric(value) for value in non_missing) / len(non_missing) >= 0.9:
        return StructuralType.NUMERIC, None
    text = [str(value) for value in non_missing]
    distinct_ratio = len(set(text)) / len(text)
    average_length = mean(map(len, text))
    if semantic_type is SemanticType.GENERAL and distinct_ratio >= 0.95 and (
        re.search(r"(^|_)(id|key|number|no)($|_)", column.casefold())
        or average_length <= 24
    ):
        return StructuralType.IDENTIFIER, None
    if semantic_type is SemanticType.DESCRIPTION:
        return StructuralType.FREE_TEXT, None
    if semantic_type is SemanticType.GENERAL and (
        average_length >= 40 or (distinct_ratio >= 0.8 and average_length >= 20)
    ):
        return StructuralType.FREE_TEXT, None
    return StructuralType.CATEGORICAL, None


def profile_entry(entry: dict[str, Any]) -> dict[tuple[str, str], ColumnProfile]:
    profiles: dict[tuple[str, str], ColumnProfile] = {}
    column_labels = entry.get("_column_labels", {})
    for table_name, table in iter_tables(entry):
        rows = table["table_content"]
        for column_index, column_value in enumerate(table["table_columns"]):
            column = str(column_value)
            semantic_label = str(column_labels.get(table_name, {}).get(column, column))
            values = [row[column_index] for row in rows]
            semantic_type = _semantic_type(semantic_label)
            structural_type, dominant_format = _structural_type(
                semantic_label, values, semantic_type
            )
            non_missing = [value for value in values if not is_missing(value)]
            distinct = {str(value) for value in non_missing}
            text_lengths = [len(str(value)) for value in non_missing]
            profiles[(table_name, column)] = ColumnProfile(
                table=table_name,
                column=column,
                structural_type=structural_type,
                semantic_type=semantic_type,
                row_count=len(rows),
                non_missing_count=len(non_missing),
                distinct_count=len(distinct),
                distinct_ratio=(len(distinct) / len(non_missing) if non_missing else 0.0),
                average_text_length=(mean(text_lengths) if text_lengths else 0.0),
                dominant_format=dominant_format,
                semantic_label=semantic_label,
            )
    return profiles

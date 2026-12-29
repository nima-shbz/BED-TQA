"""Pure, reversible corruption mechanics for the seven benchmark error types.

This module transforms already-nominated cells. It does not choose benchmark quotas,
roles, or scope strata; those belong to the benchmark allocator. Semantic variants must
come from a separately frozen and validated candidate ledger.
"""

from __future__ import annotations

import copy
import math
import random
import re
from collections.abc import Iterable
from dataclasses import dataclass
from datetime import datetime
from typing import Any

from .cells import CellRef, ChangeRecord
from .entries import cell_value, entry_id, set_cell_value, table_index
from .taxonomy import ErrorType


class CorruptionRejected(ValueError):
    """Raised when a nominated transformation does not satisfy its type contract."""


MISSING_SENTINELS = ("", "N/A", "NULL", "-", "unknown", "-9999")
_MISSING_NORMALIZED = {
    "",
    "n/a",
    "na",
    "null",
    "none",
    "nan",
    "-",
    "--",
    "unknown",
    "?",
    "unavailable",
    "-9999",
}

_QWERTY_ADJACENT: dict[str, str] = {
    "q": "was",
    "w": "qase",
    "e": "wsdr",
    "r": "edft",
    "t": "rfgy",
    "y": "tghu",
    "u": "yhji",
    "i": "ujko",
    "o": "iklp",
    "p": "ol",
    "a": "qwsz",
    "s": "awedxz",
    "d": "serfcx",
    "f": "drtgvc",
    "g": "ftyhbv",
    "h": "gyujnb",
    "j": "huikmn",
    "k": "jiolm",
    "l": "kop",
    "z": "asx",
    "x": "zsdc",
    "c": "xdfv",
    "v": "cfgb",
    "b": "vghn",
    "n": "bhjm",
    "m": "njk",
}

_DATE_ALTERNATIVES: dict[str, tuple[str, ...]] = {
    "%Y-%m-%d": ("%d.%m.%Y", "%d/%m/%Y", "%m-%d-%Y"),
    "%d/%m/%Y": ("%Y-%m-%d", "%d.%m.%Y"),
    "%m/%d/%Y": ("%Y-%m-%d", "%d.%m.%Y"),
    "%d.%m.%Y": ("%Y-%m-%d", "%d/%m/%Y"),
    "%Y/%m/%d": ("%d.%m.%Y", "%Y-%m-%d"),
    "%d-%m-%Y": ("%Y-%m-%d", "%d/%m/%Y"),
    "%m-%d-%Y": ("%Y-%m-%d", "%d.%m.%Y"),
    "%Y-%m-%d %H:%M:%S": ("%d.%m.%Y %H:%M:%S", "%m/%d/%Y %H:%M:%S"),
}


@dataclass(frozen=True)
class SemanticVariant:
    """A frozen candidate generated and adjudicated before benchmark injection."""

    entry_id: str
    cell: CellRef
    error_type: ErrorType
    clean_value: str
    candidate_value: str
    generator_id: str
    semantic_validated: bool
    validation_evidence: str

    def __post_init__(self) -> None:
        if self.error_type not in {
            ErrorType.SYNONYMOUS_REPRESENTATION,
            ErrorType.ABBREVIATED_REPRESENTATION,
            ErrorType.EMBEDDED_VALUE,
        }:
            raise ValueError("semantic variant has a non-semantic error type")
        if not self.generator_id or not self.validation_evidence:
            raise ValueError("semantic variants require generator and validation provenance")


def is_missing(value: Any) -> bool:
    if value is None:
        return True
    return isinstance(value, str) and value.strip().casefold() in _MISSING_NORMALIZED


def typographical_candidate_eligible(value: Any) -> bool:
    """Return whether the canonical typo generator can mutate an indexed value."""

    return (
        isinstance(value, str)
        and 2 <= len(value.strip()) <= 80
        and not is_missing(value)
        and any(len(token) >= 2 for token in re.findall(r"[A-Za-z]+", value))
    )


def _column_values(entry: dict[str, Any], cell: CellRef) -> list[Any]:
    table, columns = table_index(entry)[cell.table]
    column_index = columns[cell.column]
    return [row[column_index] for row in table["table_content"]]


def _record(
    entry: dict[str, Any],
    cell: CellRef,
    error_type: ErrorType,
    clean_value: Any,
    corrupted_value: Any,
    *,
    scope: str | None,
    dependency_role: str | None,
    generator_id: str,
) -> ChangeRecord:
    return ChangeRecord(
        entry_id=entry_id(entry),
        cell=cell,
        error_type=error_type,
        clean_value=clean_value,
        corrupted_value=corrupted_value,
        scope=scope,
        dependency_role=dependency_role,
        generator_id=generator_id,
    )


def missing_value(
    clean_value: Any,
    rng: random.Random,
    sentinels: Iterable[str] = MISSING_SENTINELS,
) -> str:
    if is_missing(clean_value):
        raise CorruptionRejected("cannot inject missing_value into an already-missing cell")
    choices = tuple(value for value in sentinels if value != clean_value)
    if not choices:
        raise CorruptionRejected("no non-identical missing sentinel is available")
    return rng.choice(choices)


def typographical_corruption(clean_value: Any, rng: random.Random) -> str:
    if not isinstance(clean_value, str):
        raise CorruptionRejected("typographical corruption requires a string")
    tokens = re.findall(r"[A-Za-z]+|[^A-Za-z]+", clean_value)
    candidates = [index for index, token in enumerate(tokens) if len(token) >= 2]
    if not candidates:
        raise CorruptionRejected("no word of at least two characters is available")
    token_index = rng.choice(candidates)
    word = tokens[token_index]
    original_word = word
    mutation = rng.choice(("adjacent", "duplicate", "delete", "transpose"))
    if mutation == "adjacent":
        positions = [i for i, char in enumerate(word) if char.casefold() in _QWERTY_ADJACENT]
        if positions:
            position = rng.choice(positions)
            replacement = rng.choice(_QWERTY_ADJACENT[word[position].casefold()])
            if word[position].isupper():
                replacement = replacement.upper()
            word = word[:position] + replacement + word[position + 1 :]
        else:
            mutation = "duplicate"
    if mutation == "duplicate":
        position = rng.randrange(len(word))
        word = word[:position] + word[position] + word[position:]
    elif mutation == "delete":
        position = rng.randrange(len(word))
        word = word[:position] + word[position + 1 :]
    elif mutation == "transpose":
        position = rng.randrange(len(word) - 1)
        word = word[:position] + word[position + 1] + word[position] + word[position + 2 :]
    tokens[token_index] = word
    corrupted = "".join(tokens)
    if corrupted == clean_value:
        # Transposing identical adjacent characters (for example ``AA``) is a
        # no-op. Fall back to deletion so every nominated cell is changed.
        position = rng.randrange(len(original_word))
        tokens[token_index] = original_word[:position] + original_word[position + 1 :]
        corrupted = "".join(tokens)
    if corrupted == clean_value:
        raise CorruptionRejected("typographical transformation was a no-op")
    return corrupted


def _parse_date(value: str) -> tuple[datetime, str] | None:
    for source_format in _DATE_ALTERNATIVES:
        try:
            return datetime.strptime(value.strip(), source_format), source_format  # noqa: DTZ007
        except ValueError:
            continue
    return None


_CURRENCY_CODES = {"$": "USD", "€": "EUR", "£": "GBP"}
_CURRENCY_RE = re.compile(
    r"^\s*(?:(USD|EUR|GBP)|([$€£]))?\s*"
    r"([-+]?\d{1,3}(?:,\d{3})*(?:\.\d+)?|[-+]?\d+(?:\.\d+)?)\s*$",
    re.IGNORECASE,
)
_PERCENT_RE = re.compile(r"^\s*([-+]?\d+(?:\.\d+)?)\s*%\s*$")
_UNIT_RE = re.compile(r"^\s*([-+]?\d+(?:\.\d+)?)\s*([A-Za-z]{1,8})\s*$")


def _plain_number(value: Any) -> float | None:
    if isinstance(value, bool):
        return None
    if isinstance(value, int | float):
        return float(value)
    if not isinstance(value, str):
        return None
    stripped = value.strip()
    if not re.fullmatch(r"[-+]?\d{1,3}(?:,\d{3})*(?:\.\d+)?|[-+]?\d+(?:\.\d+)?", stripped):
        return None
    try:
        return float(stripped.replace(",", ""))
    except ValueError:
        return None


def _format_semantics(value: Any) -> tuple[str, Any] | None:
    if isinstance(value, str):
        parsed_date = _parse_date(value)
        if parsed_date is not None:
            return "date", parsed_date[0]
        digits = re.sub(r"\D", "", re.split(r"[xX]", value)[0])
        if len(digits) == 10 and (
            re.fullmatch(r"\(\d{3}\) ?\d{3}-\d{4}", value.strip())
            or re.fullmatch(r"\d{3}-\d{3}-\d{4}", value.strip())
            or re.fullmatch(r"\d{3}\.\d{3}\.\d{4}", value.strip())
        ):
            return "phone", digits
        percent = _PERCENT_RE.fullmatch(value)
        if percent:
            return "percentage", float(percent.group(1)) / 100.0
        currency = _CURRENCY_RE.fullmatch(value)
        if currency and (currency.group(1) or currency.group(2)):
            marker = (currency.group(1) or _CURRENCY_CODES[currency.group(2)]).upper()
            return "currency", (marker, float(currency.group(3).replace(",", "")))
        unit = _UNIT_RE.fullmatch(value)
        if unit:
            return "unit", (float(unit.group(1)), unit.group(2).casefold())
    number = _plain_number(value)
    if number is not None:
        return "number", number
    if isinstance(value, str):
        compact = re.sub(r"[-_/ .]", "", value.strip())
        if (
            4 <= len(compact) <= 24
            and compact.isalnum()
            and any(character.isalpha() for character in compact)
            and any(character.isdigit() for character in compact)
        ):
            return "structured_code", compact.casefold()
    return None


def format_equivalent(clean_value: Any, corrupted_value: Any) -> bool:
    """Return whether two different surface forms encode the same atomic value."""
    clean = _format_semantics(clean_value)
    corrupted = _format_semantics(corrupted_value)
    if clean is None or corrupted is None:
        return False
    clean_kind, clean_canonical = clean
    corrupt_kind, corrupt_canonical = corrupted
    numeric_kinds = {"number", "percentage"}
    if clean_kind in numeric_kinds and corrupt_kind in numeric_kinds:
        return math.isclose(float(clean_canonical), float(corrupt_canonical), rel_tol=1e-12)
    if clean_kind != corrupt_kind:
        return False
    if clean_kind == "currency":
        clean_code, clean_number = clean_canonical
        corrupt_code, corrupt_number = corrupt_canonical
        return clean_code == corrupt_code and math.isclose(
            float(clean_number), float(corrupt_number), rel_tol=1e-12
        )
    if clean_kind == "unit":
        clean_number, clean_unit = clean_canonical
        corrupt_number, corrupt_unit = corrupt_canonical
        return clean_unit == corrupt_unit and math.isclose(
            float(clean_number), float(corrupt_number), rel_tol=1e-12
        )
    return clean_canonical == corrupt_canonical


def format_syntax_inconsistency(clean_value: Any, rng: random.Random) -> str:
    parsed = _parse_date(clean_value) if isinstance(clean_value, str) else None
    if parsed is not None:
        date_value, source_format = parsed
        alternatives = list(_DATE_ALTERNATIVES[source_format])
        rng.shuffle(alternatives)
        for target_format in alternatives:
            corrupted = date_value.strftime(target_format)
            if format_equivalent(clean_value, corrupted):
                return corrupted

    serialized = str(clean_value).strip()
    digits = re.sub(r"\D", "", re.split(r"[xX]", serialized)[0])
    phone_shapes = (
        re.fullmatch(r"\(\d{3}\) ?\d{3}-\d{4}", serialized),
        re.fullmatch(r"\d{3}-\d{3}-\d{4}", serialized),
        re.fullmatch(r"\d{3}\.\d{3}\.\d{4}", serialized),
    )
    if len(digits) == 10 and any(phone_shapes):
        alternatives = (
            f"({digits[:3]}) {digits[3:6]}-{digits[6:]}",
            f"{digits[:3]}-{digits[3:6]}-{digits[6:]}",
            f"{digits[:3]}.{digits[3:6]}.{digits[6:]}",
        )
        choices = tuple(value for value in alternatives if value != serialized)
        corrupted = rng.choice(choices)
        if format_equivalent(clean_value, corrupted):
            return corrupted

    percent = _PERCENT_RE.fullmatch(serialized)
    if percent:
        corrupted = f"{float(percent.group(1)) / 100:g}"
        if format_equivalent(clean_value, corrupted):
            return corrupted

    currency = _CURRENCY_RE.fullmatch(serialized)
    if currency and (currency.group(1) or currency.group(2)):
        code = (currency.group(1) or _CURRENCY_CODES[currency.group(2)]).upper()
        amount = float(currency.group(3).replace(",", ""))
        symbol = next((symbol for symbol, name in _CURRENCY_CODES.items() if name == code), None)
        alternatives = [f"{code} {amount:,.2f}", f"{code} {amount:.2f}"]
        if symbol:
            alternatives.append(f"{symbol}{amount:,.2f}")
        choices = tuple(value for value in alternatives if value != serialized)
        corrupted = rng.choice(choices)
        if format_equivalent(clean_value, corrupted):
            return corrupted

    unit = _UNIT_RE.fullmatch(serialized)
    if unit:
        separator = "" if re.search(r"\s", serialized) else " "
        corrupted = f"{unit.group(1)}{separator}{unit.group(2)}"
        if format_equivalent(clean_value, corrupted):
            return corrupted

    number = _plain_number(clean_value)
    if number is not None:
        if isinstance(clean_value, int) or (
            isinstance(clean_value, str) and re.fullmatch(r"[-+]?\d+", serialized)
        ):
            corrupted = f"{number:.2f}"
        elif abs(number) >= 1000:
            corrupted = f"{number:,.3f}"
        else:
            corrupted = f"{number:.4f}"
        if corrupted != serialized and format_equivalent(clean_value, corrupted):
            return corrupted

    compact = re.sub(r"[-_/ .]", "", serialized)
    if (
        4 <= len(compact) <= 24
        and compact.isalnum()
        and any(character.isalpha() for character in compact)
        and any(character.isdigit() for character in compact)
    ):
        boundary = next(
            (
                index
                for index in range(1, len(compact))
                if compact[index - 1].isalpha() != compact[index].isalpha()
            ),
            len(compact) // 2,
        )
        separator = rng.choice(("-", "/", "_"))
        corrupted = compact[:boundary] + separator + compact[boundary:]
        if corrupted != serialized and format_equivalent(clean_value, corrupted):
            return corrupted

    raise CorruptionRejected("value has no supported semantics-preserving format transformation")


def validate_semantic_variant(
    entry: dict[str, Any],
    variant: SemanticVariant,
) -> None:
    clean_value = cell_value(entry, variant.cell)
    if variant.entry_id != entry_id(entry):
        raise CorruptionRejected("variant entry does not match the target entry")
    if str(clean_value) != variant.clean_value:
        raise CorruptionRejected("variant clean value does not match the target cell")
    candidate = variant.candidate_value.strip()
    original = variant.clean_value.strip()
    if not candidate or candidate.casefold() == original.casefold():
        raise CorruptionRejected("semantic variant must be non-empty and different")
    existing = {
        str(value).strip().casefold()
        for value in _column_values(entry, variant.cell)
        if value is not None
    }
    if candidate.casefold() in existing:
        raise CorruptionRejected("semantic variant collides with an existing column value")

    if variant.error_type is ErrorType.EMBEDDED_VALUE:
        if original.casefold() not in candidate.casefold() or len(candidate) <= len(original) + 2:
            raise CorruptionRejected("embedded value must preserve the atomic value in context")
        return

    if not variant.semantic_validated:
        raise CorruptionRejected("synonym and abbreviation variants require semantic validation")
    ratio = len(candidate) / max(len(original), 1)
    if variant.error_type is ErrorType.SYNONYMOUS_REPRESENTATION and ratio < 0.75:
        raise CorruptionRejected("synonym candidate is abbreviation-like")
    if variant.error_type is ErrorType.ABBREVIATED_REPRESENTATION:
        if ratio >= 0.75:
            raise CorruptionRejected("abbreviation candidate is not meaningfully shorter")


def apply_cell_corruption(
    entry: dict[str, Any],
    cell: CellRef,
    error_type: ErrorType,
    *,
    rng: random.Random,
    variant: SemanticVariant | None = None,
    semantic_collision_reference_entry: dict[str, Any] | None = None,
    scope: str | None = None,
    dependency_role: str | None = None,
) -> tuple[dict[str, Any], ChangeRecord]:
    """Apply one non-misfielded corruption to a deep copy of an entry."""

    if error_type is ErrorType.MISFIELDED_VALUE:
        raise CorruptionRejected("misfielded values require apply_misfielded_swap")
    clean_value = cell_value(entry, cell)
    if error_type is ErrorType.MISSING_VALUE:
        corrupted = missing_value(clean_value, rng)
        generator_id = "missing_sentinel_v1"
    elif error_type is ErrorType.TYPOGRAPHICAL_CORRUPTION:
        corrupted = typographical_corruption(clean_value, rng)
        generator_id = "character_typo_v1"
    elif error_type is ErrorType.FORMAT_SYNTAX_INCONSISTENCY:
        corrupted = format_syntax_inconsistency(clean_value, rng)
        generator_id = "date_phone_reformat_v1"
    elif error_type in {
        ErrorType.SYNONYMOUS_REPRESENTATION,
        ErrorType.ABBREVIATED_REPRESENTATION,
        ErrorType.EMBEDDED_VALUE,
    }:
        if variant is None or variant.error_type is not error_type or variant.cell != cell:
            raise CorruptionRejected("a matching frozen semantic variant is required")
        validate_semantic_variant(
            entry if semantic_collision_reference_entry is None else semantic_collision_reference_entry,
            variant,
        )
        corrupted = variant.candidate_value
        generator_id = variant.generator_id
    else:
        raise CorruptionRejected(f"unsupported error type {error_type}")

    modified = copy.deepcopy(entry)
    set_cell_value(modified, cell, corrupted)
    return modified, _record(
        entry,
        cell,
        error_type,
        clean_value,
        corrupted,
        scope=scope,
        dependency_role=dependency_role,
        generator_id=generator_id,
    )


def apply_misfielded_swap(
    entry: dict[str, Any],
    first: CellRef,
    second: CellRef,
    *,
    scope: str | None = None,
    dependency_role: str | None = None,
) -> tuple[dict[str, Any], tuple[ChangeRecord, ChangeRecord]]:
    """Swap two distinct cells in the same row and record both affected cells."""

    if first.table != second.table or first.row != second.row or first.column == second.column:
        raise CorruptionRejected("misfielded swap requires two columns in the same table row")
    first_value = cell_value(entry, first)
    second_value = cell_value(entry, second)
    if is_missing(first_value) or is_missing(second_value) or first_value == second_value:
        raise CorruptionRejected("misfielded swap requires two distinct non-missing values")

    modified = copy.deepcopy(entry)
    set_cell_value(modified, first, second_value)
    set_cell_value(modified, second, first_value)
    first_record = _record(
        entry,
        first,
        ErrorType.MISFIELDED_VALUE,
        first_value,
        second_value,
        scope=scope,
        dependency_role=dependency_role,
        generator_id=f"same_row_swap_v1:{second.column}",
    )
    second_record = _record(
        entry,
        second,
        ErrorType.MISFIELDED_VALUE,
        second_value,
        first_value,
        scope=scope,
        dependency_role=dependency_role,
        generator_id=f"same_row_swap_v1:{first.column}",
    )
    return modified, (first_record, second_record)

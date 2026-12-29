"""High-precision applicability rules for semantic representation errors.

The benchmark defines applicability over attributes, not merely over cells.  This
module therefore separates the attribute decision from value-level preconditions.
Generation and semantic validation remain later gates: an eligible opportunity is
not yet a validated corruption pair.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any

from .profiling import ColumnProfile, SemanticType, StructuralType
from .taxonomy import ErrorType

ELIGIBILITY_RULE_VERSION = "semantic-attribute-eligibility-v2"

SEMANTIC_REPRESENTATION_TYPES = frozenset(
    {
        ErrorType.SYNONYMOUS_REPRESENTATION,
        ErrorType.ABBREVIATED_REPRESENTATION,
    }
)


@dataclass(frozen=True)
class EligibilityDecision:
    """Auditable applicability verdict with stable machine-readable reasons."""

    eligible: bool
    reasons: tuple[str, ...]

    def __post_init__(self) -> None:
        if not self.reasons:
            raise ValueError("eligibility decisions require at least one reason")


_PERSON_OR_IDENTITY_COLUMN_RE = re.compile(
    r"(^|_)(?:"
    r"first_?name|last_?name|middle_?name|full_?name|person_?name|"
    r"customer_?name|cust_?name|employee_?name|author|director|artist|pilot|"
    r"forename|surname|fname|lname|"
    r"document_?name|song_?name|paper_?name|race_?name|series_?name|"
    r"superhero_?name|power_?name|model|title|venue|stadium|club"
    r")($|_)"
)

_CONTENT_OR_MACHINE_COLUMN_RE = re.compile(
    r"(^|_)(?:description|remark|comment|note|text|summary|paragraph|url|uri|"
    r"details|website|email|tag|identifier|uuid|key|code|number|no|room)($|_)"
)

_GENERIC_NAME_RE = re.compile(r"^name$")

_STANDARD_LOCATION_COLUMN_RE = re.compile(
    r"^(?:country|state|province)(?:_name)?$"
)

_STANDARD_ORGANIZATION_COLUMN_RE = re.compile(
    r"^(?:.*_)?(?:organization|organisation|institution|agency|university|"
    r"department|dept|faculty|company|school)(?:_name)?$"
)

_CONTROLLED_CATEGORY_COLUMN_RE = re.compile(
    r"(^|_)(?:status|result|decision|category|type|class|role|job|position|"
    r"condition|kind|level|priority|outcome|genre|medium)($|_)"
)

_URL_OR_EMAIL_RE = re.compile(r"(?:https?://|www\.|\S+@\S+\.\S+)", re.IGNORECASE)
_COMPACT_CODE_RE = re.compile(r"^[A-Z0-9][A-Z0-9_./-]{1,9}$")
_ORGANIZATION_DESIGNATOR_RE = re.compile(
    r"\b(?:university|college|school|department|faculty|corporation|corp|company|"
    r"limited|ltd|inc|institute|institution|agency|association|organization|"
    r"organisation|bank|party|records)\b",
    re.IGNORECASE,
)

_SHORT_CONTROLLED_LEXICAL_LABELS = frozenset(
    {
        "down",
        "high",
        "in",
        "low",
        "mid",
        "new",
        "no",
        "off",
        "old",
        "on",
        "out",
        "up",
        "win",
        "won",
        "yes",
    }
)


def _normalized_column(column: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", column.casefold()).strip("_")


def _high_cardinality_entity_profile(profile: ColumnProfile) -> bool:
    return profile.distinct_count > 20 and profile.distinct_ratio >= 0.8


def _common_attribute_rejection(profile: ColumnProfile) -> str | None:
    column = _normalized_column(profile.semantic_label or profile.column)
    table = _normalized_column(profile.table)
    if profile.structural_type is not StructuralType.CATEGORICAL:
        return "requires_categorical_attribute"
    if profile.non_missing_count == 0:
        return "attribute_has_no_observed_values"
    if profile.semantic_type in {
        SemanticType.IDENTIFIER,
        SemanticType.CODE,
        SemanticType.POSTAL_CODE,
        SemanticType.DATE,
        SemanticType.TIME,
        SemanticType.PHONE,
        SemanticType.AMOUNT,
        SemanticType.PERCENTAGE,
        SemanticType.MEASUREMENT,
        SemanticType.ADDRESS,
        SemanticType.DESCRIPTION,
    }:
        return "semantic_domain_not_lexical_categorical"
    if _CONTENT_OR_MACHINE_COLUMN_RE.search(column):
        return "content_identifier_or_machine_column"
    if _PERSON_OR_IDENTITY_COLUMN_RE.search(column) or _GENERIC_NAME_RE.fullmatch(column):
        return "identity_bearing_name_or_title_column"
    if profile.semantic_type is SemanticType.PERSON_NAME:
        return "person_name_attribute"
    if re.search(r"(^|_)(?:translation|multilingual|foreign_data)($|_)", table):
        return "multilingual_or_translation_attribute"
    return None


def attribute_eligibility(
    profile: ColumnProfile,
    error_type: ErrorType,
) -> EligibilityDecision:
    """Return whether an error type can meaningfully occur in an attribute."""

    if error_type not in SEMANTIC_REPRESENTATION_TYPES:
        raise ValueError(f"unsupported semantic eligibility type: {error_type}")
    common_rejection = _common_attribute_rejection(profile)
    if common_rejection:
        return EligibilityDecision(False, (common_rejection,))

    column = _normalized_column(profile.semantic_label or profile.column)
    if error_type is ErrorType.SYNONYMOUS_REPRESENTATION:
        if not (
            profile.semantic_type is SemanticType.STATUS
            and _CONTROLLED_CATEGORY_COLUMN_RE.search(column)
        ):
            return EligibilityDecision(
                False, ("synonym_requires_controlled_lexical_category",)
            )
        if _high_cardinality_entity_profile(profile):
            return EligibilityDecision(False, ("high_cardinality_identity_domain",))
        return EligibilityDecision(True, ("controlled_lexical_category",))

    if _STANDARD_LOCATION_COLUMN_RE.search(column):
        domain_reason = "standard_location_abbreviation_domain"
    elif _STANDARD_ORGANIZATION_COLUMN_RE.search(column):
        domain_reason = "standard_organization_abbreviation_domain"
    else:
        return EligibilityDecision(
            False, ("abbreviation_requires_standardized_short_form_domain",)
        )
    if (
        not _STANDARD_LOCATION_COLUMN_RE.search(column)
        and _high_cardinality_entity_profile(profile)
    ):
        return EligibilityDecision(False, ("high_cardinality_identity_domain",))
    return EligibilityDecision(True, (domain_reason,))


def _atomic_lexical_text(value: Any) -> bool:
    return (
        isinstance(value, str)
        and 2 <= len(value.strip()) <= 80
        and any(character.isalpha() for character in value)
        and re.search(r"[A-Za-z]", value) is not None
        and _URL_OR_EMAIL_RE.search(value) is None
    )


def _looks_already_abbreviated(value: str) -> bool:
    stripped = value.strip()
    letters = "".join(character for character in stripped if character.isalpha())
    if not letters:
        return True
    if (
        len(letters) <= 3
        and letters.casefold() not in _SHORT_CONTROLLED_LEXICAL_LABELS
    ):
        return True
    if _COMPACT_CODE_RE.fullmatch(stripped) is not None:
        return True
    if "." in stripped and len(stripped.split()) <= 4:
        return True
    words = re.findall(r"[A-Za-z]+", stripped)
    return len(words) > 1 and all(len(word) <= 3 for word in words)


def value_eligibility(
    value: Any,
    profile: ColumnProfile,
    error_type: ErrorType,
) -> EligibilityDecision:
    """Apply value-level preconditions after an attribute has been approved."""

    attribute = attribute_eligibility(profile, error_type)
    if not attribute.eligible:
        return attribute
    if not _atomic_lexical_text(value):
        return EligibilityDecision(False, ("value_not_atomic_lexical_text",))

    text = str(value).strip()
    words = re.findall(r"[A-Za-z]+", text)
    if _looks_already_abbreviated(text):
        return EligibilityDecision(False, ("clean_value_already_abbreviated_or_code",))
    if "_" in text:
        return EligibilityDecision(False, ("machine_enumeration_token",))
    if any(character.isdigit() for character in text):
        return EligibilityDecision(False, ("value_contains_numeric_or_code_payload",))

    if error_type is ErrorType.SYNONYMOUS_REPRESENTATION:
        if re.fullmatch(r"[A-Za-z][A-Za-z '&/-]*", text) is None:
            return EligibilityDecision(False, ("synonym_value_not_plain_lexical_label",))
        if len(words) > 6 or len(text) > 40:
            return EligibilityDecision(False, ("synonym_value_not_concise_lexical_label",))
        return EligibilityDecision(True, ("synonym_generation_required",))

    column = _normalized_column(profile.semantic_label or profile.column)
    if _STANDARD_LOCATION_COLUMN_RE.search(column) and len("".join(words)) >= 5:
        return EligibilityDecision(True, ("standard_location_long_form",))
    if _STANDARD_ORGANIZATION_COLUMN_RE.search(column):
        department_domain = re.search(r"(?:department|dept|faculty)", column) is not None
        if len(words) >= 2 and (
            department_domain
            or len(words) >= 3
            or _ORGANIZATION_DESIGNATOR_RE.search(text) is not None
        ):
            return EligibilityDecision(True, ("standard_organization_long_form",))
    return EligibilityDecision(False, ("no_meaningful_shortening_precondition",))


def eligibility_policy() -> dict[str, Any]:
    """Serializable rule summary embedded in generated manifests."""

    return {
        "rule_version": ELIGIBILITY_RULE_VERSION,
        "decision_order": ["attribute_applicability", "value_precondition"],
        "synonym": {
            "allowed_attribute_family": "controlled lexical categorical attributes",
            "examples": ["status", "category", "type", "class", "role"],
            "default_exclusions": [
                "person and proper names",
                "entity aliases",
                "locations and organizations",
                "titles and models",
                "free text and descriptions",
                "identifiers and codes",
                "short tokens without an explicit controlled lexical interpretation",
            ],
        },
        "abbreviation": {
            "allowed_attribute_families": [
                "standard country/state/province labels",
                "standard organization/department/institution labels",
            ],
            "direction": "clean long form to corrupted shortened form",
            "default_exclusions": [
                "person initials",
                "arbitrary identity-bearing names",
                "titles and models",
                "free text and descriptions",
                "identifiers, URLs, and already abbreviated clean values",
            ],
        },
        "later_required_gates": [
            "candidate generation",
            "mechanical validation",
            "independent semantic validation",
            "human confirmation and ledger freeze",
        ],
    }

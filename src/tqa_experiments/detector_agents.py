"""Investigator agents — per-error-type, per-column architecture.

Each error category has its own ``ColumnInvestigator``. The orchestrator
(`investigate_table` / `investigate_entry`) iterates every (column × agent)
pair so each agent gets a single column at a time. Agents return
``ErrorFinding`` objects whose ``row_indices`` flag the offending cells.

Some agents are **hybrid** (deterministic + LLM where structure helps):

| Category                     | Agent                              |
|------------------------------|------------------------------------|
| ``syntax_violation``         | hybrid — LLM picks majority format, regex/LLM checks each cell |
| ``missing_value``            | hybrid — deterministic universal sentinels + per-column LLM-discovered sentinels |
| ``value_corruption``         | hybrid — deterministic edit-distance hints + per-column LLM scan over distinct values |

The active registry exposes exactly the seven benchmark categories. Legacy combined
entity-representation helpers remain internal because the synonym and abbreviation
detectors share their low-level utilities.
"""
from __future__ import annotations

import re
import warnings
from collections import Counter
from dataclasses import dataclass, replace
from typing import Protocol

from .detector_support import (
    ERROR_CATEGORIES,
    ColumnSemantics,
    ColumnType,
    DenoiseConfig,
    ErrorFinding,
    TableData,
    _llm_call_json,
    _vlog,
    cosine_similarity,
    detect_column_semantics,
    detect_column_type,
    extract_tables,
    fallback_date_parser,
    get_embeddings,
)


# ─────────────────────────────────────────────────────────────────────────────
# Per-column agent interface
# ─────────────────────────────────────────────────────────────────────────────
class ColumnInvestigator(Protocol):
    """An investigator that examines a single column of a single table."""

    error_category: str  # one of ERROR_CATEGORIES

    def investigate(self, table: TableData, col_name: str,
                    config: DenoiseConfig) -> list[ErrorFinding]:
        ...


# Helper used by every agent
def _col_values(table: TableData, col_name: str) -> tuple[list[str], list[int]]:
    """Return ``(values, row_indices)`` of all cells in *col_name* (as strings)."""
    if col_name not in table.columns:
        return [], []
    col_idx = table.columns.index(col_name)
    values: list[str] = []
    row_idxs: list[int] = []
    for ri, row in enumerate(table.rows):
        v = row[col_idx]
        values.append("" if v is None else str(v))
        row_idxs.append(ri)
    return values, row_idxs


# ═════════════════════════════════════════════════════════════════════════════
# Syntax-Violation Agent
#
# 7-step pipeline per column:
#   0. Derive deterministic signatures (character-class skeleton + parsed kind)
#   1. Structuredness pre-check — abstain on free-text-shaped columns
#   2. LLM picks majority format from a *signature histogram* (not raw values),
#      returning patterns + regex + multi-modal flag + free-text flag
#   3. Validate the regex (anchors, compile, self-consistency, conformity, tightness)
#   4. Per-cell verdict — pattern-set ⟶ regex ⟶ LLM fallback (in that priority)
#   5. Semantic rescuers/strengtheners (dates via dateutil, numeric equivalence,
#      phone via `phonenumbers` if installed)
#   6. Whitespace/case normalisation prior to signature derivation
#   7. Quality gates — abstain when violator share is implausibly large
# ═════════════════════════════════════════════════════════════════════════════
import datetime as _dt
from collections import Counter

try:
    from dateutil import parser as _date_parser
except Exception:  # pragma: no cover - exercised only in minimal environments
    _date_parser = fallback_date_parser

try:
    import phonenumbers as _phonenumbers  # optional
except Exception:                          # pragma: no cover — optional dep
    _phonenumbers = None


# Cells we don't want to count toward the majority format detection. We treat
# these as missing (not a format violation) — the missing-value agent owns them.
_BLANK_TOKENS = {"", "n/a", "na", "null", "none", "nan", "-", "unknown", "?", "--"}


def _looks_blank(v: str) -> bool:
    return v.strip().lower() in _BLANK_TOKENS


# ─── Step 7: thresholds ──────────────────────────────────────────────────────
@dataclass(frozen=True)
class SyntaxThresholds:
    """Tunable knobs for the syntax-violation pipeline."""
    # Step 1 — structuredness gate
    tau_top1_majority:    float = 0.70   # top pattern share to declare structured
    tau_top3_min:         float = 0.40   # top-3 share must reach this for free-text-prone semantics
    min_non_blank:        int   = 4      # below this, abstain entirely
    min_distinct_patterns_for_multi: int = 2

    # Step 3 — regex acceptance
    tau_conformity:       float = 0.60   # regex must match this fraction of non-blanks
    tau_conformity_strong: float = 0.95  # above this, no tightness check needed
    tau_self_consistency: float = 0.80   # regex must hit this fraction of LLM examples_matching
    tau_self_reject:      float = 0.50   # regex must reject this fraction of examples_violating

    # Step 7 — sanity gates
    max_violation_share:  float = 0.40   # if more than this would be flagged, abstain
    min_violation_count:  int   = 1

    # Step 0 — signature
    sample_cap_for_llm:   int   = 40     # max distinct signatures shown to LLM

    # Tier 2 — CODE, STATUS columns require stronger evidence before flagging
    tier2_min_non_blank:      int   = 10   # need more data to trust the majority pattern
    tier2_tau_top1:           float = 0.85 # top pattern must dominate strongly
    tier2_min_conformity_pct: int   = 80   # LLM must be highly confident

    # Universal conformity gate — applied after LLM majority detection
    min_conformity_pct:       int   = 70

    # Tier 1 (DATE/PHONE/TIME) — lower conformity gate to handle combined-corruption
    # datasets where multiple error types degrade the same column concurrently.
    tier1_min_conformity_pct: int   = 35


SYNTAX_THRESHOLDS = SyntaxThresholds()


# ─── Step 0: deterministic signature layer ───────────────────────────────────
# Map each character to a class token. Letters → "A"/"a", digits → "9", every
# other char preserved literally. That gives a coarse "skeleton" we can group on.
def _derive_pattern(s: str) -> str:
    out: list[str] = []
    for ch in s:
        if ch.isdigit():
            out.append("9")
        elif ch.isalpha():
            out.append("A" if ch.isupper() else "a")
        elif ch == " ":
            out.append(" ")
        else:
            out.append(ch)
    return "".join(out)


def _parse_kind(v: str) -> str | None:
    """Best-effort structured kind: int / float / date / time / datetime / phone."""
    s = v.strip()
    if not s:
        return None
    # numeric
    s_num = s.replace(",", "").replace(" ", "")
    try:
        int(s_num)
        return "int"
    except ValueError:
        pass
    try:
        float(s_num)
        return "float"
    except ValueError:
        pass
    # date / time via dateutil — restrict to plausibly-date-shaped strings to
    # avoid catching things like "12" or "May".
    if re.search(r"\d", s) and (re.search(r"[-/.]", s) or re.search(r"\d{4}", s)
                                 or ":" in s):
        try:
            dt = _date_parser.parse(s, fuzzy=False, default=_dt.datetime(2000, 1, 1))
            has_date_chars = bool(re.search(r"[-/.]", s) or re.search(r"\d{4}", s))
            has_time_chars = ":" in s
            if has_date_chars and has_time_chars:
                return "datetime"
            if has_date_chars:
                return "date"
            if has_time_chars:
                return "time"
        except (ValueError, OverflowError):
            pass
    # phone (only if library present, else skip)
    if _phonenumbers is not None and re.search(r"\d{6,}", s):
        try:
            num = _phonenumbers.parse(s, None)
            if _phonenumbers.is_possible_number(num):
                return "phone"
        except _phonenumbers.NumberParseException:
            pass
    return None


# ─── Step 6: case / whitespace normalisation ─────────────────────────────────
def _normalize_for_signature(v: str, semantics: ColumnSemantics) -> str:
    """Lightweight pre-processing before pattern derivation.

    Collapses whitespace runs and (for case-insensitive semantics) lowercases
    the value, so that minor stylistic noise doesn't fragment the histogram.
    """
    v = v.strip()
    v = re.sub(r"\s+", " ", v)
    if semantics in {ColumnSemantics.CODE, ColumnSemantics.ID,
                     ColumnSemantics.STATUS}:
        # Case is *meaningful* for codes (e.g. "USD" vs "usd"); keep as-is.
        return v
    return v


@dataclass
class _SignatureSummary:
    n_total:        int                          # non-blank cells
    pattern_counts: Counter                      # skeleton → count
    kind_counts:    Counter                      # _parse_kind result → count
    length_counts:  Counter
    distinct_values: int


def _summarise_signatures(values: list[str],
                          semantics: ColumnSemantics) -> _SignatureSummary:
    pat: Counter = Counter()
    kind: Counter = Counter()
    lens: Counter = Counter()
    distinct: set[str] = set()
    for v in values:
        norm = _normalize_for_signature(v, semantics)
        distinct.add(norm)
        pat[_derive_pattern(norm)] += 1
        k = _parse_kind(norm)
        if k:
            kind[k] += 1
        lens[len(norm)] += 1
    return _SignatureSummary(
        n_total=len(values),
        pattern_counts=pat,
        kind_counts=kind,
        length_counts=lens,
        distinct_values=len(distinct),
    )


# Semantics that are *expected* to be unstructured free-form text. The
# structuredness gate is stricter for these.
_FREE_TEXT_SEMANTICS = {
    ColumnSemantics.DESCRIPTION,
    ColumnSemantics.NAME,
    ColumnSemantics.ADDRESS,
    ColumnSemantics.GENERAL,   # catch-all; no meaningful format contract
}

# Tier 1: strong, well-defined format contracts — primary targets for syntax checks.
_TIER1_SEMANTICS = {
    ColumnSemantics.DATE,
    ColumnSemantics.PHONE,
    ColumnSemantics.TIME,
}

# Tier 2: format patterns exist but vary more — allowed with stricter thresholds.
_TIER2_SEMANTICS = {
    ColumnSemantics.CODE,
    ColumnSemantics.STATUS,
}


def _is_structured(summary: _SignatureSummary,
                   semantics: ColumnSemantics,
                   T: SyntaxThresholds) -> bool:
    """Step 1: decide if the column is structured enough to have a 'majority format'."""
    if summary.n_total < T.min_non_blank:
        return False
    if not summary.pattern_counts:
        return False
    top1 = summary.pattern_counts.most_common(1)[0][1] / summary.n_total
    if top1 >= T.tau_top1_majority:
        return True
    # Some columns legitimately have 2-3 closely-related patterns (e.g. dates
    # with and without leading zero). Allow that when *not* free-text-prone.
    top3 = sum(c for _, c in summary.pattern_counts.most_common(3)) / summary.n_total
    if semantics in _FREE_TEXT_SEMANTICS:
        return top3 >= T.tau_top3_min and top1 >= 0.55
    return top3 >= T.tau_top3_min


# ─── Step 2: histogram-based LLM majority detector ───────────────────────────
_FORMAT_SYSTEM = """\
You are a data-quality expert. You will receive a SIGNATURE HISTOGRAM that \
summarises the non-blank values of one column from a table. Each row in the \
histogram is a *character-class skeleton* (digits → 9, uppercase letters → A, \
lowercase → a, other chars kept literally) and its frequency, plus a few real \
example values that produced that skeleton.

Your job is to decide what the column's MAJORITY format is, expressed as a \
strict Python regex (re module compatible).

Return a single JSON object with the following fields:
{
  "format_description": "<brief plain-English description>",
  "majority_patterns":  ["<skeletons that should be considered conforming>"],
  "format_regex":       "<a Python regex with ^...$ anchors, OR null if not expressible>",
  "is_multi_modal":     <true if the column legitimately has 2+ co-equal formats>,
  "free_text":          <true if this column is unstructured free-form text and any 'majority format' would be spurious>,
  "min_conformity_pct": <integer 0-100, your estimate of how much of the column conforms>,
  "examples_matching":  ["<2-4 actual values that conform>"],
  "examples_violating": ["<0-3 actual values that DO NOT conform; empty list if all conform>"]
}

Hard rules:
- If free_text=true, set format_regex=null and majority_patterns=[].
- The regex MUST use ^ and $ anchors and escape literal punctuation.
- Choose examples ONLY from the values shown to you. Do NOT invent values.
- Do not flag blank / null / N/A as violators (those are missing, not syntax).
- If non-blank values are too varied to identify a majority, set free_text=true.
- Output JSON ONLY, no surrounding prose.
"""


@dataclass
class _MajorityFormat:
    description: str
    regex: re.Pattern[str] | None
    conformity_pct: int
    examples_matching: list[str]
    examples_violating: list[str]
    majority_patterns: set[str]
    is_multi_modal: bool
    free_text: bool


def _format_histogram_prompt(col_name: str,
                              semantics: ColumnSemantics,
                              summary: _SignatureSummary,
                              values_by_pattern: dict[str, list[str]],
                              T: SyntaxThresholds) -> str:
    lines: list[str] = []
    lines.append(f'Column name: "{col_name}"')
    lines.append(f"Detected semantic type: {semantics.value}")
    lines.append(f"Non-blank cells: {summary.n_total}  "
                 f"(distinct values: {summary.distinct_values})")
    if summary.kind_counts:
        kinds = ", ".join(f"{k}={c}" for k, c in summary.kind_counts.most_common())
        lines.append(f"Parsed-kind tally: {kinds}")
    lines.append("")
    lines.append(f"Signature histogram (top {T.sample_cap_for_llm}, "
                 f"skeleton  count  examples):")
    for skel, count in summary.pattern_counts.most_common(T.sample_cap_for_llm):
        ex = values_by_pattern.get(skel, [])[:2]
        ex_str = "  e.g. " + ", ".join(repr(e) for e in ex) if ex else ""
        lines.append(f"  {skel!r:>30}  {count:>4}{ex_str}")
    lines.append("")
    lines.append("Return the JSON object as specified.")
    return "\n".join(lines)


def _detect_majority_format(col_name: str,
                             semantics: ColumnSemantics,
                             non_blank_values: list[str],
                             summary: _SignatureSummary,
                             config: DenoiseConfig,
                             T: SyntaxThresholds) -> _MajorityFormat | None:
    if summary.n_total < T.min_non_blank:
        return None

    # Build pattern → example values map (preserve original, not normalised).
    by_pat: dict[str, list[str]] = {}
    for v in non_blank_values:
        norm = _normalize_for_signature(v, semantics)
        by_pat.setdefault(_derive_pattern(norm), []).append(v)

    prompt = _format_histogram_prompt(col_name, semantics, summary, by_pat, T)

    try:
        raw = _llm_call_json(prompt, config.model_name, _FORMAT_SYSTEM)
    except Exception as exc:
        warnings.warn(f"format detector failed for column {col_name!r}: {exc!r}")
        return None
    if isinstance(raw, list):
        raw = raw[0] if raw else {}
    if not isinstance(raw, dict):
        return None

    free_text = bool(raw.get("free_text"))
    is_multi_modal = bool(raw.get("is_multi_modal"))

    pattern: re.Pattern[str] | None = None
    rgx_str = raw.get("format_regex")
    if not free_text and isinstance(rgx_str, str) and rgx_str.strip():
        rgx_str = rgx_str.strip()
        # Force anchoring (Step 3 a)
        if not rgx_str.startswith("^"):
            rgx_str = "^" + rgx_str
        if not rgx_str.endswith("$"):
            rgx_str = rgx_str + "$"
        try:
            pattern = re.compile(rgx_str)
        except re.error as exc:
            warnings.warn(f"format detector returned invalid regex for {col_name!r}: {exc!r}")
            pattern = None

    majority_patterns = {
        p for p in (raw.get("majority_patterns") or []) if isinstance(p, str)
    }

    # Defensive override: if histogram has 2 patterns each ≥ 30% of non-blanks
    # AND the LLM didn't flag is_multi_modal, treat the column as multi-modal
    # to avoid over-flagging the secondary pattern.
    top = summary.pattern_counts.most_common(2)
    if (len(top) >= 2 and not is_multi_modal
            and top[0][1] / summary.n_total < 0.65
            and top[1][1] / summary.n_total >= 0.30):
        is_multi_modal = True
        # also widen the accepted pattern set
        majority_patterns |= {top[0][0], top[1][0]}

    return _MajorityFormat(
        description=str(raw.get("format_description", "")),
        regex=pattern,
        conformity_pct=int(raw.get("min_conformity_pct", 0) or 0),
        examples_matching=[str(x) for x in (raw.get("examples_matching") or [])][:4],
        examples_violating=[str(x) for x in (raw.get("examples_violating") or [])][:3],
        majority_patterns=majority_patterns,
        is_multi_modal=is_multi_modal,
        free_text=free_text,
    )


# ─── Step 3: regex validation ────────────────────────────────────────────────
def _regex_passes_validation(pattern: re.Pattern[str],
                              fmt: _MajorityFormat,
                              all_non_blank: list[str],
                              T: SyntaxThresholds) -> tuple[bool, float]:
    """Return ``(ok, conformity)``.

    Checks: self-consistency on LLM-supplied examples, conformity over the
    column, and a *tightness* check (regex must reject at least one of the
    LLM's stated violators when conformity is in the gray zone).
    """
    if not all_non_blank:
        return False, 0.0

    # Self-consistency on examples_matching
    if fmt.examples_matching:
        hits = sum(1 for v in fmt.examples_matching if pattern.fullmatch(v))
        if hits / len(fmt.examples_matching) < T.tau_self_consistency:
            return False, 0.0

    # Self-consistency on examples_violating: regex should reject most of them
    if fmt.examples_violating:
        rejects = sum(1 for v in fmt.examples_violating if not pattern.fullmatch(v))
        if rejects / len(fmt.examples_violating) < T.tau_self_reject:
            return False, 0.0

    n_match = sum(1 for v in all_non_blank if pattern.fullmatch(v))
    conformity = n_match / len(all_non_blank)
    if conformity < T.tau_conformity:
        return False, conformity
    if conformity >= T.tau_conformity_strong:
        return True, conformity

    # Gray zone: require at least ONE rejected violator example, otherwise
    # the regex is probably too permissive.
    if fmt.examples_violating:
        if not any(not pattern.fullmatch(v) for v in fmt.examples_violating):
            return False, conformity
    return True, conformity


# ─── Step 5: semantic rescuers / strengtheners ───────────────────────────────
def _semantic_verdict(v: str, semantics: ColumnSemantics) -> bool | None:
    """Return True (looks valid), False (looks invalid), None (no opinion).

    Used to RESCUE values the regex would reject (e.g. "12,500" vs "12500" for
    AMOUNT) and to STRENGTHEN findings (e.g. month=13 in a date column).
    """
    s = v.strip()
    if not s:
        return None

    if semantics in {ColumnSemantics.DATE, ColumnSemantics.TIME}:
        # NB: For DATE/TIME we deliberately never RESCUE (return True). A
        # reformatted-but-parseable date IS a syntax violation. We only
        # STRENGTHEN: an unparseable or out-of-range value is invalid.
        try:
            _date_parser.parse(s, fuzzy=False, default=_dt.datetime(2000, 1, 1))
        except (ValueError, OverflowError):
            return False
        if re.fullmatch(r"\d{1,2}[-/.]\d{1,2}[-/.]\d{2,4}", s):
            parts = re.split(r"[-/.]", s)
            n1, n2 = int(parts[0]), int(parts[1])
            if n1 > 31 or n2 > 31 or (n1 > 12 and n2 > 12):
                return False
        return None

    if semantics == ColumnSemantics.PHONE and _phonenumbers is not None:
        # Same logic as DATE: parseability does not rescue a reformatted phone.
        try:
            num = _phonenumbers.parse(s, None)
            return None if _phonenumbers.is_possible_number(num) else False
        except _phonenumbers.NumberParseException:
            return False

    if semantics == ColumnSemantics.AMOUNT:
        s_num = re.sub(r"[\s,]", "", s)
        s_num = re.sub(r"^[\$€£¥]", "", s_num)
        try:
            float(s_num)
            return True
        except ValueError:
            return False

    return None


# ─── Step 4: per-cell verdict (LLM fallback) ─────────────────────────────────
_LLM_VIOLATION_SYSTEM = """\
You judge whether each value conforms to a stated majority format.

Inputs:
- A description of the majority format.
- 1-4 conforming examples and 0-3 known violating examples.
- A list of candidate values, each with an integer index.

Return a JSON array of indices that DO NOT conform. If a value is blank / \
null / N/A / "-" treat it as MISSING, NOT a syntax violation, and do NOT \
include it. Return ONLY the JSON array.

Be conservative: if a value plausibly matches the format with reasonable \
tolerance (capitalisation, optional whitespace), do NOT flag it.
"""


def _llm_check_violations(col_name: str, fmt: _MajorityFormat,
                           candidates: list[tuple[int, str]],
                           config: DenoiseConfig) -> set[int]:
    if not candidates:
        return set()
    bullet_examples = ""
    if fmt.examples_matching:
        bullet_examples += ("Conforming examples:\n"
                            + "\n".join(f"- {v!r}" for v in fmt.examples_matching) + "\n")
    if fmt.examples_violating:
        bullet_examples += ("Violating examples:\n"
                            + "\n".join(f"- {v!r}" for v in fmt.examples_violating) + "\n")
    listing = "\n".join(f"{i}. {v!r}" for i, v in candidates)
    prompt = (
        f'Column: "{col_name}"\n'
        f"Majority format: {fmt.description}\n"
        f"{bullet_examples}\n"
        f"Candidate values:\n{listing}\n\n"
        "Return a JSON array of the indices that violate the majority format."
    )
    try:
        raw = _llm_call_json(prompt, config.model_name, _LLM_VIOLATION_SYSTEM)
    except Exception as exc:
        warnings.warn(f"LLM violation check failed for {col_name!r}: {exc!r}")
        return set()
    if not isinstance(raw, list):
        return set()
    return {int(i) for i in raw if isinstance(i, int)}


_PLAIN_NUMERIC_RE = re.compile(
    r"^[+-]?(?P<integer>(?:\d{1,3}(?:,\d{3})+)|\d+)(?:\.(?P<fraction>\d+))?$"
)


def _redundant_zero_format_violators(
    non_blank: list[tuple[int, str]], T: SyntaxThresholds
) -> list[int]:
    """Detect injected zero-extension formats without confusing numeric values.

    A value is flagged only when a dominant numeric representation exists and the
    minority representation adds nothing but trailing zero digits. This covers the
    benchmark's ``1 -> 1.00`` and ``8.760 -> 8.7600`` corruptions while abstaining on
    legitimate heterogeneous numeric precision.
    """

    parsed: list[tuple[int, bool, int, str]] = []
    for row, value in non_blank:
        match = _PLAIN_NUMERIC_RE.fullmatch(value.strip())
        if match is None:
            return []
        fraction = match.group("fraction") or ""
        parsed.append((row, "," in match.group("integer"), len(fraction), fraction))
    signatures = Counter((grouped, places) for _, grouped, places, _ in parsed)
    (majority_grouped, majority_places), majority_count = signatures.most_common(1)[0]
    if majority_count / len(parsed) < T.tau_top1_majority:
        return []
    violators = [
        row
        for row, grouped, places, fraction in parsed
        if grouped == majority_grouped
        and places > majority_places
        and set(fraction[majority_places:]) <= {"0"}
    ]
    if not violators or len(violators) / len(parsed) > T.max_violation_share:
        return []
    return sorted(violators)


class SyntaxViolationInvestigator:
    """Hybrid syntax-violation agent (see module-level docstring)."""
    error_category = "syntax_violation"

    def __init__(self, thresholds: SyntaxThresholds = SYNTAX_THRESHOLDS):
        self.T = thresholds

    def investigate(self, table: TableData, col_name: str,
                    config: DenoiseConfig) -> list[ErrorFinding]:
        T = self.T
        # #4 (tunable gate): relax the structuredness/abstention threshold when
        # configured (None ⇒ built-in default; threaded to all helpers via T).
        _tau = getattr(config, "aug_syntax_tau_override", None)
        if _tau is not None:
            T = replace(T, tau_top1_majority=float(_tau))
        values, row_idxs = _col_values(table, col_name)
        non_blank = [(ri, v) for ri, v in zip(row_idxs, values) if not _looks_blank(v)]
        if len(non_blank) < T.min_non_blank:
            return []

        numeric_format_violators = _redundant_zero_format_violators(non_blank, T)
        if numeric_format_violators:
            return [
                ErrorFinding(
                    table_name=table.table_name,
                    column=col_name,
                    description=(
                        "Values use a redundant trailing-zero representation that "
                        "differs from the dominant numeric format."
                    ),
                    error_category="syntax_violation",
                    suggested_fix="Match the column's dominant numeric precision.",
                    row_indices=numeric_format_violators,
                    confidence=0.98,
                )
            ]

        nb_values = [v for _, v in non_blank]
        col_type = detect_column_type(nb_values)
        semantics = detect_column_semantics(col_name, nb_values, col_type)

        # ID columns are opaque join keys — different lengths/shapes are
        # different *values*, not syntax violations. Skip the column entirely.
        if semantics == ColumnSemantics.ID:
            return []

        # Determine tier; skip semantics with no format contract.
        if semantics in _TIER1_SEMANTICS:
            tier = 1
        elif semantics in _TIER2_SEMANTICS:
            tier = 2
            if len(non_blank) < T.tier2_min_non_blank:
                return []
        else:
            return []

        # Step 0 + 6: signatures
        summary = _summarise_signatures(nb_values, semantics)

        # Step 1: structuredness gate
        if not _is_structured(summary, semantics, T):
            return []

        # Tier 2: require much stronger top-1 dominance before proceeding.
        if tier == 2:
            top1 = summary.pattern_counts.most_common(1)[0][1] / summary.n_total
            if top1 < T.tier2_tau_top1:
                return []

        # Step 2: LLM majority detection over histogram
        fmt = _detect_majority_format(col_name, semantics, nb_values, summary, config, T)
        if fmt is None or fmt.free_text:
            return []

        # Universal conformity gate: if the LLM itself is uncertain about the
        # majority format, abstain rather than flag against a weak definition.
        if tier == 2:
            min_cp = T.tier2_min_conformity_pct
        elif tier == 1:
            min_cp = T.tier1_min_conformity_pct
        else:
            min_cp = T.min_conformity_pct
        if fmt.conformity_pct < min_cp:
            return []

        # Step 3: regex validation. If it survives, we'll prefer regex; if
        # multi-modal, we trust pattern-set first regardless.
        regex_ok = False
        if fmt.regex is not None and not fmt.is_multi_modal:
            regex_ok, _conf = _regex_passes_validation(fmt.regex, fmt, nb_values, T)
            if not regex_ok:
                fmt = _MajorityFormat(**{**fmt.__dict__, "regex": None})

        # Determine the "accepted" pattern set if the LLM gave us one, else
        # fall back to the histogram top patterns above the majority threshold.
        accepted_patterns: set[str] = set(fmt.majority_patterns)
        if not accepted_patterns:
            if tier == 1:
                # For Tier 1 (DATE/PHONE/TIME): use only the top-1 skeleton.
                # The cumulative fallback would accumulate corrupted-format skeletons
                # until reaching tau_top1_majority, incorrectly marking them accepted.
                accepted_patterns = {summary.pattern_counts.most_common(1)[0][0]}
            else:
                cum = 0
                for skel, c in summary.pattern_counts.most_common():
                    cum += c
                    accepted_patterns.add(skel)
                    if cum / summary.n_total >= T.tau_top1_majority:
                        break

        # Step 4: per-cell verdict
        violators: list[int] = []
        llm_candidates: list[tuple[int, str]] = []  # (idx-in-nonblank, value)

        for idx, (ri, v) in enumerate(non_blank):
            norm = _normalize_for_signature(v, semantics)
            skel = _derive_pattern(norm)

            # 4a: pattern-set acceptance (preferred — works even multi-modal)
            if skel in accepted_patterns:
                # Step 5: semantic strengthening — even if skeleton matches,
                # semantics may say it's still invalid (e.g. month=13).
                sv = _semantic_verdict(v, semantics)
                if sv is False:
                    violators.append(ri)
                continue

            # 4b: regex acceptance (only when we trust it)
            if regex_ok and fmt.regex is not None and fmt.regex.fullmatch(v):
                continue

            # Step 5: semantic rescue before flagging via LLM
            sv = _semantic_verdict(v, semantics)
            if sv is True:
                continue   # rescued
            if sv is False:
                violators.append(ri)
                continue

            if regex_ok:
                # Trust the regex's rejection (semantics had no opinion)
                violators.append(ri)
            else:
                llm_candidates.append((idx, v))

        # 4c: LLM fallback for the leftovers
        if llm_candidates:
            bad = _llm_check_violations(col_name, fmt, llm_candidates, config)
            for idx in bad:
                if 0 <= idx < len(non_blank):
                    violators.append(non_blank[idx][0])

        violators = sorted(set(violators))

        # Step 7: quality gates
        if len(violators) < T.min_violation_count:
            return []
        share = len(violators) / len(non_blank)
        if share > T.max_violation_share:
            _vlog(config,
                  f"SYNTAX-VIOLATION agent ABSTAINED: {table.table_name}.{col_name}",
                  f"violation share {share:.0%} exceeds max {T.max_violation_share:.0%}; "
                  f"likely a bad majority detection.")
            return []

        _vlog(config,
              f"SYNTAX-VIOLATION agent: {table.table_name}.{col_name}",
              f"format='{fmt.description}'  regex={fmt.regex.pattern if fmt.regex else None}  "
              f"multi_modal={fmt.is_multi_modal}\n"
              f"accepted patterns: {sorted(accepted_patterns)}\n"
              f"flagged rows ({len(violators)}/{len(non_blank)}): {violators}")

        return [ErrorFinding(
            table_name=table.table_name,
            column=col_name,
            description=(
                f"Values do not conform to the column's majority format "
                f"({fmt.description})."
            ),
            error_category="syntax_violation",
            suggested_fix="Reformat each flagged cell to match the majority format.",
            row_indices=violators,
        )]


# ═════════════════════════════════════════════════════════════════════════════
# Missing-Value Agent
#
# Two-stage, column-scoped:
#   Stage 1 — deterministic universal sentinels (no LLM): empty / NULL / NaN /
#             N/A / "-" / "?" / "unknown" / etc., plus Unicode quirks.
#   Stage 2 — column-aware sentinel discovery (one LLM call per *suspicious*
#             column): pass histogram + semantics + a contrast sample of normal
#             values, ask which tokens encode "missing" in THIS column.
#   Combine — deterministic exact-match (case-insensitive, trimmed) per cell
#             against the union (universal ∪ LLM-proposed).
#
# Notes:
#   * The LLM only proposes the *vocabulary*; per-cell verdicts stay
#     deterministic and auditable (no per-cell LLM calls).
#   * We ABSTAIN on a candidate token whose share of the column ≥
#     `max_share_for_sentinel`: a "missing" value that is half the column is
#     more likely a valid category than a sentinel. This is the only abstain —
#     we do NOT cap total flagged share,
#     because investigation must surface every cell that matches a known
#     sentinel even when the column is heavily corrupted.
#   * ID columns are NOT skipped: deterministic Stage 1 is safe everywhere,
#     and Stage 2 stays cautious by design.
# ═════════════════════════════════════════════════════════════════════════════
import unicodedata as _unicodedata


# Universal, case-insensitive missing-value tokens. After trimming &
# normalising whitespace, any cell whose value is in this set is missing.
_UNIVERSAL_MISSING: frozenset[str] = frozenset({
    "",                # empty / whitespace-only
    "n/a", "na", "n.a.", "n/a.",
    "null", "none", "nil", "nan",
    "-", "--", "---", "—", "–",  # ASCII + en/em dashes
    "?", "??",
    "unknown", "uknown", "unkown",
    "tbd", "tba", "to be determined", "to be announced",
    "not available", "not applicable", "not specified", "not provided",
    "missing", "blank", "empty",
    "void", "n.d.",  # "no date"
})


def _normalise_missing_token(v: str) -> str:
    """Trim + collapse whitespace + lower-case + NFKC-normalise.

    The same normalisation is applied to candidate tokens (universal +
    LLM-proposed) and to per-cell values for matching.
    """
    if v is None:
        return ""
    s = _unicodedata.normalize("NFKC", str(v))
    # Strip zero-width / NBSP
    s = s.replace("\u00a0", " ").replace("\u200b", "").replace("\ufeff", "")
    s = re.sub(r"\s+", " ", s).strip()
    return s.lower()


@dataclass(frozen=True)
class MissingThresholds:
    """Tunable knobs for the missing-value pipeline."""
    min_non_blank:           int   = 4     # below this, abstain entirely
    sample_cap_for_llm:      int   = 30    # max distinct values shown to LLM
    contrast_sample_size:    int   = 8     # "normal" examples shown to LLM
    candidate_max_len:       int   = 25    # tokens longer than this are unlikely sentinels
    candidate_max_share:     float = 0.10  # only LLM-judge tokens with freq ≤ this
    max_share_for_sentinel:  float = 0.40  # reject any sentinel covering ≥ this of column


MISSING_THRESHOLDS = MissingThresholds()


_MISSING_LLM_SYSTEM = """\
You identify column-specific tokens that ENCODE a MISSING VALUE.

You are given:
- A column name and inferred semantic role.
- A histogram of distinct values in that column with their frequencies.
- A small contrast sample of values that are clearly NORMAL data for the column.

Return STRICT JSON of the form:
{
  "missing_tokens": ["<token>", ...],
  "reasoning": "<one short sentence>"
}

Rules:
- Output the tokens VERBATIM as they appear in the histogram (case + spelling).
- Only include tokens that, given the column's semantics, mean "no value" /
  "unknown" / "not applicable". Examples:
    * "0" is missing in a phone column, but legitimate in an amount column.
    * Sentinel dates like "1900-01-01" or "9999-12-31" mean missing.
    * "see attached", "refer to notes" mean missing for a structured column.
- Do NOT include tokens that are simply rare-but-valid data values.
- Do NOT include normal categories (e.g. "pending" or "n/a-listed-status").
- If unsure, EXCLUDE the token. Empty list is fine.
- Universal tokens like "", "NULL", "NaN", "N/A", "-", "?", "unknown" are
  ALREADY handled deterministically — you may omit them.
"""


def _build_missing_prompt(col_name: str,
                           semantics: ColumnSemantics,
                           histogram: list[tuple[str, int]],
                           contrast: list[str],
                           T: MissingThresholds) -> str:
    hist_lines = "\n".join(f"- {v!r}: {c}" for v, c in histogram[:T.sample_cap_for_llm])
    contrast_lines = "\n".join(f"- {v!r}" for v in contrast[:T.contrast_sample_size])
    return (
        f'Column: "{col_name}"\n'
        f"Inferred semantics: {semantics.value if hasattr(semantics, 'value') else semantics}\n\n"
        f"Distinct values (value: count):\n{hist_lines}\n\n"
        f"Examples of NORMAL values for this column:\n{contrast_lines or '(none)'}\n\n"
        "Which of the histogram tokens encode a MISSING VALUE in this column? "
        "Return JSON: { \"missing_tokens\": [...], \"reasoning\": \"...\" }."
    )


def _llm_propose_missing_tokens(col_name: str,
                                 semantics: ColumnSemantics,
                                 histogram: list[tuple[str, int]],
                                 contrast: list[str],
                                 config: DenoiseConfig,
                                 T: MissingThresholds) -> list[str]:
    prompt = _build_missing_prompt(col_name, semantics, histogram, contrast, T)
    try:
        raw = _llm_call_json(prompt, config.model_name, _MISSING_LLM_SYSTEM)
    except Exception as exc:
        warnings.warn(f"missing-value detector failed for column {col_name!r}: {exc!r}")
        return []
    if isinstance(raw, list):
        raw = raw[0] if raw else {}
    if not isinstance(raw, dict):
        return []
    tokens = raw.get("missing_tokens") or []
    return [str(t) for t in tokens if isinstance(t, (str, int, float))]


class MissingValueInvestigator:
    """Hybrid two-stage missing-value agent (see header)."""
    error_category = "missing_value"

    def __init__(self, thresholds: MissingThresholds = MISSING_THRESHOLDS):
        self.T = thresholds

    def investigate(self, table: TableData, col_name: str,
                    config: DenoiseConfig) -> list[ErrorFinding]:
        T = self.T
        values, row_idxs = _col_values(table, col_name)
        if len(values) < T.min_non_blank:
            return []

        col_type = detect_column_type(values)
        # detect_column_semantics expects non-blank-ish input; pass full column
        # (the function tolerates blanks).
        semantics = detect_column_semantics(col_name, values, col_type)

        # NOTE: We do NOT skip ID columns. Investigation should still flag
        # cells that contain explicit missing-value sentinels even in opaque
        # join-key columns (Stage 1 is deterministic and safe; Stage 2 stays
        # cautious because IDs rarely have meaningful column-specific
        # sentinels beyond the universal set).

        # ── Stage 1: deterministic universal sentinels ──────────────────────
        # Build the histogram on normalised tokens, but keep raw values for
        # contrast / LLM input.
        norm_per_row: list[str] = [_normalise_missing_token(v) for v in values]
        hit_rows: set[int] = {
            ri for ri, n in zip(row_idxs, norm_per_row) if n in _UNIVERSAL_MISSING
        }

        # Histogram of *non-universal* tokens for Stage 2.
        non_universal: Counter[str] = Counter()
        # Map normalised token → a representative raw form (first seen)
        raw_form: dict[str, str] = {}
        for v, n in zip(values, norm_per_row):
            if n in _UNIVERSAL_MISSING:
                continue
            non_universal[n] += 1
            raw_form.setdefault(n, v)

        n_total = len(values)
        n_non_universal = sum(non_universal.values())

        # Build "normal" contrast: highest-frequency non-universal tokens that
        # look like real data (longer than a sentinel candidate).
        contrast = [
            raw_form[n] for n, _c in non_universal.most_common(40)
            if len(n) > T.candidate_max_len
        ][:T.contrast_sample_size]
        if not contrast:
            # Fallback: top-N most frequent non-universal raw values.
            contrast = [raw_form[n] for n, _ in non_universal.most_common(T.contrast_sample_size)]

        # Candidate tokens for the LLM: short, low-frequency, non-universal.
        candidates: list[tuple[str, int]] = [
            (n, c) for n, c in non_universal.items()
            if len(n) <= T.candidate_max_len
            and 0 < c / n_total <= T.candidate_max_share
        ]
        candidates.sort(key=lambda x: -x[1])

        # ── Stage 2: LLM-proposed column-specific sentinels ─────────────────
        llm_tokens_norm: set[str] = set()
        if candidates and n_non_universal >= T.min_non_blank:
            # Send a *richer* histogram (not just candidates) so the LLM has
            # context, but cap it.
            histogram_for_llm = [
                (raw_form[n], c) for n, c in non_universal.most_common(T.sample_cap_for_llm)
            ]
            proposed = _llm_propose_missing_tokens(
                col_name, semantics, histogram_for_llm, contrast, config, T
            )
            for tok in proposed:
                norm = _normalise_missing_token(tok)
                if not norm:
                    continue
                # Refuse to admit a sentinel that covers too much of the column.
                share = non_universal.get(norm, 0) / n_total
                if share >= T.max_share_for_sentinel:
                    continue
                # Refuse if LLM hallucinated a token not in the histogram.
                if norm not in non_universal:
                    continue
                llm_tokens_norm.add(norm)

        # ── Combine: deterministic per-cell match ───────────────────────────
        for ri, n in zip(row_idxs, norm_per_row):
            if n in llm_tokens_norm:
                hit_rows.add(ri)

        # ── Stage 1.5: disguised placeholders in numeric/date columns ───────
        # A valid-looking, non-castable token ("pending", "TBD") in a column
        # whose values are mostly numeric/date is a *disguised* missing value.
        # Gated to numeric/date columns so we never flag "pending" in a status
        # column (where it's a legitimate category).
        kinds = [_mf_value_kind(v) for v in values if v.strip()]
        if kinds:
            nk = len(kinds)
            num = sum(1 for k in kinds if k == "number")
            dat = sum(1 for k in kinds if k == "date")
            exp = "number" if num / nk >= 0.5 else ("date" if dat / nk >= 0.5 else None)
            if exp is not None:
                for ri, v in zip(row_idxs, values):
                    if ri in hit_rows:
                        continue
                    s = v.strip()
                    if not s or _normalise_missing_token(s) in _UNIVERSAL_MISSING:
                        continue                    # blank/universal handled above
                    if _mf_value_kind(s) == exp:
                        continue                    # conforms to the column kind
                    if re.search(r"\d", s):
                        continue                    # has digits → embedded/typo, not disguised
                    hit_rows.add(ri)

        if not hit_rows:
            return []

        # NOTE: No total-share abstain. Investigation must surface every
        # cell that matches a known sentinel, even if the column is
        # heavily corrupted.

        sentinels_used = sorted({norm_per_row[ri] for ri in hit_rows})
        sentinels_repr = ", ".join(repr(s) for s in sentinels_used)
        return [ErrorFinding(
            table_name=table.table_name,
            column=col_name,
            description=(
                f"Cells use missing-value sentinels ({sentinels_repr}) "
                f"instead of an actual value."
            ),
            error_category="missing_value",
            suggested_fix=(
                "Replace each flagged cell with the true value, or treat it "
                "as NULL during downstream processing."
            ),
            row_indices=sorted(hit_rows),
        )]


@dataclass(frozen=True)
class ValueCorruptionThresholds:
    """Tunable knobs for the value-corruption investigator."""
    min_rows:                  int   = 4      # below this, agent skips
    min_value_len:             int   = 3      # values shorter than this are not investigated
    intra_min_freq:            int   = 2      # canonical mode must occur this often
    edit_distance_cap:         int   = 2      # absolute Levenshtein cap
    edit_distance_pct:         float = 1 / 6  # OR <= floor(len(v) * pct), use larger
    max_candidates_per_col:    int   = 25     # safety cap on Stage-1A hints
    sample_cap_for_llm:        int   = 30     # canonical-vocab size shown to LLM (legacy)
    max_unique_values_for_llm: int   = 150    # safety cap on full-column LLM scan


VALUE_CORRUPTION_THRESHOLDS = ValueCorruptionThresholds()


def _levenshtein(a: str, b: str, cap: int | None = None) -> int:
    """Iterative DP Levenshtein distance with optional early-exit cap.

    If ``cap`` is provided and the running minimum row exceeds ``cap``, the
    function short-circuits and returns ``cap + 1``. Pure Python — fine for
    the small strings we encounter.
    """
    if a == b:
        return 0
    la, lb = len(a), len(b)
    if cap is not None and abs(la - lb) > cap:
        return cap + 1
    if la == 0:
        return lb
    if lb == 0:
        return la
    if la > lb:
        a, b = b, a
        la, lb = lb, la
    prev = list(range(la + 1))
    for j in range(1, lb + 1):
        cur = [j] + [0] * la
        bj = b[j - 1]
        for i in range(1, la + 1):
            cost = 0 if a[i - 1] == bj else 1
            cur[i] = min(cur[i - 1] + 1, prev[i] + 1, prev[i - 1] + cost)
        if cap is not None and min(cur) > cap:
            return cap + 1
        prev = cur
    return prev[la]


def _vc_distance_cap(value_len: int, T: "ValueCorruptionThresholds") -> int:
    """Per-value Levenshtein cap: at least 1, at most ``T.edit_distance_cap``."""
    return max(1, min(T.edit_distance_cap, int(value_len * T.edit_distance_pct)))


_VALUE_CORRUPTION_LLM_SYSTEM = """\
You are a value-quality classifier examining a single column of a table.

Your job: decide which (if any) of the listed values are CORRUPTED forms of \
a real word or name — either an accidental keypress slip (transposed / \
doubled / dropped / adjacent-key characters) or a phonetically plausible \
misspelling (e.g. "Tompson" for "Thompson", "Mathamatics" for "Mathematics", \
"Sera" for "Sara").

Rules:
- A value is corrupted only if it is clearly a misspelled / mistyped \
version of a real word or name. The intended (canonical) form may or may \
not appear in the column — use world knowledge.
- Different but valid values (synonyms, abbreviations, related entities, \
rare-but-correct names, regional spellings) are NOT corruption — \
simply omit them.
- Identifiers, codes, URLs, hashes, or anything that legitimately looks \
"odd" by design are NOT corruption.
- When uncertain, do NOT flag. Precision matters more than recall, but \
do flag clear-cut misspellings even if you have no anchor in the column.
- Return ONLY a JSON object of the form:
  {"corrupted": [{"value": <string>, "suspected_canonical": <string>}, ...]}
  Omit any values you consider legitimate. If nothing looks corrupted, \
  return {"corrupted": []}.
"""


def _vc_llm_scan_column(col_name: str,
                        semantics: ColumnSemantics,
                        unique_values: list[tuple[str, int]],
                        hints: dict[str, str],
                        config: DenoiseConfig) -> set[str]:
    """Full-column LLM scan over *unique_values*; returns flagged value strings.

    ``unique_values`` is ``[(value, freq), ...]`` covering every non-blank,
    long-enough value in the column. ``hints`` maps a value to a deterministic
    ``suspected_canonical`` derived from Stage 1A — surfaced to the LLM as a
    weak prior, not a constraint.
    """
    if not unique_values:
        return set()

    def _fmt(v: str, c: int) -> str:
        line = f'  - "{v}" (×{c})'
        if v in hints:
            line += f'   [hint: edit-close to "{hints[v]}"]'
        return line

    value_lines = "\n".join(_fmt(v, c) for v, c in unique_values)
    prompt = f"""Column: {col_name}  (semantics: {semantics.value})

All distinct values in this column, with frequency:
{value_lines}

Which of these values are corrupted (misspelled or mistyped) forms of a \
real word/name? Lines marked [hint: ...] are values our deterministic \
edit-distance check thinks are close to another value in the column — \
treat that as a weak prior only, not a constraint. The canonical form \
does NOT have to appear in the column.

Respond with JSON:
{{"corrupted": [{{"value": <string>, "suspected_canonical": <string>}}, ...]}}"""
    try:
        raw = _llm_call_json(prompt, config.model_name, _VALUE_CORRUPTION_LLM_SYSTEM)
    except Exception as exc:
        warnings.warn(f"value_corruption LLM scan failed for "
                      f"{col_name!r}: {exc!r}")
        return set()
    flagged: set[str] = set()
    items = (raw.get("corrupted") if isinstance(raw, dict) else []) or []
    for item in items:
        if isinstance(item, dict) and isinstance(item.get("value"), str):
            flagged.add(item["value"])
    return flagged


class ValueCorruptionInvestigator:
    """Per-column value-corruption detector.

    Pipeline:
      1. Skip columns the injector cannot target (numerics, dates, IDs,
         phones, etc.) — see ``_SKIP_SEMANTICS`` and the type guard.
      2. Stage 1A — intra-column rare-value-vs-mode produces *deterministic
         hints*: rare values that are Levenshtein-close to a frequent value
         in the same column. These are surfaced to the LLM as a weak prior.
      3. Stage 2 — single LLM call per column scans **every distinct value**
         in the column (deduplicated, with frequency annotations) and flags
         the ones that look like misspellings or keypress slips. The
         canonical form does not need to appear in the column, which is
         what lets us catch typos in free-text columns.

    Cross-table FK signal (Stage 1B) is not yet implemented; once added the
    agent will also flag corrupted join-key values that are edit-close to a
    referenced PK value but absent from the reference domain.
    """
    error_category = "value_corruption"

    # Semantics where character-level "spelling" doesn't apply.
    _SKIP_SEMANTICS: frozenset[ColumnSemantics] = frozenset({
        ColumnSemantics.ID,
        ColumnSemantics.PHONE,
        ColumnSemantics.DATE,
        ColumnSemantics.TIME,
        ColumnSemantics.AMOUNT,
    })

    def __init__(self, thresholds: ValueCorruptionThresholds | None = None):
        self.T = thresholds or VALUE_CORRUPTION_THRESHOLDS

    def _skip_column(self, values_nonblank: list[str],
                     col_type: ColumnType,
                     semantics: ColumnSemantics) -> bool:
        T = self.T
        if len(values_nonblank) < T.min_rows:
            return True
        if col_type not in (ColumnType.STRING, ColumnType.CATEGORICAL):
            return True
        if semantics in self._SKIP_SEMANTICS:
            return True
        avg_len = sum(len(v) for v in values_nonblank) / len(values_nonblank)
        if avg_len < T.min_value_len:
            return True
        return False

    def _stage1_intra_column(self, values: list[str],
                             row_idxs: list[int],
                             min_freq: int | None = None) -> list[dict]:
        """Rare-value-vs-mode candidates from this column alone.

        Any value with frequency strictly less than ``intra_min_freq`` is
        eligible (i.e. not just singletons — a typo that lands on another
        rare value gets a chance, too).

        ``min_freq`` overrides ``T.intra_min_freq`` when provided (augmentation
        #4 — tunable gate; ``None`` ⇒ built-in default, i.e. unchanged behavior).
        """
        T = self.T
        mf = T.intra_min_freq if min_freq is None else min_freq
        freq: Counter[str] = Counter()
        for v in values:
            if v.strip():
                freq[v] += 1
        anchors = [(v, c) for v, c in freq.items() if c >= mf]
        if not anchors:
            return []
        candidates: list[dict] = []
        seen_rows: set[int] = set()
        for v, ri in zip(values, row_idxs):
            if ri in seen_rows:
                continue
            if not v.strip() or len(v) < T.min_value_len:
                continue
            if freq[v] >= mf:
                continue  # the value is itself an anchor; skip
            cap = _vc_distance_cap(len(v), T)
            best: tuple[str, int] | None = None
            for a, _c in anchors:
                if abs(len(a) - len(v)) > cap:
                    continue
                if a == v:
                    continue
                d = _levenshtein(v, a, cap=cap)
                if d <= cap and (best is None or d < best[1]):
                    best = (a, d)
            if best is not None:
                candidates.append({
                    "row":                 ri,
                    "value":               v,
                    "suspected_canonical": best[0],
                    "signal":              "intra_column",
                    "distance":            best[1],
                })
                seen_rows.add(ri)
        return candidates

    def _stage1b_embedding(self, values: list[str], row_idxs: list[int],
                           config: DenoiseConfig,
                           min_freq: int | None = None) -> list[dict]:
        """Augmentation #3 (flag-guarded, default OFF): rare-value-vs-mode
        candidates found by *semantic* (embedding) proximity to a frequent
        value — catching variants that are not edit-close (e.g. India/Bharat).
        Reuses the online embedding model; fails soft (returns []) if embeddings
        are unavailable. Emitted as weak hints, exactly like the edit-distance
        Stage 1A, so the LLM still makes the final call.
        """
        T = self.T
        mf = T.intra_min_freq if min_freq is None else min_freq
        thr = float(getattr(config, "aug_consensus_sem_threshold", 0.86))
        freq: Counter[str] = Counter()
        for v in values:
            if v.strip():
                freq[v] += 1
        anchor_list = sorted({v for v, c in freq.items() if c >= mf})
        rares = sorted({
            v for v in values
            if v.strip() and len(v) >= T.min_value_len and freq[v] < mf
        })
        if not anchor_list or not rares:
            return []
        try:
            from .plan_scope import (
                _get_embeddings, _cosine_sim, EMBED_MODEL,
            )
            embs = _get_embeddings(anchor_list + rares, EMBED_MODEL)
            a_emb = {a: embs[i] for i, a in enumerate(anchor_list)}
            r_emb = {r: embs[len(anchor_list) + i] for i, r in enumerate(rares)}
        except Exception as exc:  # embeddings unavailable ⇒ no-op
            warnings.warn(f"[value_corruption embedding-consensus] disabled: {exc!r}")
            return []
        best_for: dict[str, tuple[str, float]] = {}
        for r in rares:
            best: tuple[str, float] | None = None
            for a in anchor_list:
                if a == r:
                    continue
                s = _cosine_sim(r_emb[r], a_emb[a])
                if s >= thr and (best is None or s > best[1]):
                    best = (a, s)
            if best is not None:
                best_for[r] = best
        if not best_for:
            return []
        candidates: list[dict] = []
        seen_rows: set[int] = set()
        for v, ri in zip(values, row_idxs):
            if ri in seen_rows or v not in best_for:
                continue
            candidates.append({
                "row":                 ri,
                "value":               v,
                "suspected_canonical": best_for[v][0],
                "signal":              "intra_column_embedding",
                "distance":            0,  # sort first, ahead of edit-distance hints
            })
            seen_rows.add(ri)
        return candidates

    def investigate(self, table: TableData, col_name: str,
                    config: DenoiseConfig) -> list[ErrorFinding]:
        T = self.T
        values, row_idxs = _col_values(table, col_name)
        nonblank = [v for v in values if v.strip()]
        if not nonblank:
            return []

        col_type = detect_column_type(values)
        semantics = detect_column_semantics(col_name, values, col_type)
        if self._skip_column(nonblank, col_type, semantics):
            return []

        # ── Stage 1A: intra-column rare-value-vs-mode (deterministic hints) ──
        # #4 (tunable gate): override intra_min_freq when configured (None ⇒ default).
        mf_override = getattr(config, "aug_value_corruption_min_freq_override", None)
        hint_candidates = self._stage1_intra_column(values, row_idxs, min_freq=mf_override)
        # ── Stage 1B (augmentation #3, flag-guarded): embedding consensus hints ──
        if getattr(config, "aug_embedding_consensus", False):
            hint_candidates = hint_candidates + self._stage1b_embedding(
                values, row_idxs, config, min_freq=mf_override)
        hint_candidates.sort(key=lambda c: (c["distance"], c["row"]))
        hint_candidates = hint_candidates[: T.max_candidates_per_col]
        hints: dict[str, str] = {
            c["value"]: c["suspected_canonical"] for c in hint_candidates
        }

        # ── Stage 2: full-column LLM scan over unique values ────────────────
        value_to_rows: dict[str, list[int]] = {}
        for v, ri in zip(values, row_idxs):
            if not v.strip() or len(v) < T.min_value_len:
                continue
            value_to_rows.setdefault(v, []).append(ri)
        if not value_to_rows:
            return []

        # Sort by descending frequency; trim to cap if necessary.
        unique_values = sorted(
            value_to_rows.items(),
            key=lambda kv: (-len(kv[1]), kv[0]),
        )
        if len(unique_values) > T.max_unique_values_for_llm:
            unique_values = unique_values[: T.max_unique_values_for_llm]
        unique_vc: list[tuple[str, int]] = [(v, len(rs)) for v, rs in unique_values]

        flagged_values = _vc_llm_scan_column(
            col_name, semantics, unique_vc, hints, config,
        )
        if not flagged_values:
            return []

        flagged_rows: list[int] = []
        for v in flagged_values:
            flagged_rows.extend(value_to_rows.get(v, []))
        if not flagged_rows:
            return []
        confirmed = sorted(set(flagged_rows))

        evidence_pairs: list[str] = []
        for ri in confirmed[:5]:
            v = values[ri] if ri < len(values) else "?"
            canon = hints.get(v)
            evidence_pairs.append(
                f"row {ri}: {v!r}" + (f" → {canon!r}" if canon else "")
            )
        evidence = ", ".join(evidence_pairs)
        more = "" if len(confirmed) <= 5 else f" (+{len(confirmed) - 5} more)"
        return [ErrorFinding(
            table_name=table.table_name,
            column=col_name,
            description=(
                f"{len(confirmed)} cell(s) appear to be value-corrupted "
                f"(keypress slip or phonetic misspelling); {evidence}{more}."
            ),
            error_category="value_corruption",
            suggested_fix=(
                "Replace with the closest canonical value in the column or a "
                "verified reference; preserve unchanged when uncertain."
            ),
            row_indices=confirmed,
        )]


# ═════════════════════════════════════════════════════════════════════════════
# Entity Representation Agent
#
# Detects synonym / abbreviation inconsistencies within a column
# and (at entry level) across JOIN-paired columns.
#
# Two detection modes per column:
#
#   Q-Aware (runs first when step_context carries filter literals):
#     Given a SQL WHERE literal for this column, check whether the column
#     contains it exactly.  If not, compute edit distance + embedding
#     similarity against all unique values:
#       - edit distance ≤ qa_edit_min       → value_corruption territory, skip
#       - embedding similarity ≥ threshold  → entity representation variant
#     LLM confirms the pairing before emitting a finding.
#
#   Offline (fallback when no filter literal is available):
#     Embed all unique values; flag pairs whose cosine similarity is high
#     (same concept) but edit distance is large (not a typo).  LLM confirms
#     the cluster and identifies the canonical form.
#
# Cross-table detection (entry level, see investigate_entity_representation_cross_table):
#   FK values that are absent from the PK domain but have high embedding
#   similarity to a PK value → JOIN will silently return zero rows.
# ═════════════════════════════════════════════════════════════════════════════

import math as _math
from contextlib import contextmanager as _contextmanager
from contextvars import ContextVar as _ContextVar
from collections.abc import Iterator as _Iterator


# ── Embedding utilities (local copies to avoid circular import) ───────────────

_ER_EMBED_MODEL = "text-embedding-3-small"
_ER_EMBED_CACHE: dict[tuple[str, str], list[float]] = {}
_ER_EMBED_CACHE_CONTEXT: _ContextVar[
    dict[tuple[str, str], list[float]] | None
] = _ContextVar("entity_representation_embedding_cache", default=None)


@_contextmanager
def entity_representation_embedding_cache(
    cache: dict[tuple[str, str], list[float]],
) -> _Iterator[None]:
    """Bind semantic embedding reuse to one detector-bank execution scope."""

    token = _ER_EMBED_CACHE_CONTEXT.set(cache)
    try:
        yield
    finally:
        _ER_EMBED_CACHE_CONTEXT.reset(token)


def _er_get_embeddings(values: list[str], model: str) -> list[list[float]]:
    """Batch-fetch embeddings with the active detector-bank cache."""
    cache = _ER_EMBED_CACHE_CONTEXT.get()
    if cache is None:  # Backward-compatible scope for direct legacy calls.
        cache = _ER_EMBED_CACHE
    results: list[list[float] | None] = [None] * len(values)
    to_fetch: list[tuple[int, str]] = []
    for i, v in enumerate(values):
        key = (model, v)
        if key in cache:
            results[i] = cache[key]
        else:
            to_fetch.append((i, v))
    if to_fetch:
        idxs, texts = zip(*to_fetch)
        embeddings = get_embeddings(list(texts), model)
        for idx, emb in zip(idxs, embeddings, strict=True):
            cache[(model, values[idx])] = emb
            results[idx] = emb
    return results  # type: ignore[return-value]


def _er_cosine_sim(a: list[float], b: list[float]) -> float:
    return cosine_similarity(a, b)


def _has_garbled_encoding(s: str) -> bool:
    """Return True if *s* contains UTF-8-read-as-latin1 encoding artifacts.

    These byte sequences (Â, â+\x80, Ã, etc.) are characteristic of multibyte
    UTF-8 decoded as ISO-8859-1, producing noise that must not be mistaken for
    a synonym pair by the ER investigator.
    """
    if not any(ord(c) > 127 for c in s):
        return False
    _MARKERS = ('â', 'Â', 'Ã', 'ä', 'Å', '\x80', '\x94', '\x93', '\x82', '\x88')
    return any(m in s for m in _MARKERS)


def _is_literal_typo(match: str, literal: str, max_norm_dist: float = 0.34) -> bool:
    """Return True if *match* is a character-level corruption of *literal*.

    A genuine entity-representation variant uses DIFFERENT words for the same
    concept (e.g. "United States"/"American"), so it differs from the literal in
    most of its characters. A value that merely transposes/substitutes a few
    characters (e.g. "Untied Kingdom" vs "United Kingdom", "Klaoyan" vs
    "Kaloyan") is a value_corruption typo, not a synonym/abbreviation. Q-Aware,
    when anchored on a literal that does NOT match the injected cell, tends to
    latch onto such typos — this guard suppresses those false positives.

    The check is symmetric and length-normalised: a small normalised edit
    distance means the two strings share most characters → likely a typo.
    """
    m, lit = match.strip(), literal.strip()
    if not m or not lit:
        return False
    norm = _levenshtein(m, lit) / max(len(m), len(lit))
    return norm < max_norm_dist


def _oracle_pair_hint(config: "DenoiseConfig", table: "TableData",
                      col_name: str, want_type: str) -> str:
    """Oracle-experiment hint string, or "" when no mappings are configured.

    Returns a prompt fragment listing the ground-truth variant↔canonical pairs of
    type *want_type* recorded for this (entry, table, column). Used only when
    ``config.oracle_er_mappings`` is set (investigator_oracle_eval.ipynb); for all
    normal runs the field is None and this returns "" — leaving prompts unchanged.
    """
    m = getattr(config, "oracle_er_mappings", None)
    if not m:
        return ""
    pairs = m.get((table.entry_id, table.table_name, col_name), [])
    pairs = [(c, o) for (c, o, vt) in pairs if vt == want_type]
    if not pairs:
        return ""
    # de-dup while preserving order
    seen: set = set()
    uniq = []
    for c, o in pairs:
        if (c, o) not in seen:
            seen.add((c, o)); uniq.append((c, o))
    listed = "; ".join(f'"{c}" is a {want_type} of "{o}"' for c, o in uniq)
    return (
        f"\n\nREFERENCE (known ground-truth variants present in this column): "
        f"{listed}. Use this reference to inform your answer; still verify each "
        f"value is actually present before flagging it."
    )


# ── Thresholds ────────────────────────────────────────────────────────────────

@dataclass(frozen=True)
class EntityRepresentationThresholds:
    min_unique_values: int   = 2     # skip columns with too few distinct values
    min_value_len: int       = 2     # skip single-character values
    edit_dist_min: int       = 1     # pairs with edit distance ≤ this are typo territory
    llm_confidence: float    = 0.60  # minimum LLM confidence to emit a finding
    max_unique_for_llm: int  = 30    # skip offline scan when column has more unique values
    qa_edit_min: int         = 1     # Q-Aware: edit distance floor (≤ this → value_corruption)


ER_THRESHOLDS = EntityRepresentationThresholds()

_ER_CONFIRM_SYSTEM = (
    "You are a data-quality expert. Decide whether two values refer to the "
    "same real-world concept through a synonym or abbreviation. "
    "Be strict: only confirm when the mapping is unambiguous. "
    "Return JSON only."
)

_ER_CLUSTER_SYSTEM = (
    "You are a data-quality expert. Given a list of values from a single "
    "database column, decide whether any of them refer to the same real-world "
    "concept through synonyms or abbreviations. "
    "Be strict: only group values whose equivalence is unambiguous. "
    "Return JSON only."
)

_ER_SCAN_SYSTEM = (
    "You are a data-quality expert specialising in entity representation errors "
    "in database tables. Given the unique values in a column, identify ALL groups "
    "of values that represent the SAME real-world concept through synonyms or "
    "abbreviations. "
    "Rules: "
    "(1) Only group values whose equivalence is UNAMBIGUOUS — e.g. "
    "'Clothes'/'Apparel', 'no'/'declined', 'FL'/'Florida', "
    "'3'/'Three', '1'/'One', 'Los Angeles'/'LA', 'PhD'/'Doctor of Philosophy'. "
    "(2) Do NOT group merely related, opposite, or overlapping concepts — only true synonyms. "
    "(3) Do NOT group values that are simply different entities with different names "
    "(e.g. different people in a name column, different product categories). "
    "(4) For status/categorical columns, only group values that mean the EXACT same state "
    "(e.g. 'active'/'enabled') — NEVER group values that are different states "
    "(e.g. 'active' vs 'completed'). "
    "(5) You MUST check every value in the list — return ALL synonym groups, not just the first one. "
    "(6) When uncertain, do NOT create a group. "
    "Return JSON only."
)

_ER_QA_SYSTEM = (
    "You are a data-quality expert. A SQL query filters on a specific value. "
    "Determine which column value (if any) represents the same real-world concept "
    "as the SQL filter value through a synonym or abbreviation. "
    "This includes numeric word-forms (e.g. '3' and 'Three', '1' and 'First'), "
    "city abbreviations (e.g. 'Los Angeles' and 'LA'), and standard abbreviations "
    "(e.g. 'PhD' and 'Doctor of Philosophy'). "
    "Be strict: only confirm unambiguous equivalences. "
    "Return JSON only."
)

_ER_ORACLE_MARK_SYSTEM = (
    "You are a data-quality expert. You are given the distinct values of a single "
    "database column and a reference dictionary of known equivalent-value pairs "
    "(a global vocabulary — many entries will be irrelevant to this column). "
    "Identify column values that are an inconsistent surface form of the SAME "
    "real-world concept as ANOTHER value that is also present in this column. "
    "Rules: (1) only flag a value when an equivalent form is genuinely present among "
    "the listed column values; (2) ignore reference pairs whose forms are not both "
    "present; (3) the flagged value is the variant to normalise, the other is the "
    "value it should become. Be strict. Return JSON only."
)


class EntityRepresentationInvestigator:
    """Per-column entity-representation detector (synonym / abbreviation).

    Runs Q-Aware detection first when SQL filter literals are available via
    ``config.step_context``, then falls back to the offline embedding scan.
    """
    error_category = "entity_representation"

    def __init__(self, thresholds: EntityRepresentationThresholds = ER_THRESHOLDS):
        self.T = thresholds

    # ── Oracle experiment: reference-dictionary-assisted detection ────────────
    # Active ONLY when config.oracle_er_reference is set (investigator_oracle_eval).
    # The agent is handed the column's distinct values plus a GLOBAL vocabulary of
    # known variant pairs (most irrelevant to this column) and asked, in one LLM
    # call, to MARK which column values are real inconsistencies. Returns None in
    # normal runs so behaviour is completely unchanged when no reference is given.

    def _oracle_want_type(self) -> str | None:
        ec = self.error_category
        if ec == "entity_representation_synonym":
            return "synonym"
        if ec == "entity_representation_abbreviation":
            return "abbreviation"
        return None  # combined ER agent is not part of the oracle experiment

    def _oracle_investigate(self, table: TableData, col_name: str,
                            config: DenoiseConfig) -> "list[ErrorFinding] | None":
        want = self._oracle_want_type()
        if want is None:
            return None
        ref = getattr(config, "oracle_er_reference", None)
        if not ref:
            return None
        return self._oracle_mark_investigate(table, col_name, ref, want, config)

    def _oracle_mark_investigate(self, table: TableData, col_name: str,
                                 ref: dict, want: str,
                                 config: DenoiseConfig) -> list[ErrorFinding]:
        global_pairs = ref.get(want) or []     # [(variant, canonical), ...]
        if not global_pairs:
            return []
        values, row_idxs = _col_values(table, col_name)
        present = {str(v) for v in values if v is not None and str(v).strip()}
        if len(present) < 2 or len(present) > 80:
            return []
        # Relevance lookup: keep reference pairs whose variant OR canonical appears
        # in this column. This naturally mixes real errors (both forms present) with
        # distractors (only one form present) — so the LLM must discriminate.
        candidates = [(var, can) for (var, can) in global_pairs
                      if str(var) in present or str(can) in present]
        if not candidates:
            return []
        # The LLM identifies which two present values are equivalent; WE resolve
        # direction by frequency (the injector always makes the variant the
        # minority form), mirroring the offline scan. This avoids trusting the
        # LLM's variant/canonical labelling, which it often gets backwards.
        equiv_pairs = self._oracle_mark(col_name, sorted(present), candidates, want, config)
        counts = {v: sum(1 for u in values if str(u) == v) for v in present}
        findings: list[ErrorFinding] = []
        flagged_vals: set = set()
        for a, b in equiv_pairs:
            variant = a if counts.get(a, 0) <= counts.get(b, 0) else b
            canonical = b if variant == a else a
            if variant in flagged_vals:
                continue
            flagged_vals.add(variant)
            rows = [ri for ri, v in zip(row_idxs, values) if str(v) == variant]
            if rows:
                findings.append(ErrorFinding(
                    table_name=table.table_name,
                    column=col_name,
                    description=(f"Value '{variant}' is a {want} variant of "
                                 f"'{canonical}' (reference-assisted, both present "
                                 f"in '{col_name}')."),
                    error_category=self.error_category,
                    suggested_fix=f"Normalize '{variant}' to '{canonical}'.",
                    row_indices=sorted(set(rows)),
                ))
        return findings

    def _oracle_mark(self, col_name: str, column_values: list[str],
                     candidate_pairs: list[tuple[str, str]], want: str,
                     config: DenoiseConfig) -> list[tuple[str, str]]:
        """Return equivalent (a, b) pairs the LLM confirms, both present in column.

        Direction (which is the error) is decided later by frequency, not here.
        """
        vals_block = "\n".join(f'- "{v}"' for v in column_values)
        ref_block  = "\n".join(f'- "{var}" == "{can}"' for var, can in candidate_pairs)
        other = "abbreviation" if want == "synonym" else "synonym"
        prompt = (
            f'Column: "{col_name}"\n\n'
            f'Distinct values present in this column:\n{vals_block}\n\n'
            f'Reference dictionary of known {want.upper()} pairs '
            f'(global — many may be irrelevant here):\n{ref_block}\n\n'
            f'Find every PAIR of values, BOTH present in the column above, that are '
            f'{want}s of each other (same real-world concept, different surface form). '
            f'Only report a pair when BOTH of its values appear among the column '
            f'values. Do NOT report {other}s.\n\n'
            f'Return JSON: {{"pairs": [{{"a": "<one present value>", '
            f'"b": "<the other present value>"}}, ...]}}. '
            f'If none, return {{"pairs": []}}.'
        )
        try:
            raw = _llm_call_json(prompt, config.model_name, _ER_ORACLE_MARK_SYSTEM)
        except Exception as exc:
            warnings.warn(f"[oracle-mark] failed for {col_name!r}: {exc!r}")
            return []
        present_set = set(column_values)
        out: list[tuple[str, str]] = []
        seen: set = set()
        if isinstance(raw, dict):
            for e in (raw.get("pairs") or []):
                if not isinstance(e, dict):
                    continue
                a = e.get("a"); b = e.get("b")
                if a in present_set and b in present_set and a != b:
                    key = frozenset((a, b))
                    if key not in seen:
                        seen.add(key); out.append((a, b))
        return out

    # ── Public interface ──────────────────────────────────────────────────────

    def investigate(self, table: TableData, col_name: str,
                    config: DenoiseConfig) -> list[ErrorFinding]:
        T = self.T
        values, row_idxs = _col_values(table, col_name)
        non_blank = [
            (ri, v) for ri, v in zip(row_idxs, values)
            if not _looks_blank(v) and isinstance(v, str) and len(v) >= T.min_value_len
        ]
        if len(non_blank) < T.min_unique_values:
            return []

        nb_values = [v for _, v in non_blank]
        col_type  = detect_column_type(nb_values)
        semantics = detect_column_semantics(col_name, nb_values, col_type)

        if semantics in (ColumnSemantics.ID, ColumnSemantics.CODE):
            return []
        if col_type not in (ColumnType.STRING, ColumnType.CATEGORICAL):
            return []

        unique_vals = sorted({
            v for _, v in non_blank
            if not v.strip().lstrip("-").replace(".", "", 1).isdigit()
        })
        if len(unique_vals) < T.min_unique_values:
            return []

        # Q-Aware path (highest confidence — run first)
        qa = self._qa_investigate(table, col_name, non_blank, unique_vals, semantics, config)
        if qa:
            return qa

        # Offline path (embedding scan + LLM)
        return self._offline_investigate(table, col_name, non_blank, unique_vals, semantics, config)

    # ── Q-Aware detection ─────────────────────────────────────────────────────

    def _qa_investigate(self, table: TableData, col_name: str,
                        non_blank: list[tuple[int, str]],
                        unique_vals: list[str],
                        semantics: ColumnSemantics,
                        config: DenoiseConfig) -> list[ErrorFinding]:
        T = self.T
        step_ctx = getattr(config, "step_context", None)
        if step_ctx is None:
            return []
        filter_literals: dict = getattr(step_ctx, "filter_literals", {}) or {}
        relevant = [
            lit for (tname, cname), lit in filter_literals.items()
            if cname == col_name and tname == table.table_name
            and isinstance(lit, str) and lit.strip()
        ]
        if not relevant:
            return []

        unique_set = {v for _, v in non_blank}
        findings: list[ErrorFinding] = []
        for literal in relevant:
            literal_present = literal in unique_set

            # Other values that are far enough from the literal to not be typos
            others = [
                v for v in unique_vals
                if v != literal and _levenshtein(v, literal) > T.qa_edit_min
            ]
            if not others:
                continue

            # Case B pre-filter: sparse columns (< 2 other candidates) generate
            # most FPs — skip rather than burning an LLM call on a near-empty column.
            # Exception: numeric literals (e.g. '3') paired with a single word-form
            # ('Third') legitimately have only 1 candidate — allow them through.
            literal_is_numeric = literal.strip().lstrip("-").replace(".", "", 1).isdigit()
            if literal_present and len(others) < 2 and not literal_is_numeric:
                continue

            if not literal_present:
                # ── Case A: literal absent (full/cross-table corruption) ──────
                # Ask: which column value represents the same concept as the literal?
                cand_block = "\n".join(f'- "{v}"' for v in others)
                prompt = (
                    f'SQL filter value: "{literal}"\n'
                    f'Column: "{col_name}"  (semantics: {semantics.value})\n\n'
                    f'The exact filter value is absent from the column. '
                    f'Which of the following column values (if any) represents '
                    f'the same real-world concept as the filter value through a '
                    f'synonym or abbreviation?\n\n'
                    f'Column values:\n{cand_block}\n\n'
                    f'Return JSON: {{"match": "<matching value or null>", '
                    f'"type": "synonym"|"abbreviation"|null, '
                    f'"confidence": <0.0-1.0>}}'
                )
            else:
                # ── Case B: literal present but other values may also exist ──
                # Within-table ER: some rows were renamed to a synonym while
                # others kept the original. The SQL filter still matches those
                # rows but silently excludes the renamed ones.
                # Ask: are any other column values synonyms of the literal?
                cand_block = "\n".join(f'- "{v}"' for v in others)
                prompt = (
                    f'SQL filter value: "{literal}"\n'
                    f'Column: "{col_name}"  (semantics: {semantics.value})\n\n'
                    f'The column contains "{literal}" (the SQL filter value) '
                    f'but also contains other values. Some of those other values '
                    f'may represent the same real-world concept as "{literal}" '
                    f'through a synonym or abbreviation — meaning'
                    f'those rows would be incorrectly excluded by the SQL filter.\n\n'
                    f'Other column values:\n{cand_block}\n\n'
                    f'Which of these (if any) is an unambiguous synonym, '
                    f'abbreviation for "{literal}"?\n'
                    f'Be strict: only flag when the equivalence is unambiguous. '
                    f'Do NOT flag values that are merely related or that could '
                    f'be different entities.\n\n'
                    f'Return JSON: {{"match": "<matching value or null>", '
                    f'"type": "synonym"|"abbreviation"|null, '
                    f'"confidence": <0.0-1.0>}}'
                )

            try:
                raw = _llm_call_json(prompt, config.model_name, _ER_QA_SYSTEM)
                if not isinstance(raw, dict):
                    continue
                match_val = raw.get("match")
                vtype     = raw.get("type")
                conf      = float(raw.get("confidence", 0))
                if not match_val or match_val not in others:
                    continue
                if _has_garbled_encoding(match_val):
                    continue
                # Suppress typo matches: when the literal does not anchor the
                # injected cell, the LLM may match a value_corruption typo of the
                # literal (e.g. "Untied Kingdom"). Those are not ER variants.
                if _is_literal_typo(match_val, literal):
                    continue
                # Case B (literal present) requires higher confidence to avoid FPs
                threshold = (
                    min(T.llm_confidence + 0.20, 1.0)
                    if literal_present else T.llm_confidence
                )
                if conf < threshold:
                    continue
            except Exception as exc:
                warnings.warn(f"[entity_representation] Q-Aware LLM failed for {col_name!r}: {exc!r}")
                continue

            flagged = [ri for ri, v in non_blank if v == match_val]
            if flagged:
                findings.append(ErrorFinding(
                    table_name=table.table_name,
                    column=col_name,
                    description=(
                        f"Value '{match_val}' appears to be a {vtype or 'variant'} of "
                        f"'{literal}' (expected by SQL filter). "
                        f"Rows with '{match_val}' are silently excluded by the filter."
                    ),
                    error_category="entity_representation",
                    suggested_fix=f"Normalize '{match_val}' to '{literal}'.",
                    confidence=conf,
                    row_indices=sorted(set(flagged)),
                ))
        return findings

    # ── Offline detection ─────────────────────────────────────────────────────

    def _offline_investigate(self, table: TableData, col_name: str,
                             non_blank: list[tuple[int, str]],
                             unique_vals: list[str],
                             semantics: ColumnSemantics,
                             config: DenoiseConfig) -> list[ErrorFinding]:
        T = self.T
        if len(unique_vals) < 2 or len(unique_vals) > T.max_unique_for_llm:
            return []

        # NAME columns with many distinct values are proper-noun entity lists
        # (e.g. shop names, person names) — different values are different entities,
        # not synonyms. Allow NAME columns with few unique values (categorical labels
        # like job titles) through; block high-cardinality proper-noun columns.
        if semantics == ColumnSemantics.NAME and len(unique_vals) > 5:
            return []

        # Single LLM call over all unique values — ask which form groups
        # exist without any embedding pre-filter.
        vals_block = "\n".join(f'- "{v}"' for v in unique_vals)
        status_note = (
            " IMPORTANT: This is a status/categorical column — only flag values "
            "that mean the EXACT same state (true synonyms). Different states "
            "are NOT synonyms even if related."
            if semantics in (ColumnSemantics.STATUS, ColumnSemantics.GENERAL)
            else ""
        )
        prompt = (
            f'Column: "{col_name}"  (semantics: {semantics.value})\n\n'
            f'Unique values present in this column:\n{vals_block}\n\n'
            f'Task: Identify ALL groups of values that represent the SAME '
            f'real-world concept through synonyms or abbreviations. '
            f'You MUST check every value in the list exhaustively — do not stop '
            f'after finding the first group.{status_note}\n\n'
            f'Rules:\n'
            f'- Each group must contain at least two values from the list above.\n'
            f'- Only group values whose equivalence is UNAMBIGUOUS.\n'
            f'- Do NOT group merely related, opposite, or different entities.\n'
            f'- If in doubt, do NOT create a group.\n\n'
            f'Return ALL groups in JSON:\n'
            f'{{"groups": [{{"canonical": "<most complete/formal form>", '
            f'"variants": ["<other form(s) present in the column>"], '
            f'"confidence": <0.0-1.0>}}, ...]}}\n'
            f'If no equivalent groups exist, return {{"groups": []}}'
        )
        try:
            raw = _llm_call_json(prompt, config.model_name, _ER_SCAN_SYSTEM)
            groups = (raw.get("groups") or []) if isinstance(raw, dict) else []
        except Exception as exc:
            warnings.warn(f"[entity_representation] offline scan failed for {col_name!r}: {exc!r}")
            return []

        if not groups:
            return []

        # STATUS/GENERAL columns are high-FP sources — require higher confidence.
        # All offline findings (no SQL anchor) require at least 0.80 to reduce
        # spurious synonym detections in clean columns.
        conf_threshold = (
            min(T.llm_confidence + 0.25, 1.0)
            if semantics in (ColumnSemantics.STATUS, ColumnSemantics.GENERAL)
            else max(T.llm_confidence, 0.80)
        )

        unique_set = set(unique_vals)
        findings: list[ErrorFinding] = []
        for grp in groups:
            canonical = grp.get("canonical", "")
            variants  = grp.get("variants") or []
            conf      = float(grp.get("confidence", 0))
            if conf < conf_threshold:
                continue
            # Validate all returned values actually exist in the column
            all_forms   = {canonical} | set(variants)
            present     = all_forms & unique_set
            if len(present) < 2 or canonical not in present:
                continue

            # Skip pairs where any form shows garbled UTF-8 encoding artifacts —
            # those are value_corruption, not entity_representation.
            if any(_has_garbled_encoding(v) for v in present):
                continue

            # Use occurrence frequency to identify the minority form(s) rather
            # than trusting the LLM's "canonical" label. The injector always
            # inserts the synonym into a minority of rows, so the form that
            # appears less often is the erroneous one.
            # When counts are tied (e.g. both forms appear exactly once), frequency
            # gives no signal — fall back to the LLM's canonical label, which at
            # least reflects which form is more complete/formal.
            counts = {v: sum(1 for _, u in non_blank if u == v) for v in present}
            max_count = max(counts.values())
            min_count = min(counts.values())
            if max_count > min_count:
                majority_val = max(counts, key=lambda v: counts[v])
            else:
                majority_val = canonical if canonical in present else next(iter(present))
            minority_forms = present - {majority_val}
            # Drop variants that are mere character-corruptions (typos) of the
            # canonical — those are value_corruption, not entity-representation.
            # The offline scan otherwise vacuums up misspelling injections
            # (e.g. "Cloths"/"Clothes", "wroking"/"working") as false synonyms.
            minority_forms = {v for v in minority_forms
                              if not _is_literal_typo(v, majority_val)}
            if not minority_forms:
                continue
            flagged = [ri for ri, v in non_blank if v in minority_forms]
            if flagged:
                findings.append(ErrorFinding(
                    table_name=table.table_name,
                    column=col_name,
                    description=(
                        f"Values {sorted(present)} in '{col_name}' appear to refer to "
                        f"the same concept with inconsistent representations. "
                        f"Canonical: '{majority_val}'."
                    ),
                    error_category="entity_representation",
                    suggested_fix=f"Normalize variant(s) to '{majority_val}'.",
                    confidence=conf,
                    row_indices=sorted(set(flagged)),
                ))
        return findings

    # ── LLM helpers ───────────────────────────────────────────────────────────

    def _llm_confirm_pair(self, v1: str, v2: str, col_name: str,
                          semantics: ColumnSemantics,
                          config: DenoiseConfig) -> tuple[bool, str | None]:
        """Return (confirmed, variant_type) for a single pair."""
        prompt = (
            f'Column: "{col_name}"  (semantics: {semantics.value})\n'
            f'Value A: "{v1}"\n'
            f'Value B: "{v2}"\n\n'
            f'Are A and B synonyms or abbreviations of the same '
            f'real-world concept — not merely related, but the *same* thing?\n\n'
            f'Return JSON: {{"same_concept": true|false, '
            f'"type": "synonym"|"abbreviation"|null, '
            f'"confidence": <0.0-1.0>}}'
        )
        try:
            raw = _llm_call_json(prompt, config.model_name, _ER_CONFIRM_SYSTEM)
            if isinstance(raw, dict) and raw.get("same_concept"):
                if float(raw.get("confidence", 0)) >= self.T.llm_confidence:
                    return True, raw.get("type")
        except Exception as exc:
            warnings.warn(f"[entity_representation] pair confirm failed: {exc!r}")
        return False, None

    def _llm_confirm_cluster(self, values: list[str], col_name: str,
                             semantics: ColumnSemantics,
                             config: DenoiseConfig) -> str | None:
        """Return the canonical form if the cluster is confirmed, else None."""
        vals_block = "\n".join(f"- {v}" for v in values)
        prompt = (
            f'Column: "{col_name}"  (semantics: {semantics.value})\n'
            f'Values found in this column:\n{vals_block}\n\n'
            f'Do any of these refer to the *same* real-world concept through '
            f'synonyms or abbreviations?\n'
            f'Identify the most complete / formal (canonical) form if yes.\n\n'
            f'Return JSON: {{"same_concept": true|false, '
            f'"canonical": "<canonical value or null>", '
            f'"confidence": <0.0-1.0>}}'
        )
        try:
            raw = _llm_call_json(prompt, config.model_name, _ER_CLUSTER_SYSTEM)
            if isinstance(raw, dict) and raw.get("same_concept"):
                if float(raw.get("confidence", 0)) >= self.T.llm_confidence:
                    canonical = raw.get("canonical")
                    if isinstance(canonical, str) and canonical in values:
                        return canonical
                    # Fall back to the longest value as canonical
                    return max(values, key=len)
        except Exception as exc:
            warnings.warn(f"[entity_representation] cluster confirm failed: {exc!r}")
        return None


# ─────────────────────────────────────────────────────────────────────────────
# Synonym-only investigator
# ─────────────────────────────────────────────────────────────────────────────

_ER_SYNONYM_QA_SYSTEM = (
    "You are a data-quality expert. A SQL query filters on a specific value. "
    "Determine if any column value is a SYNONYM of the SQL filter value — meaning "
    "a different word or representation with the same meaning "
    "(e.g. 'Clothes'/'Apparel', 'Fall'/'Autumn', 'Won'/'Succeeded', "
    "'no'/'declined', '3'/'Three', '3'/'Third', '1'/'First', '2'/'Second', "
    "'200'/'two hundred'). "
    "Do NOT flag abbreviations or shortened forms (e.g. 'FL'/'Florida', "
    "'PhD'/'Doctor of Philosophy', 'LA'/'Los Angeles'). "
    "Be strict: only confirm unambiguous synonyms. Return JSON only."
)

_ER_SYNONYM_SCAN_SYSTEM = (
    "You are a data-quality expert. Given unique column values, identify groups "
    "that represent the SAME concept through SYNONYMS only — different words or "
    "representations with the same meaning "
    "(e.g. 'Clothes'/'Apparel', 'Fall'/'Autumn', 'Won'/'Succeeded', "
    "'no'/'declined', '3'/'Three', '3'/'Third', '1'/'First', '2'/'Second', "
    "'200'/'two hundred'). "
    "Do NOT include abbreviations or shortened forms (e.g. 'FL'/'Florida', "
    "'PhD'/'Doctor of Philosophy', 'LA'/'Los Angeles'). "
    "Be strict: only group when the synonym relationship is unambiguous. "
    "Return JSON only."
)

_ER_QUESTION_ANCHOR_SYSTEM = (
    "You are a data-quality expert. A natural-language question mentions a concept, "
    "but the mention is NOT an exact SQL filter literal and is NOT automatically the "
    "database's canonical representation. Use the question mention only as semantic "
    "evidence. Identify a column value only when it is an anomalous alternate "
    "representation relative to the column's other values and frequencies. Never flag "
    "the dominant compatible database form merely because it paraphrases the question. "
    "Return JSON only."
)


def _question_anchor_candidate(
    *,
    table: TableData,
    col_name: str,
    non_blank: list[tuple[int, str]],
    unique_vals: list[str],
    semantics: ColumnSemantics,
    anchor: str,
    relation: str,
    model_name: str,
) -> tuple[str, str, float] | None:
    """Find a minority representation using a question phrase as non-literal evidence."""

    counts = Counter(value for _, value in non_blank)
    values_block = "\n".join(
        f'- "{value}" (count={counts[value]})' for value in unique_vals
    )
    relation_text = (
        "SYNONYM (different wording with the same meaning)"
        if relation == "synonym"
        else "ABBREVIATION (a shortened or contracted form)"
    )
    exclusion = (
        "Do NOT flag abbreviations."
        if relation == "synonym"
        else "Do NOT flag synonyms."
    )
    prompt = (
        f'Natural-language question mention: "{anchor}"\n'
        f'Column: "{col_name}"  (semantics: {semantics.value})\n\n'
        f'Column values and frequencies:\n{values_block}\n\n'
        f'Which ONE column value, if any, is an anomalous {relation_text} of the '
        f'intended concept? {exclusion} The question mention is semantic evidence, not '
        f'an exact SQL literal. Prefer a minority alternate form when a more common '
        f'compatible database form exists. Do not flag the common compatible form '
        f'merely because it paraphrases the question.\n\n'
        f'Return JSON: {{"match": "<anomalous column value or null>", '
        f'"canonical": "<compatible question or column form or null>", '
        f'"confidence": <0.0-1.0>}}'
    )
    raw = _llm_call_json(prompt, model_name, _ER_QUESTION_ANCHOR_SYSTEM)
    if not isinstance(raw, dict):
        return None
    match = raw.get("match")
    canonical = raw.get("canonical")
    try:
        confidence = float(raw.get("confidence", 0))
    except (TypeError, ValueError):
        return None
    if not isinstance(match, str) or match not in counts:
        return None
    if not isinstance(canonical, str) or not canonical.strip() or canonical == match:
        return None
    if _has_garbled_encoding(match) or _is_literal_typo(match, anchor):
        return None

    # When both forms occur in the data, the injected representation must be the
    # lower-frequency form under the benchmark's majority convention.
    if canonical in counts and counts[match] >= counts[canonical]:
        return None

    # If the model merely echoes a frequent column token contained in a longer
    # natural-language phrase ("friendly" for "friendly games"), it is identifying
    # the compatible database form, not an anomalous representation.
    match_folded = match.casefold().strip()
    anchor_folded = anchor.casefold().strip()
    if (
        canonical not in counts
        and match_folded in anchor_folded
        and counts[match] > min(counts.values())
    ):
        return None
    return match, canonical, confidence


class SynonymInvestigator(EntityRepresentationInvestigator):
    """ER investigator restricted to synonym-type errors only.

    Shares all logic with EntityRepresentationInvestigator but uses
    synonym-focused prompts that explicitly exclude abbreviations.
    Error category is 'entity_representation_synonym' so findings are
    tracked separately from the combined agent.

    Like AbbreviationInvestigator, CODE-named columns are NOT skipped because
    many synonym injections land in *_code / *_type columns (job_title_code,
    document_status_code, treatment_type_code, etc.).
    """

    error_category = "entity_representation_synonym"

    def investigate(self, table: TableData, col_name: str,
                    config: DenoiseConfig) -> list[ErrorFinding]:
        # Oracle experiment: dictionary-driven path (None ⇒ normal run, proceed)
        oracle = self._oracle_investigate(table, col_name, config)
        if oracle is not None:
            return oracle
        T = self.T
        values, row_idxs = _col_values(table, col_name)
        non_blank = [
            (ri, v) for ri, v in zip(row_idxs, values)
            if not _looks_blank(v) and isinstance(v, str) and len(v) >= T.min_value_len
        ]
        if len(non_blank) < T.min_unique_values:
            return []

        nb_values = [v for _, v in non_blank]
        col_type  = detect_column_type(nb_values)
        semantics = detect_column_semantics(col_name, nb_values, col_type)

        # Skip ID only — CODE columns intentionally allowed (synonym injections
        # frequently target *_code / *_type / *_status_code columns).
        if semantics == ColumnSemantics.ID:
            return []
        if col_type not in (ColumnType.STRING, ColumnType.CATEGORICAL):
            return []

        unique_vals = sorted({
            v for _, v in non_blank
            if not v.strip().lstrip("-").replace(".", "", 1).isdigit()
        })
        if len(unique_vals) < T.min_unique_values:
            return []

        qa = self._qa_investigate(table, col_name, non_blank, unique_vals,
                                  semantics, config)
        if qa:
            return qa
        return self._offline_investigate(table, col_name, non_blank, unique_vals,
                                         semantics, config)

    def _qa_investigate(self, table: TableData, col_name: str,
                        non_blank: list[tuple[int, str]],
                        unique_vals: list[str],
                        semantics: ColumnSemantics,
                        config: DenoiseConfig) -> list[ErrorFinding]:
        T = self.T
        step_ctx = getattr(config, "step_context", None)
        if step_ctx is None:
            return []
        filter_literals: dict = getattr(step_ctx, "filter_literals", {}) or {}
        relevant = [
            lit for (tname, cname), lit in filter_literals.items()
            if cname == col_name and tname == table.table_name
            and isinstance(lit, str) and lit.strip()
        ]
        if not relevant:
            return []

        if getattr(step_ctx, "value_evidence_source", "plan_literal") == "question_mention":
            anchor = relevant[0]
            try:
                candidate = _question_anchor_candidate(
                    table=table,
                    col_name=col_name,
                    non_blank=non_blank,
                    unique_vals=unique_vals,
                    semantics=semantics,
                    anchor=anchor,
                    relation="synonym",
                    model_name=config.model_name,
                )
            except Exception as exc:
                warnings.warn(
                    f"[synonym] question-anchor scan failed for {col_name!r}: "
                    f"{exc!r}"
                )
                return []
            if candidate is None:
                return []
            match_val, canonical, conf = candidate
            literal_present = anchor in {value for _, value in non_blank}
            threshold = (
                min(T.llm_confidence + 0.20, 1.0)
                if literal_present
                else T.llm_confidence
            )
            if conf < threshold:
                return []
            flagged = [ri for ri, value in non_blank if value == match_val]
            if not flagged:
                return []
            return [
                ErrorFinding(
                    table_name=table.table_name,
                    column=col_name,
                    description=(
                        f"Value '{match_val}' appears to be an anomalous synonym "
                        f"representation relative to question mention '{anchor}' and "
                        f"compatible form '{canonical}'."
                    ),
                    error_category=self.error_category,
                    suggested_fix=f"Normalize '{match_val}' to '{canonical}'.",
                    confidence=conf,
                    row_indices=sorted(set(flagged)),
                )
            ]

        unique_set = {v for _, v in non_blank}
        findings: list[ErrorFinding] = []
        for literal in relevant:
            literal_present = literal in unique_set
            others = [
                v for v in unique_vals
                if v != literal and _levenshtein(v, literal) > T.qa_edit_min
            ]
            if not others:
                continue
            literal_is_numeric = literal.strip().lstrip("-").replace(".", "", 1).isdigit()
            if literal_present and len(others) < 2 and not literal_is_numeric:
                continue

            cand_block = "\n".join(f'- "{v}"' for v in others)
            hint = _oracle_pair_hint(config, table, col_name, "synonym")
            if not literal_present:
                prompt = (
                    f'SQL filter value: "{literal}"\n'
                    f'Column: "{col_name}"  (semantics: {semantics.value})\n\n'
                    f'The exact filter value is absent from the column. '
                    f'Which of the following column values (if any) is a SYNONYM '
                    f'(different word, same meaning) of the filter value? '
                    f'Do NOT flag abbreviations.\n\n'
                    f'Column values:\n{cand_block}\n\n'
                    f'Return JSON: {{"match": "<matching value or null>", '
                    f'"confidence": <0.0-1.0>}}'
                ) + hint
            else:
                prompt = (
                    f'SQL filter value: "{literal}"\n'
                    f'Column: "{col_name}"  (semantics: {semantics.value})\n\n'
                    f'The column contains "{literal}" (the SQL filter value) '
                    f'but also other values. Which of these (if any) is an '
                    f'unambiguous SYNONYM (different word, same meaning) for '
                    f'"{literal}"? Do NOT flag abbreviations.\n\n'
                    f'Other column values:\n{cand_block}\n\n'
                    f'Return JSON: {{"match": "<matching value or null>", '
                    f'"confidence": <0.0-1.0>}}'
                ) + hint

            try:
                raw = _llm_call_json(prompt, config.model_name, _ER_SYNONYM_QA_SYSTEM)
                if not isinstance(raw, dict):
                    continue
                match_val = raw.get("match")
                conf = float(raw.get("confidence", 0))
                if not match_val or match_val not in others:
                    continue
                if _has_garbled_encoding(match_val):
                    continue
                # Suppress typo matches (value_corruption of the literal, not a synonym)
                if _is_literal_typo(match_val, literal):
                    continue
                threshold = (
                    min(T.llm_confidence + 0.20, 1.0)
                    if literal_present else T.llm_confidence
                )
                if conf < threshold:
                    continue
            except Exception as exc:
                warnings.warn(f"[synonym] Q-Aware failed for {col_name!r}: {exc!r}")
                continue

            flagged = [ri for ri, v in non_blank if v == match_val]
            if flagged:
                findings.append(ErrorFinding(
                    table_name=table.table_name,
                    column=col_name,
                    description=(
                        f"Value '{match_val}' appears to be a synonym of "
                        f"'{literal}' (expected by SQL filter). "
                        f"Rows with '{match_val}' are silently excluded."
                    ),
                    error_category=self.error_category,
                    suggested_fix=f"Normalize '{match_val}' to '{literal}'.",
                    confidence=conf,
                    row_indices=sorted(set(flagged)),
                ))
        return findings

    def _offline_investigate(self, table: TableData, col_name: str,
                             non_blank: list[tuple[int, str]],
                             unique_vals: list[str],
                             semantics: ColumnSemantics,
                             config: DenoiseConfig) -> list[ErrorFinding]:
        T = self.T
        if len(unique_vals) < 2 or len(unique_vals) > T.max_unique_for_llm:
            return []
        if semantics == ColumnSemantics.NAME and len(unique_vals) > 5:
            return []
        # High-cardinality CODE columns are true structured codes; skip them.
        if semantics == ColumnSemantics.CODE and len(unique_vals) > 15:
            return []

        vals_block = "\n".join(f'- "{v}"' for v in unique_vals)
        status_note = (
            " IMPORTANT: only flag values that mean the EXACT same state."
            if semantics in (ColumnSemantics.STATUS, ColumnSemantics.GENERAL)
            else ""
        )
        prompt = (
            f'Column: "{col_name}"  (semantics: {semantics.value})\n\n'
            f'Unique values:\n{vals_block}\n\n'
            f'Identify ALL groups of values that are SYNONYMS of each other '
            f'(different words, same meaning). Do NOT include abbreviations or '
            f'shortened forms. You MUST check every value '
            f'exhaustively.{status_note}\n\n'
            f'Return ALL groups in JSON:\n'
            f'{{"groups": [{{"canonical": "<most complete/formal form>", '
            f'"variants": ["<other form(s)>"], '
            f'"confidence": <0.0-1.0>}}, ...]}}\n'
            f'If no synonym groups exist, return {{"groups": []}}'
        ) + _oracle_pair_hint(config, table, col_name, "synonym")
        try:
            raw = _llm_call_json(prompt, config.model_name, _ER_SYNONYM_SCAN_SYSTEM)
            groups = (raw.get("groups") or []) if isinstance(raw, dict) else []
        except Exception as exc:
            warnings.warn(f"[synonym] offline scan failed for {col_name!r}: {exc!r}")
            return []

        if not groups:
            return []

        conf_threshold = (
            min(T.llm_confidence + 0.25, 1.0)
            if semantics in (ColumnSemantics.STATUS, ColumnSemantics.GENERAL)
            else max(T.llm_confidence, 0.85)
        )

        unique_set = set(unique_vals)
        findings: list[ErrorFinding] = []
        for grp in groups:
            canonical = grp.get("canonical", "")
            variants  = grp.get("variants") or []
            conf      = float(grp.get("confidence", 0))
            if conf < conf_threshold:
                continue
            all_forms = {canonical} | set(variants)
            present   = all_forms & unique_set
            if len(present) < 2 or canonical not in present:
                continue
            if any(_has_garbled_encoding(v) for v in present):
                continue

            counts = {v: sum(1 for _, u in non_blank if u == v) for v in present}
            max_count = max(counts.values())
            min_count = min(counts.values())
            if max_count > min_count:
                majority_val = max(counts, key=lambda v: counts[v])
            else:
                majority_val = canonical if canonical in present else next(iter(present))
            minority_forms = present - {majority_val}
            # Drop variants that are mere character-corruptions (typos) of the
            # canonical — those are value_corruption, not entity-representation.
            # The offline scan otherwise vacuums up misspelling injections
            # (e.g. "Cloths"/"Clothes", "wroking"/"working") as false synonyms.
            minority_forms = {v for v in minority_forms
                              if not _is_literal_typo(v, majority_val)}
            if not minority_forms:
                continue
            flagged = [ri for ri, v in non_blank if v in minority_forms]
            if flagged:
                findings.append(ErrorFinding(
                    table_name=table.table_name,
                    column=col_name,
                    description=(
                        f"Values {sorted(present)} in '{col_name}' appear to be "
                        f"synonyms. Canonical: '{majority_val}'."
                    ),
                    error_category=self.error_category,
                    suggested_fix=f"Normalize variant(s) to '{majority_val}'.",
                    confidence=conf,
                    row_indices=sorted(set(flagged)),
                ))
        return findings


# ─────────────────────────────────────────────────────────────────────────────
# Abbreviation-only investigator
# ─────────────────────────────────────────────────────────────────────────────

_ER_ABBREVIATION_QA_SYSTEM = (
    "You are a data-quality expert. A SQL query filters on a specific value. "
    "Determine if any column value is an ABBREVIATION of the SQL filter value "
    "(or vice versa) — meaning a shortened or contracted form. "
    "This includes initials ('PhD'/'Doctor of Philosophy'), geographic codes "
    "('FL'/'Florida', 'NY'/'New York'), "
    "and other shortened forms ('U.S.'/'United States', 'A&SCI'/'Arts & Science'). "
    "Do NOT flag numeric word-forms ('3'/'Three', '200'/'two hundred') — those are synonyms. "
    "Do NOT flag synonyms (different words with the same meaning). "
    "Be strict: only confirm unambiguous abbreviations. Return JSON only."
)

_ER_ABBREVIATION_SCAN_SYSTEM = (
    "You are a data-quality expert. Given unique column values, identify groups "
    "that represent the SAME concept through ABBREVIATIONS only — shortened or "
    "contracted forms (e.g. 'FL'/'Florida', 'PhD'/'Doctor of Philosophy', "
    "'NY'/'New York', 'U.S.'/'United States', 'A&SCI'/'Arts & Science'). "
    "Do NOT include synonyms (different words with the same meaning) or "
    "numeric word-forms ('3'/'Three', '200'/'two hundred') — those are synonyms. "
    "Be strict: only group when the abbreviation relationship is unambiguous. "
    "Return JSON only."
)


class AbbreviationInvestigator(EntityRepresentationInvestigator):
    """ER investigator restricted to abbreviation-type errors only.

    Shares all logic with EntityRepresentationInvestigator but uses
    abbreviation-focused prompts that explicitly exclude synonyms.
    Error category is 'entity_representation_abbreviation' so findings are
    tracked separately from the combined agent.

    Unlike the combined agent, CODE-named columns are NOT skipped here because
    the majority of abbreviation injections land in columns like
    document_status_code, customer_status_code, payment_method_code, etc.
    A cardinality guard in _offline_investigate prevents spurious scans on
    high-cardinality true-code columns.
    """

    error_category = "entity_representation_abbreviation"

    def investigate(self, table: TableData, col_name: str,
                    config: DenoiseConfig) -> list[ErrorFinding]:
        # Oracle experiment: dictionary-driven path (None ⇒ normal run, proceed)
        oracle = self._oracle_investigate(table, col_name, config)
        if oracle is not None:
            return oracle
        T = self.T
        values, row_idxs = _col_values(table, col_name)
        non_blank = [
            (ri, v) for ri, v in zip(row_idxs, values)
            if not _looks_blank(v) and isinstance(v, str) and len(v) >= T.min_value_len
        ]
        if len(non_blank) < T.min_unique_values:
            return []

        nb_values = [v for _, v in non_blank]
        col_type  = detect_column_type(nb_values)
        semantics = detect_column_semantics(col_name, nb_values, col_type)

        # Skip ID columns only — CODE columns are intentionally allowed since
        # most abbreviation injections land in *_code columns.
        if semantics == ColumnSemantics.ID:
            return []
        if col_type not in (ColumnType.STRING, ColumnType.CATEGORICAL):
            return []

        unique_vals = sorted({
            v for _, v in non_blank
            if not v.strip().lstrip("-").replace(".", "", 1).isdigit()
        })
        if len(unique_vals) < T.min_unique_values:
            return []

        qa = self._qa_investigate(table, col_name, non_blank, unique_vals,
                                  semantics, config)
        if qa:
            return qa
        return self._offline_investigate(table, col_name, non_blank, unique_vals,
                                         semantics, config)

    def _qa_investigate(self, table: TableData, col_name: str,
                        non_blank: list[tuple[int, str]],
                        unique_vals: list[str],
                        semantics: ColumnSemantics,
                        config: DenoiseConfig) -> list[ErrorFinding]:
        T = self.T
        step_ctx = getattr(config, "step_context", None)
        if step_ctx is None:
            return []
        filter_literals: dict = getattr(step_ctx, "filter_literals", {}) or {}
        relevant = [
            lit for (tname, cname), lit in filter_literals.items()
            if cname == col_name and tname == table.table_name
            and isinstance(lit, str) and lit.strip()
        ]
        if not relevant:
            return []

        if getattr(step_ctx, "value_evidence_source", "plan_literal") == "question_mention":
            anchor = relevant[0]
            try:
                candidate = _question_anchor_candidate(
                    table=table,
                    col_name=col_name,
                    non_blank=non_blank,
                    unique_vals=unique_vals,
                    semantics=semantics,
                    anchor=anchor,
                    relation="abbreviation",
                    model_name=config.model_name,
                )
            except Exception as exc:
                warnings.warn(
                    f"[abbreviation] question-anchor scan failed for {col_name!r}: "
                    f"{exc!r}"
                )
                return []
            if candidate is None:
                return []
            match_val, canonical, conf = candidate
            literal_present = anchor in {value for _, value in non_blank}
            threshold = (
                min(T.llm_confidence + 0.20, 1.0)
                if literal_present
                else T.llm_confidence
            )
            if conf < threshold:
                return []
            flagged = [ri for ri, value in non_blank if value == match_val]
            if not flagged:
                return []
            return [
                ErrorFinding(
                    table_name=table.table_name,
                    column=col_name,
                    description=(
                        f"Value '{match_val}' appears to be an anomalous abbreviation "
                        f"relative to question mention '{anchor}' and compatible form "
                        f"'{canonical}'."
                    ),
                    error_category=self.error_category,
                    suggested_fix=f"Normalize '{match_val}' to '{canonical}'.",
                    confidence=conf,
                    row_indices=sorted(set(flagged)),
                )
            ]

        unique_set = {v for _, v in non_blank}
        findings: list[ErrorFinding] = []
        for literal in relevant:
            literal_present = literal in unique_set
            others = [
                v for v in unique_vals
                if v != literal and _levenshtein(v, literal) > T.qa_edit_min
            ]
            if not others:
                continue
            literal_is_numeric = literal.strip().lstrip("-").replace(".", "", 1).isdigit()
            if literal_present and len(others) < 2 and not literal_is_numeric:
                continue

            cand_block = "\n".join(f'- "{v}"' for v in others)
            hint = _oracle_pair_hint(config, table, col_name, "abbreviation")
            if not literal_present:
                prompt = (
                    f'SQL filter value: "{literal}"\n'
                    f'Column: "{col_name}"  (semantics: {semantics.value})\n\n'
                    f'The exact filter value is absent from the column. '
                    f'Which of the following column values (if any) is an ABBREVIATION '
                    f'(shortened/contracted form) of the filter value? '
                    f'Do NOT flag synonyms.\n\n'
                    f'Column values:\n{cand_block}\n\n'
                    f'Return JSON: {{"match": "<matching value or null>", '
                    f'"confidence": <0.0-1.0>}}'
                ) + hint
            else:
                prompt = (
                    f'SQL filter value: "{literal}"\n'
                    f'Column: "{col_name}"  (semantics: {semantics.value})\n\n'
                    f'The column contains "{literal}" (the SQL filter value) '
                    f'but also other values. Which of these (if any) is an '
                    f'unambiguous ABBREVIATION (shortened/contracted form) of '
                    f'"{literal}"? Do NOT flag synonyms.\n\n'
                    f'Other column values:\n{cand_block}\n\n'
                    f'Return JSON: {{"match": "<matching value or null>", '
                    f'"confidence": <0.0-1.0>}}'
                ) + hint

            try:
                raw = _llm_call_json(prompt, config.model_name,
                                     _ER_ABBREVIATION_QA_SYSTEM)
                if not isinstance(raw, dict):
                    continue
                match_val = raw.get("match")
                conf = float(raw.get("confidence", 0))
                if not match_val or match_val not in others:
                    continue
                if _has_garbled_encoding(match_val):
                    continue
                # Suppress typo matches (value_corruption of the literal, not an abbreviation)
                if _is_literal_typo(match_val, literal):
                    continue
                threshold = (
                    min(T.llm_confidence + 0.20, 1.0)
                    if literal_present else T.llm_confidence
                )
                if conf < threshold:
                    continue
            except Exception as exc:
                warnings.warn(
                    f"[abbreviation] Q-Aware failed for {col_name!r}: {exc!r}"
                )
                continue

            flagged = [ri for ri, v in non_blank if v == match_val]
            if flagged:
                findings.append(ErrorFinding(
                    table_name=table.table_name,
                    column=col_name,
                    description=(
                        f"Value '{match_val}' appears to be an abbreviation of "
                        f"'{literal}' (expected by SQL filter). "
                        f"Rows with '{match_val}' are silently excluded."
                    ),
                    error_category=self.error_category,
                    suggested_fix=f"Normalize '{match_val}' to '{literal}'.",
                    confidence=conf,
                    row_indices=sorted(set(flagged)),
                ))
        return findings

    def _offline_investigate(self, table: TableData, col_name: str,
                             non_blank: list[tuple[int, str]],
                             unique_vals: list[str],
                             semantics: ColumnSemantics,
                             config: DenoiseConfig) -> list[ErrorFinding]:
        T = self.T
        if len(unique_vals) < 2 or len(unique_vals) > T.max_unique_for_llm:
            return []
        if semantics == ColumnSemantics.NAME and len(unique_vals) > 5:
            return []
        # High-cardinality CODE columns are true structured codes (ISBNs, SKUs);
        # low-cardinality ones (status/category codes) are the target for abbreviations.
        if semantics == ColumnSemantics.CODE and len(unique_vals) > 15:
            return []

        vals_block = "\n".join(f'- "{v}"' for v in unique_vals)
        status_note = (
            " IMPORTANT: only flag values that mean the EXACT same state."
            if semantics in (ColumnSemantics.STATUS, ColumnSemantics.GENERAL)
            else ""
        )
        prompt = (
            f'Column: "{col_name}"  (semantics: {semantics.value})\n\n'
            f'Unique values:\n{vals_block}\n\n'
            f'Identify ALL groups of values where one is an ABBREVIATION of another '
            f'(shortened or contracted form). Do NOT include synonyms. '
            f'You MUST check every value exhaustively.{status_note}\n\n'
            f'Return ALL groups in JSON:\n'
            f'{{"groups": [{{"canonical": "<most complete/formal form>", '
            f'"variants": ["<abbreviated form(s)>"], '
            f'"confidence": <0.0-1.0>}}, ...]}}\n'
            f'If no abbreviation groups exist, return {{"groups": []}}'
        ) + _oracle_pair_hint(config, table, col_name, "abbreviation")
        try:
            raw = _llm_call_json(prompt, config.model_name,
                                 _ER_ABBREVIATION_SCAN_SYSTEM)
            groups = (raw.get("groups") or []) if isinstance(raw, dict) else []
        except Exception as exc:
            warnings.warn(
                f"[abbreviation] offline scan failed for {col_name!r}: {exc!r}"
            )
            return []

        if not groups:
            return []

        conf_threshold = (
            min(T.llm_confidence + 0.25, 1.0)
            if semantics in (ColumnSemantics.STATUS, ColumnSemantics.GENERAL)
            else max(T.llm_confidence, 0.85)
        )

        unique_set = set(unique_vals)
        findings: list[ErrorFinding] = []
        for grp in groups:
            canonical = grp.get("canonical", "")
            variants  = grp.get("variants") or []
            conf      = float(grp.get("confidence", 0))
            if conf < conf_threshold:
                continue
            all_forms = {canonical} | set(variants)
            present   = all_forms & unique_set
            if len(present) < 2 or canonical not in present:
                continue
            if any(_has_garbled_encoding(v) for v in present):
                continue

            counts = {v: sum(1 for _, u in non_blank if u == v) for v in present}
            max_count = max(counts.values())
            min_count = min(counts.values())
            if max_count > min_count:
                majority_val = max(counts, key=lambda v: counts[v])
            else:
                majority_val = canonical if canonical in present else next(iter(present))
            minority_forms = present - {majority_val}
            # Drop variants that are mere character-corruptions (typos) of the
            # canonical — those are value_corruption, not entity-representation.
            # The offline scan otherwise vacuums up misspelling injections
            # (e.g. "Cloths"/"Clothes", "wroking"/"working") as false synonyms.
            minority_forms = {v for v in minority_forms
                              if not _is_literal_typo(v, majority_val)}
            if not minority_forms:
                continue
            flagged = [ri for ri, v in non_blank if v in minority_forms]
            if flagged:
                findings.append(ErrorFinding(
                    table_name=table.table_name,
                    column=col_name,
                    description=(
                        f"Values {sorted(present)} in '{col_name}' appear to be "
                        f"abbreviation variants. Canonical: '{majority_val}'."
                    ),
                    error_category=self.error_category,
                    suggested_fix=f"Normalize variant(s) to '{majority_val}'.",
                    confidence=conf,
                    row_indices=sorted(set(flagged)),
                ))
        return findings


# ── Cross-table detection (entry level) ──────────────────────────────────────

def investigate_entity_representation_cross_table(
    tables: list[TableData],
    entry: dict,
    config: DenoiseConfig,
) -> list[ErrorFinding]:
    """Detect entity-representation mismatches across JOIN-paired columns.

    For each JOIN pair ``(fk_table.fk_col, pk_table.pk_col)`` extracted from
    the entry's SQL:
    1. Find FK unique values absent from the PK domain.
    2. Embed them alongside PK values; flag cross-table pairs with high cosine
       similarity and large edit distance (same concept, different form).
    3. LLM confirms each candidate pair before emitting a finding.
    """
    from .plan_scope import _extract_join_column_pairs

    sql = entry.get("SQL", "")
    if not sql:
        return []

    tnames = entry["tables"]["table_names"]
    tcols_map = {
        tnames[j]: list(t["table_columns"])
        for j, t in enumerate(entry["tables"]["tables"])
    }
    join_pairs = _extract_join_column_pairs(sql, tnames, tcols_map)
    if not join_pairs:
        return []

    T = ER_THRESHOLDS
    investigator = EntityRepresentationInvestigator()
    table_by_name = {t.table_name: t for t in tables}
    findings: list[ErrorFinding] = []

    for (fk_tname, fk_col), (pk_tname, pk_col) in join_pairs:
        fk_t = table_by_name.get(fk_tname)
        pk_t = table_by_name.get(pk_tname)
        if fk_t is None or pk_t is None:
            continue
        if fk_col not in fk_t.columns or pk_col not in pk_t.columns:
            continue

        fk_idx = fk_t.columns.index(fk_col)
        pk_idx = pk_t.columns.index(pk_col)

        def _clean(v: object) -> str | None:
            s = str(v).strip() if v is not None else ""
            return s if s and len(s) >= T.min_value_len and not s.lstrip("-").replace(".", "", 1).isdigit() else None

        def _clean_pk(v: object) -> str | None:
            # Keep numeric PK values so word-form FK values (e.g. 'ThirdFloor', 'three')
            # can be matched against their numeric PK counterparts ('3').
            # Use min_len=1 here (not T.min_value_len=2) so single-digit
            # values like '3' are kept for word-form matching.
            s = str(v).strip() if v is not None else ""
            return s if s else None

        pk_set = {s for row in pk_t.rows if (s := _clean_pk(row[pk_idx]))}
        fk_unique = sorted({s for row in fk_t.rows if (s := _clean(row[fk_idx]))})
        fk_unmatched = [v for v in fk_unique if v not in pk_set]
        pk_list = sorted(pk_set)[:T.max_unique_for_llm]  # cap for LLM prompt size

        # ── Augmentation #2 (flag-guarded, default OFF): referential-integrity
        # standalone flag. A non-null FK/join value absent from the referenced
        # key domain is a referential violation on its own — flag it directly,
        # without waiting for the LLM to explain it as a synonym/abbreviation.
        # Additive: emitted findings dedup by cell downstream.
        if getattr(config, "aug_referential_flag", False) and fk_unmatched and pk_set:
            _orphans = set(fk_unmatched)
            _orphan_rows = sorted({
                ri for ri, row in enumerate(fk_t.rows)
                if _clean(row[fk_idx]) in _orphans
            })
            if _orphan_rows:
                findings.append(ErrorFinding(
                    table_name=fk_t.table_name,
                    column=fk_col,
                    description=(
                        f"{len(_orphan_rows)} join-key cell(s) hold a value absent "
                        f"from {pk_tname}.{pk_col} (referential-integrity violation)."
                    ),
                    error_category="value_corruption",
                    suggested_fix=(
                        "Replace with a key that exists in the referenced column."
                    ),
                    row_indices=_orphan_rows,
                ))

        if not fk_unmatched or not pk_list:
            continue

        fk_nb_values = [_clean(row[fk_idx]) or "" for row in fk_t.rows]
        col_type  = detect_column_type([v for v in fk_nb_values if v])
        semantics = detect_column_semantics(fk_col, [v for v in fk_nb_values if v], col_type)

        # For each unmatched FK value, ask the LLM whether any PK value
        # represents the same concept — no embedding pre-filter.
        for fk_val in fk_unmatched:
            eligible_pk = [pk for pk in pk_list
                           if _levenshtein(fk_val, pk) > T.edit_dist_min]
            if not eligible_pk:
                continue

            pk_block = "\n".join(f'- "{pk}"' for pk in eligible_pk)
            prompt = (
                f'FK value (absent from PK column): "{fk_val}"\n'
                f'Column: "{fk_col}"  (semantics: {semantics.value})\n\n'
                f'PK column values:\n{pk_block}\n\n'
                f'Which PK value (if any) represents the same real-world concept '
                f'as the FK value through a synonym or abbreviation?\n\n'
                f'Return JSON: {{"match": "<matching PK value or null>", '
                f'"type": "synonym"|"abbreviation"|null, '
                f'"confidence": <0.0-1.0>}}'
            )
            try:
                raw = _llm_call_json(prompt, config.model_name, _ER_QA_SYSTEM)
                if not isinstance(raw, dict):
                    continue
                best_pk = raw.get("match")
                vtype   = raw.get("type")
                conf    = float(raw.get("confidence", 0))
                if not best_pk or best_pk not in pk_list:
                    continue
                if conf < T.llm_confidence:
                    continue
            except Exception as exc:
                warnings.warn(f"[entity_representation cross-table] LLM failed: {exc!r}")
                continue

            flagged = [
                ri for ri, row in enumerate(fk_t.rows)
                if _clean(row[fk_idx]) == fk_val
            ]
            if flagged:
                findings.append(ErrorFinding(
                    table_name=fk_tname,
                    column=fk_col,
                    description=(
                        f"'{fk_val}' in {fk_tname}.{fk_col} appears to be a "
                        f"{vtype or 'variant'} of '{best_pk}' in {pk_tname}.{pk_col}. "
                        f"The JOIN will silently return zero rows."
                    ),
                    error_category="entity_representation",
                    suggested_fix=f"Normalize '{fk_val}' to '{best_pk}' to restore the JOIN.",
                    confidence=conf,
                    row_indices=sorted(set(flagged)),
                ))

    return findings


# ─────────────────────────────────────────────────────────────────────────────
# Registry + group filtering
# ─────────────────────────────────────────────────────────────────────────────
# ═════════════════════════════════════════════════════════════════════════════
# Embedded-Value Agent  (Entity-Representation variant)
#
# Detects an atomic value wrapped in free text inside an otherwise-atomic column
# (e.g. amount 200 → "The full amount was 200 dollars.").  Signal is structural /
# column-local: the column is majority-atomic, but a cell is a free-text sentence
# that still contains a recoverable atomic token. Deterministic candidate
# generation + an optional LLM confirm to drop genuinely-descriptive cells.
# ═════════════════════════════════════════════════════════════════════════════


def _mf_is_number(v: str) -> bool:
    try:
        float(str(v).replace(",", "").strip())
        return True
    except (ValueError, AttributeError):
        return False


def _mf_is_date(v: str) -> bool:
    s = str(v).strip()
    if len(s) < 6 or s.replace(".", "").replace(",", "").isdigit():
        return False
    try:
        _date_parser.parse(s, fuzzy=False)
        return True
    except (ValueError, OverflowError):
        return False


def _mf_value_kind(v: str) -> str:
    """Intrinsic kind of a value: 'number' | 'date' | 'text'."""
    s = str(v).strip()
    if _mf_is_number(s):
        return "number"
    if _mf_is_date(s):
        return "date"
    return "text"


def _dominant_kind(values: list[str]) -> tuple[str, float]:
    """Majority intrinsic kind ('number'|'date'|'text') of a column's values and
    its share. Robust to the injected errors themselves perturbing the type
    (unlike ``detect_column_type``'s hard thresholds)."""
    kinds = [_mf_value_kind(v) for v in values if str(v).strip()]
    if not kinds:
        return ("text", 0.0)
    k, c = Counter(kinds).most_common(1)[0]
    return (k, c / len(kinds))


# Columns that must never be treated as misfielded/embedded targets (keys).
_KEY_NAME_RE = re.compile(r"(^|[_\s])(id|key)([_\s]|$)|_id$|^id$|\bkey\b", re.I)


def _looks_like_key_col(col_name: str, values: list[str]) -> bool:
    ct = detect_column_type(values)
    sem = detect_column_semantics(col_name, values, ct)
    if sem == ColumnSemantics.ID or ct == ColumnType.IDENTIFIER:
        return True
    return bool(_KEY_NAME_RE.search(col_name))


@dataclass(frozen=True)
class EmbeddedThresholds:
    min_rows: int = 3
    min_atomic_majority: float = 0.6   # column must be mostly atomic to even apply
    min_sentence_words: int = 4
    min_sentence_len: int = 15
    max_candidates: int = 25


EMBEDDED_THRESHOLDS = EmbeddedThresholds()


def _emb_is_atomic(v: str, col_type: ColumnType) -> bool:
    """A cell is 'atomic' if it is a single number/date or a short (≤2-word) token."""
    s = str(v).strip()
    if not s:
        return True
    if _mf_is_number(s):
        return True
    if col_type == ColumnType.DATE and _mf_is_date(s):
        return True
    return len(s.split()) <= 2 and len(s) <= 20


def _emb_recoverable(v: str, col_kind: str, atomic_vals: set[str]) -> bool:
    """Candidate must still contain a recoverable atomic token (so it is the
    'embedded' error, not arbitrary free text)."""
    s = str(v)
    if col_kind in ("number", "date"):
        return bool(re.search(r"\d", s))
    low = s.lower()
    return any(av and av.lower() in low for av in atomic_vals)


def _embedded_llm_confirm(col_name: str, semantics: ColumnSemantics,
                          cand_rows: list[tuple[int, str]],
                          config: DenoiseConfig) -> set[int] | None:
    """Confirm which candidate cells are an atomic value wrapped in free text.
    Returns the confirmed row set, or ``None`` on LLM failure (caller falls back
    to the deterministic candidates)."""
    if not cand_rows:
        return set()
    lines = "\n".join(f"{ri}: {val!r}" for ri, val in cand_rows)
    prompt = (
        f'Column "{col_name}" (semantics: {semantics.value}) normally holds a single '
        f'atomic value per cell. Some cells below may be an atomic value WRAPPED in a '
        f'free-text sentence (e.g. 200 → "The full amount was 200 dollars."), which is '
        f'an error. Return ONLY a JSON array of the row numbers that are a wrapped / '
        f'embedded atomic value (exclude cells that are genuinely descriptive text).\n\n'
        f'{lines}'
    )
    try:
        out = _llm_call_json(
            prompt, config.model_name,
            system="You identify atomic values hidden inside free text. Return JSON only.",
        )
        if isinstance(out, dict):
            out = out.get("row_indices") or out.get("rows") or []
        return {
            int(x) for x in out
            if str(x).strip().lstrip("-").isdigit()
        }
    except Exception as exc:
        warnings.warn(f"[embedded] confirm failed for {col_name}: {exc!r}")
        return None


class EmbeddedValueInvestigator:
    """Detect atomic values embedded in free text (ER 'embedded' variant)."""
    error_category = "entity_representation_embedded"

    def __init__(self, thresholds: EmbeddedThresholds | None = None):
        self.T = thresholds or EMBEDDED_THRESHOLDS

    def investigate(self, table: TableData, col_name: str,
                    config: DenoiseConfig) -> list[ErrorFinding]:
        T = self.T
        values, row_idxs = _col_values(table, col_name)
        nonblank = [v for v in values if v.strip()]
        if len(nonblank) < T.min_rows:
            return []

        col_type = detect_column_type(values)
        semantics = detect_column_semantics(col_name, values, col_type)

        atomic_flags = [_emb_is_atomic(v, col_type) for v in nonblank]
        share = sum(atomic_flags) / len(atomic_flags)
        if share < T.min_atomic_majority:
            return []   # genuine free-text column — embedding is not an error here
        atomic_vals = {v for v, a in zip(nonblank, atomic_flags) if a}
        col_kind, _ = _dominant_kind(list(atomic_vals))

        cands: list[int] = []
        for v, ri in zip(values, row_idxs):
            if not v.strip() or _emb_is_atomic(v, col_type):
                continue
            if len(v.split()) < T.min_sentence_words and len(v) < T.min_sentence_len:
                continue
            if not _emb_recoverable(v, col_kind, atomic_vals):
                continue
            cands.append(ri)
        if not cands:
            return []
        cands = sorted(cands)[: T.max_candidates]

        confirmed = _embedded_llm_confirm(
            col_name, semantics, [(ri, values[ri]) for ri in cands], config,
        )
        rows = sorted(confirmed) if confirmed is not None else cands
        if not rows:
            return []
        return [ErrorFinding(
            table_name=table.table_name,
            column=col_name,
            description=(
                f"{len(rows)} cell(s) wrap an atomic value inside free text "
                f"(embedded value)."
            ),
            error_category=self.error_category,
            suggested_fix="Extract the atomic value embedded in the sentence.",
            row_indices=rows,
        )]


# ═════════════════════════════════════════════════════════════════════════════
# Misfielded-Value Agent  (Misplacement — bidirectional column swap)
#
# Detects a cell whose value belongs to another column and whose partner cell
# (same row) holds this column's value — the signature of a bidirectional swap.
# Hybrid: (1) a deterministic cross-KIND mirror check (catches number/date/text
# swaps), then (2) an LLM pass that recovers SAME-kind swaps (e.g. two text
# columns) which leave no per-column kind signal, restricted to same-kind
# partners of different semantics (a same-semantics swap is unrecoverable).
# ═════════════════════════════════════════════════════════════════════════════


@dataclass(frozen=True)
class MisfieldedThresholds:
    """Tunable knobs for the misfielded-value investigator."""
    min_rows:            int = 3
    sample_rows_for_llm: int = 40   # rows shown to the LLM (Stage-2 same-kind pass)
    max_partners:        int = 6    # candidate same-kind partner columns per call
    max_flagged:         int = 60   # safety cap on rows flagged per column


MISFIELDED_THRESHOLDS = MisfieldedThresholds()


_MISFIELD_LLM_SYSTEM = """\
You detect MISFIELDED values: a cell whose value was SWAPPED with another column
in the same row, so the two cells hold each other's values.

You are given one PRIMARY column and several OTHER columns of the same broad data
type, with their values per row. Flag a row ONLY when a BIDIRECTIONAL swap is
evident:
- the PRIMARY cell's value semantically belongs in one OTHER column, AND
- that column's cell in the same row semantically belongs in the PRIMARY column.

Be strict. Do NOT flag a value that is merely unusual, rare, or a plausible but
different value for the primary column — only a clear two-way swap.

Return STRICT JSON: {"swaps": [{"row": <int>, "partner": "<other column>"}]}.
Use the row indices exactly as given; empty list if none.
"""


class MisfieldedValueInvestigator:
    """Detect bidirectional column-swap (misfielded) cells — hybrid.

    Stage 1 (deterministic): a cross-kind mirror check — flag a cell whose
    intrinsic kind (number/date/text) mismatches its column but matches a partner
    column whose same-row cell mirrors this column's kind back.
    Stage 2 (LLM): recover SAME-kind swaps (e.g. two text columns) that leave no
    per-column kind signal, restricted to same-kind partners of different
    semantics (a same-semantics swap is intrinsically unrecoverable). Disable via
    ``config.misfielded_llm = False`` (default on).
    """
    error_category = "misfielded_value"

    def __init__(self, thresholds: MisfieldedThresholds = MISFIELDED_THRESHOLDS):
        self.T = thresholds

    def investigate(self, table: TableData, col_name: str,
                    config: DenoiseConfig) -> list[ErrorFinding]:
        T = self.T
        values, row_idxs = _col_values(table, col_name)
        nonblank = [v for v in values if v.strip()]
        if len(nonblank) < T.min_rows:
            return []

        # Never treat ID / join-key columns as misfielded (mirror the injector).
        if _looks_like_key_col(col_name, values):
            return []
        c_kind, _ = _dominant_kind(values)

        # Dominant kind of every other (non-key) column → potential swap partners.
        others: list[tuple[str, str, int]] = []  # (name, kind, col_idx)
        for oc in table.columns:
            if oc == col_name:
                continue
            ovals, _ = _col_values(table, oc)
            if _looks_like_key_col(oc, ovals):
                continue
            ok, _ = _dominant_kind(ovals)
            others.append((oc, ok, table.columns.index(oc)))
        if not others:
            return []

        # ── Stage 1: deterministic cross-kind mirror check ──────────────────
        det: list[int] = []
        for v, ri in zip(values, row_idxs):
            if not v.strip():
                continue
            vk = _mf_value_kind(v)
            if vk == c_kind:
                continue  # value fits this column's kind → same-kind, defer to Stage 2
            for _oc, ok, oidx in others:
                if ok != vk:
                    continue  # partner column must accept v's kind
                w = table.rows[ri][oidx]
                if w is None or not str(w).strip():
                    continue
                if _mf_value_kind(str(w)) == c_kind:   # partner mirrors back → swap
                    det.append(ri)
                    break

        # ── Stage 2: LLM same-kind swap check ───────────────────────────────
        llm: list[int] = []
        if getattr(config, "misfielded_llm", True):
            llm = self._same_kind_llm_pass(table, col_name, config, c_kind,
                                           others, values, row_idxs)

        flagged = sorted(set(det) | set(llm))[:T.max_flagged]
        if not flagged:
            return []
        return [ErrorFinding(
            table_name=table.table_name,
            column=col_name,
            description=(
                f"{len(flagged)} cell(s) hold a value that belongs to another "
                f"column (misfielded / column swap)."
            ),
            error_category=self.error_category,
            suggested_fix="Swap the value back with the partner column it was exchanged with.",
            row_indices=flagged,
        )]

    def _same_kind_llm_pass(self, table: TableData, col_name: str,
                            config: DenoiseConfig, c_kind: str,
                            others: list[tuple[str, str, int]],
                            values: list[str], row_idxs: list[int]) -> list[int]:
        """LLM check for SAME-kind bidirectional swaps (no per-column kind signal).
        Restricted to same-kind partner columns of *different* semantics."""
        T = self.T
        prim_sem = detect_column_semantics(col_name, values, detect_column_type(values))
        partners: list[tuple[str, int]] = []
        for oc, ok, oidx in others:
            if ok != c_kind:
                continue  # cross-kind handled deterministically in Stage 1
            ovals, _ = _col_values(table, oc)
            if detect_column_semantics(oc, ovals, detect_column_type(ovals)) == prim_sem:
                continue  # same-kind + same-semantics → intrinsically indistinguishable
            partners.append((oc, oidx))
            if len(partners) >= T.max_partners:
                break
        if not partners:
            return []

        ci = table.columns.index(col_name)
        sample = [ri for v, ri in zip(values, row_idxs) if str(v).strip()][:T.sample_rows_for_llm]
        if not sample:
            return []
        pcols = [oc for oc, _ in partners]
        rows_txt = ["\t".join(["row", col_name] + pcols)]
        for ri in sample:
            cells = [str(ri), str(table.rows[ri][ci])]
            cells += [str(table.rows[ri][oidx]) for _oc, oidx in partners]
            rows_txt.append("\t".join(cells))
        prompt = (
            f'PRIMARY column: "{col_name}"\nOTHER columns: {pcols}\n\n'
            f"Rows (tab-separated; blanks shown empty):\n" + "\n".join(rows_txt) +
            f'\n\nWhich rows have the "{col_name}" value bidirectionally swapped with one '
            'of the OTHER columns? Return {"swaps":[{"row":<int>,"partner":"<col>"}]}.'
        )
        try:
            raw = _llm_call_json(prompt, config.model_name, _MISFIELD_LLM_SYSTEM)
        except Exception as exc:
            warnings.warn(f"misfielded LLM pass failed for column {col_name!r}: {exc!r}")
            return []
        if isinstance(raw, list):
            raw = raw[0] if raw else {}
        swaps = raw.get("swaps", []) if isinstance(raw, dict) else []
        valid = {oc for oc, _ in partners}
        allowed = set(sample)
        out: list[int] = []
        for s in swaps:
            if not isinstance(s, dict):
                continue
            try:
                ri = int(s.get("row"))
            except Exception:
                continue
            if str(s.get("partner", "")) in valid and ri in allowed:
                out.append(ri)
        return sorted(set(out))


INVESTIGATORS: dict[str, ColumnInvestigator] = {
    "syntax_violation":               SyntaxViolationInvestigator(),
    "missing_value":                  MissingValueInvestigator(),
    "value_corruption":               ValueCorruptionInvestigator(),
    "entity_representation_synonym":       SynonymInvestigator(),
    "entity_representation_abbreviation":  AbbreviationInvestigator(),
    "entity_representation_embedded":      EmbeddedValueInvestigator(),
    "misfielded_value":               MisfieldedValueInvestigator(),
}

# Map error category → "group" name (kept for back-compat with DenoiseConfig).
_GROUP_TO_CATEGORIES: dict[str, list[str]] = {
    "syntax":                ["syntax_violation"],
    "missing":               ["missing_value"],
    "value_corruption":      ["value_corruption"],
    "entity_representation": [
        "entity_representation_synonym",
        "entity_representation_abbreviation",
        "entity_representation_embedded",
    ],
    "misfielded": ["misfielded_value"],
}
ALL_INVESTIGATOR_GROUPS = list(_GROUP_TO_CATEGORIES.keys())

_CATEGORY_TO_GROUP: dict[str, str] = {
    cat: grp for grp, cats in _GROUP_TO_CATEGORIES.items() for cat in cats
}


def groups_for_error_types(error_types: list[str]) -> list[str]:
    """Map error categories to the unique investigator groups they need."""
    seen: set[str] = set()
    out: list[str] = []
    for et in error_types:
        grp = _CATEGORY_TO_GROUP.get(et)
        if grp is None:
            raise ValueError(
                f"Unknown error type {et!r}. "
                f"Supported: {sorted(_CATEGORY_TO_GROUP)}"
            )
        if grp not in seen:
            seen.add(grp)
            out.append(grp)
    return out


def _active_categories(groups: list[str] | None) -> list[str]:
    if not groups:
        return list(_CATEGORY_TO_GROUP.keys())
    cats: list[str] = []
    for g in groups:
        if g not in _GROUP_TO_CATEGORIES:
            raise ValueError(
                f"Unknown investigator group {g!r}. Available: {ALL_INVESTIGATOR_GROUPS}"
            )
        cats.extend(_GROUP_TO_CATEGORIES[g])
    return cats


# ─────────────────────────────────────────────────────────────────────────────
# Orchestration: per-column iteration over each active agent
# ─────────────────────────────────────────────────────────────────────────────
def investigate_table(table: TableData, config: DenoiseConfig) -> list[ErrorFinding]:
    """Iterate every (column × active agent) pair and merge findings."""
    cats = _active_categories(config.investigator_groups)
    sel = getattr(config, "investigator_categories", None)
    if sel is not None:
        sel = set(sel)
        cats = [c for c in cats if c in sel]
    findings: list[ErrorFinding] = []
    for col_name in table.columns:
        for cat in cats:
            agent = INVESTIGATORS.get(cat)
            if agent is None:
                continue
            try:
                fs = agent.investigate(table, col_name, config)
            except Exception as exc:
                warnings.warn(
                    f"investigator {cat!r} failed on {table.table_name}.{col_name}: {exc!r}"
                )
                fs = []
            findings.extend(fs)
    _vlog(config,
          f"INVESTIGATE TABLE: {table.table_name} ({len(findings)} findings, "
          f"{len(table.columns)} cols × {len(cats)} agents)",
          "\n".join(f"  [{f.error_category}] {f.column}: rows={f.row_indices}" for f in findings))
    return findings


def investigate_cross_table(tables: list[TableData],
                             foreign_keys: list[str],
                             primary_keys: list[str],
                             config: DenoiseConfig) -> list[ErrorFinding]:
    """Cross-table investigation — disabled in the new architecture for now.

    Cross-table signal will be reintroduced as another agent type once we have
    decided how to express it in this per-column framework.
    """
    return []


# Per-category fallback confidence for findings that carry no explicit score
# (the deterministic / non-ER agents do not emit one). Higher ⇒ more trusted to
# own a cell that several agents flag. ER agents normally set the LLM's returned
# confidence on each finding; the ER values here are fallbacks only.
_DEFAULT_CONFIDENCE: dict[str, float] = {
    "missing_value":                       0.97,
    "value_corruption":                    0.90,
    "misfielded_value":                    0.85,
    "syntax_violation":                    0.80,
    "entity_representation_embedded":      0.80,
    "entity_representation_abbreviation":  0.74,
    "entity_representation":               0.72,
    "entity_representation_synonym":       0.68,
}
_FALLBACK_CONFIDENCE = 0.75


def _finding_confidence(f: ErrorFinding) -> float:
    """Effective confidence of a finding: the detector's own score when present,
    else a per-category default."""
    if f.confidence is not None:
        return float(f.confidence)
    return _DEFAULT_CONFIDENCE.get(f.error_category, _FALLBACK_CONFIDENCE)


def dedup_cross_type(findings: list[ErrorFinding]) -> list[ErrorFinding]:
    """Resolve per-cell findings to one error type per cell — the benchmark
    assigns exactly one type per cell — by **confidence**, not a fixed precedence.

    When several agents flag the same cell, the cell is kept only in the
    highest-confidence finding (the LLM's returned confidence for ER agents, a
    per-category default otherwise); ties break deterministically by the
    category default and then the category name. This keeps, e.g., value
    corruption over syntax violation and embedded/abbreviation over synonym
    (an embedded value carries the synonym signature) via their scores rather
    than a hardcoded ordering. Column-level findings (no ``row_indices``) are
    passed through unchanged.
    """
    def rank(f: ErrorFinding) -> tuple[float, float, str]:
        return (_finding_confidence(f),
                _DEFAULT_CONFIDENCE.get(f.error_category, _FALLBACK_CONFIDENCE),
                f.error_category)

    # Winning rank per cell.
    best: dict[tuple[str, str, int], tuple[float, float, str]] = {}
    for f in findings:
        r = rank(f)
        for ri in (f.row_indices or []):
            cell = (f.table_name, f.column, ri)
            if cell not in best or r > best[cell]:
                best[cell] = r

    out: list[ErrorFinding] = []
    for f in findings:
        if not f.row_indices:            # column-level finding — keep as-is
            out.append(f)
            continue
        r = rank(f)
        keep = [ri for ri in f.row_indices
                if best.get((f.table_name, f.column, ri)) == r]
        if not keep:
            continue
        if len(keep) < len(f.row_indices):
            f = replace(f, row_indices=keep)
        out.append(f)
    return out


def _offline_filter_anchor(tables: list[TableData], entry: dict,
                           config: DenoiseConfig) -> list[ErrorFinding]:
    """Filter-literal anchor over the FULL table set (question-aware-offline).

    For each WHERE-equality literal in the entry's SQL, flag cells in that column
    whose value is fuzzy-but-not-exact to the literal — the anchor-as-detector
    signal, run at offline (full) scope rather than SQL-column-scoped.
    """
    from .plan_scope import parse_sql_steps, _anchor_deviation_findings
    sql = (entry.get("SQL") or "").strip()
    if not sql:
        return []
    tnames = list(entry["tables"]["table_names"])
    tcm = {tnames[j]: list(t["table_columns"])
           for j, t in enumerate(entry["tables"]["tables"])}
    try:
        steps = parse_sql_steps(sql, tnames, tcm)
    except Exception:
        return []
    tbn = {t.table_name: t for t in tables}
    out: list[ErrorFinding] = []
    for step in steps:
        if getattr(step, "step_type", None) != "filter":
            continue
        for (tname, cname), lit in getattr(step, "filter_literals", {}).items():
            tb = tbn.get(tname)
            if tb is not None and lit:
                out.extend(_anchor_deviation_findings(tb, cname, lit, config))
    return out


def investigate_entry(entry: dict, config: DenoiseConfig) -> list[ErrorFinding]:
    """Run all per-column agents across every table in the entry."""
    _vlog(config, f"INVESTIGATE ENTRY: {entry.get('id_', '?')}",
          f"Tables: {entry['tables']['table_names']}\n"
          f"Question: {entry.get('Question', '')}")
    tables = extract_tables(entry)
    findings: list[ErrorFinding] = []
    for table in tables:
        findings.extend(investigate_table(table, config))

    fk = entry.get("foreign_keys", [])
    pk = entry.get("primary_keys", [])
    findings.extend(investigate_cross_table(tables, fk, pk, config))

    # NOTE: the offline investigator is intentionally *question-agnostic* — it
    # sees only the tables, not the query. Cross-table (JOIN-based) detection
    # requires join information from the SQL, so it is NOT run here; it belongs to
    # the online (question-aware) path (investigate_sql_scoped), which has the
    # plan. This keeps the offline vs online comparison honest.

    # Question-aware-offline baseline: keep the full (offline) scope but add the
    # question-derived signals — the cross-table ER check and the filter-literal
    # anchor — so we can isolate the value of the *question* from the *scoping*.
    if getattr(config, "offline_question_aware", False):
        try:
            findings.extend(
                investigate_entity_representation_cross_table(tables, entry, config)
            )
        except Exception as exc:
            warnings.warn(f"[offline+q cross-table] failed: {exc!r}")
        try:
            findings.extend(_offline_filter_anchor(tables, entry, config))
        except Exception as exc:
            warnings.warn(f"[offline+q anchor] failed: {exc!r}")

    # Cross-type overlaps are resolved to one type per cell only when
    # config.dedup_findings is set (default off ⇒ agents scored independently;
    # a cell may be a TP for its true type and a FP for others). Overlaps never
    # affect coverage or the answer under oracle repair.
    if getattr(config, "dedup_findings", False):
        findings = dedup_cross_type(findings)

    _vlog(config, f"INVESTIGATION COMPLETE: {entry.get('id_', '?')} "
                  f"({len(findings)} findings)",
          "\n".join(f"  [{f.error_category}] {f.table_name}.{f.column}: "
                    f"rows={f.row_indices}" for f in findings))
    return findings


__all__ = [
    "DenoiseConfig",
    "ERROR_CATEGORIES",
    "ErrorFinding",
    "ColumnInvestigator",
    "INVESTIGATORS",
    "ALL_INVESTIGATOR_GROUPS",
    "groups_for_error_types",
    "investigate_table",
    "investigate_cross_table",
    "investigate_entry",
    # Concrete agents (exported for direct testing)
    "SyntaxThresholds",
    "SYNTAX_THRESHOLDS",
    "SyntaxViolationInvestigator",
    "MissingThresholds",
    "MISSING_THRESHOLDS",
    "MissingValueInvestigator",
    "ValueCorruptionThresholds",
    "VALUE_CORRUPTION_THRESHOLDS",
    "ValueCorruptionInvestigator",
    "EntityRepresentationThresholds",
    "ER_THRESHOLDS",
    "SynonymInvestigator",
    "AbbreviationInvestigator",
    "EmbeddedThresholds",
    "EMBEDDED_THRESHOLDS",
    "EmbeddedValueInvestigator",
    "MisfieldedThresholds",
    "MISFIELDED_THRESHOLDS",
    "MisfieldedValueInvestigator",
    "dedup_cross_type",
    "investigate_entity_representation_cross_table",
]

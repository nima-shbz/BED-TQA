"""Render frozen semantic choices against a local cell. No model or network access."""

from __future__ import annotations

import re

_STOP = {"and", "the", "of", "for", "in", "a", "an", "at"}
_SLOT = re.compile(r"\{(\d+)(?::([a-z]+))?(?::(-?\d+))?\}")


def abbreviations(value: str) -> list[str]:
    """Canonical ordering of initials, truncations and shortened names."""
    value = value.strip()
    words = re.findall(r"[A-Za-z0-9]+", value)
    if not words:
        return []
    forms = {value[:n] for n in range(1, 7)}
    forms.update((words[0], words[-1]))
    for tokens in (words, [w for w in words if w.casefold() not in _STOP]):
        if tokens:
            for sep in ("", ".", " "):
                forms.add(sep.join(w[0] for w in tokens))
    for n in range(1, len(words)):
        head = " ".join(words[:-n])
        forms.update((head, " ".join(words[n:])))
        for sep in ("", "."):
            forms.add(head + " " + sep.join(t[0] for t in words[-n:]).upper())
    variants = {t for w in forms for t in (w, w.capitalize(), w.upper(), w.lower(), w.title())}
    return sorted(variants | {v + "." for v in variants})


def split_words(value: str) -> list[str]:
    """Word indices include camel-case boundaries in the source."""
    return re.findall(r"[A-Za-z0-9]+", re.sub(r"(?<=[a-z])(?=[A-Z])", " ", value))


def _title(word: str) -> str:
    return re.sub(r"^Mc([a-z])", lambda m: "Mc" + m[1].upper(), word.title())


_CASE = {
    "raw": str,
    "title": _title,
    "upper": str.upper,
    "lower": str.lower,
    "dotted": lambda word: ".".join(word.upper()),
}


def render(value: str, family: str, index: int, vocabulary: dict) -> str:
    """A slot selects a local word, optional case and optional prefix or suffix length."""
    if index < 0:
        raise ValueError("Negative variant index")
    if family == "abbreviation":
        return abbreviations(value)[index]
    pattern = vocabulary[family][index]
    if "{" not in pattern:
        return pattern
    words = split_words(value)

    def expand(match):
        position, style, width = match.groups()
        word = words[int(position)]
        if width:
            n = int(width)
            word = word[:n] if n > 0 else word[n:]
        return _CASE[style or "raw"](word)

    return _SLOT.sub(expand, pattern)

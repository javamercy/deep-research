"""Shared deterministic text, script, and date check primitives for evaluations."""

from __future__ import annotations

import re
from datetime import date, datetime
from typing import TYPE_CHECKING, Final

from delve_anything.configuration import format_prompt_date

if TYPE_CHECKING:
    from collections.abc import Sequence
    from re import Pattern

NON_LATIN_SCRIPT_RATIO_LIMIT: Final[float] = 0.10
LATIN_SCRIPT_LANGUAGES: Final[frozenset[str]] = frozenset(
    {
        "en",
        "english",
        "de",
        "german",
        "tr",
        "turkish",
        "fr",
        "french",
        "es",
        "spanish",
        "it",
        "italian",
        "pt",
        "portuguese",
        "nl",
        "dutch",
        "pl",
        "polish",
        "sv",
        "swedish",
    }
)
_NON_LATIN_SCRIPT_PATTERN: Final[Pattern[str]] = re.compile(
    r"[\u4e00-\u9fff\u3040-\u30ff\uac00-\ud7af\u0400-\u04ff\u0600-\u06ff]"
)


def resolve_as_of_date(as_of: object) -> date:
    """Resolve an optional ISO date string, `date`, or `datetime`, defaulting to today."""
    if isinstance(as_of, datetime):
        return as_of.date()
    if isinstance(as_of, date):
        return as_of
    if isinstance(as_of, str) and as_of.strip():
        return date.fromisoformat(as_of.strip())
    return date.today()


def format_as_of_date(as_of: object) -> str:
    """Format an optional example `as_of` value into the prompt date format."""
    return format_prompt_date(resolve_as_of_date(as_of))


def compute_non_latin_script_ratio(text: str) -> float:
    """Return the fraction of alphabetic characters in `text` using non-Latin scripts."""
    total_letters = sum(char.isalpha() for char in text)
    if total_letters == 0:
        return 0.0

    non_latin_letters = sum(char.isalpha() for char in _NON_LATIN_SCRIPT_PATTERN.findall(text))
    return non_latin_letters / total_letters


def find_matched_term(
    text: str,
    terms: Sequence[str],
    *,
    case_sensitive: bool = False,
) -> str | None:
    """Return the first term from `terms` found in `text`, or `None` if absent."""
    haystack = text if case_sensitive else text.casefold()
    for term in terms:
        needle = term if case_sensitive else term.casefold()
        if needle in haystack:
            return term

    return None

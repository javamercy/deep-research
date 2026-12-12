"""Shared deterministic evaluation checks.

Baseline: compute_non_latin_script_ratio, find_matched_term and format_as_of_date.
"""

from datetime import date, datetime

import pytest
from evals.checks import compute_non_latin_script_ratio, find_matched_term, format_as_of_date


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        pytest.param("123 !", 0.0, id="no-letters"),
        pytest.param("aé Я中 42!", 0.5, id="letters-only"),
    ],
)
def test_script_ratio_ignores_numbers_and_punctuation(text: str, expected: float) -> None:
    assert compute_non_latin_script_ratio(text) == expected


def test_first_configured_match_wins_after_unicode_case_folding() -> None:
    assert find_matched_term("Berlin STRASSE", ["Straße", "Berlin"]) == "Straße"


def test_case_sensitive_lookup_ignores_case_variants() -> None:
    assert find_matched_term("Berlin", ["berlin"], case_sensitive=True) is None


@pytest.mark.parametrize(
    "as_of",
    [
        pytest.param(" 2026-11-23 ", id="padded-iso"),
        pytest.param(date(2026, 11, 23), id="date"),
        pytest.param(datetime(2026, 11, 23, 22, 30), id="datetime"),
    ],
)
def test_evaluation_prompt_uses_example_date(as_of: str | date) -> None:
    assert format_as_of_date(as_of) == "Mon Nov 23, 2026"

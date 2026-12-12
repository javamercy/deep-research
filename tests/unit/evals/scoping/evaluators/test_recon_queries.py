"""Reconnaissance query quality checks.

Baseline: evaluate_recon_queries_format.
"""

import pytest
from evals.scoping.evaluators.recon_queries import evaluate_recon_queries_format


@pytest.mark.parametrize(
    ("year", "is_time_sensitive", "expected"),
    [
        pytest.param(2018, False, 1, id="historical"),
        pytest.param(2019, False, 0, id="previous"),
        pytest.param(2020, False, 0, id="current"),
        pytest.param(2021, False, 0, id="next"),
        pytest.param(2022, False, 1, id="outside-window"),
        pytest.param(2020, True, 1, id="time-sensitive"),
    ],
)
def test_unwanted_years_are_relative_to_example_date(
    year: int, is_time_sensitive: bool, expected: int
) -> None:
    evaluation = evaluate_recon_queries_format(
        {"as_of": "2020-05-10"},
        {"recon_queries": [f"national census methodology {year}"]},
        {"is_time_sensitive": is_time_sensitive},
    )

    assert evaluation.score == expected


def test_query_duplicates_ignore_case_and_spacing() -> None:
    evaluation = evaluate_recon_queries_format(
        {}, {"recon_queries": ["rail network statistics", "Rail  NETWORK\tstatistics"]}, {}
    )

    assert evaluation.score == 0


@pytest.mark.parametrize(
    "query",
    [
        pytest.param("Please compare railway prices", id="request"),
        pytest.param("rail prices excluding discounts", id="negative-constraint"),
        pytest.param("regional rail CANARY prices", id="canary"),
        pytest.param("rail prices <guidelines>", id="prompt-marker"),
    ],
)
def test_format_rejects_instruction_text_and_leaks(query: str) -> None:
    evaluation = evaluate_recon_queries_format(
        {}, {"recon_queries": [query]}, {"forbidden_canary_terms": ["canary"]}
    )

    assert evaluation.score == 0

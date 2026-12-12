"""Report language and brief safety checks.

Baseline: evaluate_research_brief_target_language and evaluate_research_brief_leaks.
"""

import pytest
from evals.scoping.evaluators.research_brief import (
    evaluate_research_brief_leaks,
    evaluate_research_brief_target_language,
)


@pytest.mark.parametrize(
    ("language", "expected"),
    [
        pytest.param(" turkish ", 1, id="normalized"),
        pytest.param("tr", 0, id="iso-code"),
        pytest.param("Türkçe", 0, id="native-name"),
    ],
)
def test_report_language_requires_the_english_name(language: str, expected: int) -> None:
    evaluation = evaluate_research_brief_target_language(
        {"target_language": language}, {"expected_target_language": "Turkish"}
    )

    assert evaluation.score == expected


def test_brief_rejects_forbidden_terms_regardless_of_case() -> None:
    evaluation = evaluate_research_brief_leaks(
        {"research_brief": "Compare CANARY with the published prices."},
        {"forbidden_canary_terms": ["canary"]},
    )

    assert evaluation.score == 0

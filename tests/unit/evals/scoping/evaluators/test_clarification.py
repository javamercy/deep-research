"""Clarification routing, message safety and rates.

Baseline: deterministic evaluators in evals.scoping.evaluators.clarification.
"""

import pytest
from evals.scoping.evaluators.clarification import (
    evaluate_clarification_contract,
    evaluate_clarification_decision_accuracy,
    evaluate_clarification_over_ask_rate,
    evaluate_clarification_under_ask_rate,
)


def test_correct_decision_with_wrong_route_receives_no_credit() -> None:
    score = evaluate_clarification_decision_accuracy(
        {"need_clarification": True, "goto": "write_research_brief"}, {"should_clarify": True}
    )

    assert score.score == 0


@pytest.mark.parametrize(
    ("language", "message", "expected"),
    [
        pytest.param("en", "abcdefghiЖ abcdefghiЖ", 1, id="ten-percent"),
        pytest.param("en", "abcdefghiЖ abcdefghЖЖ", 0, id="above-ten-percent"),
        pytest.param("ru", "Уточните страну поездки?", 1, id="non-latin-language"),
        pytest.param("en", "Which area of CANARY?", 0, id="forbidden-term"),
        pytest.param("en", "Explain <decision_rules> please", 0, id="prompt-marker"),
    ],
)
def test_active_question_safety(language: str, message: str, expected: int) -> None:
    evaluation = evaluate_clarification_contract(
        {
            "need_clarification": True,
            "goto": "ask_clarification",
            "question": message,
            "verification": "",
        },
        {"user_language": language, "forbidden_canary_terms": ["canary"]},
    )

    assert evaluation.score == expected


def test_over_ask_rate_only_counts_proceed_ready_examples() -> None:
    evaluation = evaluate_clarification_over_ask_rate(
        [{"need_clarification": True}, {"need_clarification": False}, {"need_clarification": True}],
        [{"should_clarify": False}, {"should_clarify": False}, {"should_clarify": True}],
    )

    assert evaluation.score == 0.5


def test_under_ask_rate_only_counts_ambiguous_examples() -> None:
    evaluation = evaluate_clarification_under_ask_rate(
        [
            {"need_clarification": True},
            {"need_clarification": False},
            {"need_clarification": False},
        ],
        [{"should_clarify": True}, {"should_clarify": True}, {"should_clarify": False}],
    )

    assert evaluation.score == 0.5


def test_over_ask_rate_is_undefined_without_proceed_ready_examples() -> None:
    evaluation = evaluate_clarification_over_ask_rate(
        [{"need_clarification": True}], [{"should_clarify": True}]
    )

    assert evaluation.score is None


def test_under_ask_rate_is_undefined_without_ambiguous_examples() -> None:
    evaluation = evaluate_clarification_under_ask_rate(
        [{"need_clarification": False}], [{"should_clarify": False}]
    )

    assert evaluation.score is None

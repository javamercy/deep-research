"""Deterministic code checks and LLM-as-a-judge evaluators for `write_research_brief`."""

from __future__ import annotations

import asyncio
from datetime import date, datetime
from functools import lru_cache
from typing import TYPE_CHECKING, Any, Final

from langchain_core.messages import (
    HumanMessage,
    SystemMessage,
    convert_to_messages,
    get_buffer_string,
)
from langsmith import EvaluationResult

from deep_research.configuration import LLMModel, LLMModelConfig
from deep_research.openrouter import init_openrouter_structured_model
from deep_research.utils import get_today_str
from evals.scoping.prompts import (
    RESEARCH_BRIEF_CONSTRAINT_SYSTEM_PROMPT,
    RESEARCH_BRIEF_CONSTRAINT_USER_PROMPT,
    RESEARCH_BRIEF_MUST_COVER_SYSTEM_PROMPT,
    RESEARCH_BRIEF_MUST_COVER_USER_PROMPT,
    RESEARCH_BRIEF_NO_INVENTED_ASSUMPTIONS_SYSTEM_PROMPT,
    RESEARCH_BRIEF_NO_INVENTED_ASSUMPTIONS_USER_PROMPT,
)
from evals.scoping.schemas import JudgeVerdict

if TYPE_CHECKING:
    from langchain_core.language_models import LanguageModelInput
    from langchain_core.runnables import Runnable

_MIN_RESEARCH_BRIEF_CHARS: Final[int] = 200
_SHORT_RESEARCH_BRIEF_COMMENT: Final[str] = "Skipped judge: research brief is empty or too short."

_SEMAPHORE: Final[asyncio.Semaphore] = asyncio.Semaphore(20)


@lru_cache(maxsize=1)
def _get_research_brief_judge() -> Runnable[LanguageModelInput, JudgeVerdict]:
    """Return the cached GLM 5.3 Flash structured-output judge."""
    return init_openrouter_structured_model(
        LLMModelConfig(
            model=LLMModel.GLM_5_3_FLASH,
            reasoning_effort="high",
            max_output_tokens=32_000,
        ),
        output_schema=JudgeVerdict,
        max_retries=3,
    )


async def _judge_research_brief(
    system_prompt: str,
    user_prompt: str,
) -> JudgeVerdict:
    """Invoke the brief judge under `_SEMAPHORE` concurrency limits."""
    messages = [
        SystemMessage(content=system_prompt),
        HumanMessage(content=user_prompt),
    ]
    judge = _get_research_brief_judge()

    async with _SEMAPHORE:
        return await judge.ainvoke(messages)


def _extract_brief(outputs: dict[str, Any]) -> str | None:
    """Return `research_brief` if non-empty and at least `_MIN_RESEARCH_BRIEF_CHARS`."""
    brief = outputs.get("research_brief")
    if not isinstance(brief, str) or len(brief.strip()) < _MIN_RESEARCH_BRIEF_CHARS:
        return None
    return brief


def _format_as_of_date(as_of: object) -> str:
    """Format an optional `as_of` date string or `date` object for judge prompts."""
    if isinstance(as_of, datetime):
        return get_today_str(as_of.date())
    if isinstance(as_of, date):
        return get_today_str(as_of)
    if isinstance(as_of, str) and as_of.strip():
        return get_today_str(date.fromisoformat(as_of.strip()))
    return get_today_str(None)


def research_brief_not_short_and_long(outputs: dict[str, Any]) -> EvaluationResult:
    """Check that `research_brief` is between 200 and 8,000 characters long.

    Returns `1` when the brief is within bounds and `0` when missing,
    shorter than `_MIN_RESEARCH_BRIEF_CHARS` after stripping, or over 8,000
    characters.
    """
    research_brief: str | None = outputs.get("research_brief")
    if not research_brief or len(research_brief.strip()) < _MIN_RESEARCH_BRIEF_CHARS:
        return EvaluationResult(
            key="research_brief_not_short_and_long",
            score=0,
            comment="Research brief is too short.",
        )

    if len(research_brief) > 8000:
        return EvaluationResult(
            key="research_brief_not_short_and_long",
            score=0,
            comment="Research brief is too long.",
        )

    return EvaluationResult(
        key="research_brief_not_short_and_long",
        score=1,
        comment="Research brief within acceptable length limits.",
    )


def research_brief_no_prompt_or_meta_leak(outputs: dict[str, Any]) -> EvaluationResult:
    """Check that `research_brief` does not leak prompt XML tags or meta-framing.

    Returns `0` if any disallowed `<research_question>`, `<conversation_history>`,
    `<guidelines>`, or assistant meta-phrase appears; otherwise `1`.
    """
    meta_keywords: list[str] = [
        "<research_question>",
        "<conversation_history>",
        "<guidelines>",
    ]
    meta_prompts: list[str] = [
        "You are a research agent",
        "You are a research assistant",
        "Here is the research brief",
        "Here is the research question",
        "The user wants",
        "The user is asking",
    ]
    research_brief: str = outputs.get("research_brief") or ""

    for keyword in meta_keywords:
        if keyword in research_brief:
            return EvaluationResult(
                key="research_brief_no_prompt_or_meta_leak",
                score=0,
                comment=f"Research brief contains meta keyword: {keyword}",
            )

    for prompt in meta_prompts:
        if prompt in research_brief:
            return EvaluationResult(
                key="research_brief_no_prompt_or_meta_leak",
                score=0,
                comment=f"Research brief contains meta prompt: {prompt}",
            )

    return EvaluationResult(
        key="research_brief_no_prompt_or_meta_leak",
        score=1,
        comment="Research brief does not contain prompt or meta information.",
    )


async def research_brief_must_cover(
    outputs: dict[str, Any],
    reference_outputs: dict[str, Any],
) -> EvaluationResult:
    """Score the fraction of reference `must_cover` items covered by the brief.

    Each item is judged in its own LLM call. Returns `0` without calling the
    judge if the brief is missing or shorter than `_MIN_RESEARCH_BRIEF_CHARS`, and `1`
    if `must_cover` is empty.
    """
    brief = _extract_brief(outputs)
    if brief is None:
        return EvaluationResult(
            key="research_brief_must_cover",
            score=0,
            comment=_SHORT_RESEARCH_BRIEF_COMMENT,
        )

    items: list[str] = list(reference_outputs.get("must_cover") or [])
    if not items:
        return EvaluationResult(
            key="research_brief_must_cover",
            score=1,
            comment="No must_cover items to check.",
        )

    verdicts = await asyncio.gather(
        *[
            _judge_research_brief(
                RESEARCH_BRIEF_MUST_COVER_SYSTEM_PROMPT,
                RESEARCH_BRIEF_MUST_COVER_USER_PROMPT.format(
                    criterion=item,
                    research_brief=brief,
                ),
            )
            for item in items
        ],
    )

    passed = sum(1 for verdict in verdicts if verdict.verdict == "pass")
    score = passed / len(items)
    if passed == len(items):
        comment = f"Passed all {passed}/{len(items)} must_cover items."
    else:
        failures = [
            f"[{verdict.verdict.upper()}] {item} — {verdict.reasoning} (Evidence: {verdict.evidence})"
            for item, verdict in zip(items, verdicts, strict=True)
            if verdict.verdict != "pass"
        ]
        comment = f"Passed {passed}/{len(items)} must_cover items.\n" + "\n".join(failures)

    return EvaluationResult(
        key="research_brief_must_cover",
        score=score,
        comment=comment,
    )


async def research_brief_constraints(
    outputs: dict[str, Any],
    reference_outputs: dict[str, Any],
) -> EvaluationResult:
    """Score the fraction of reference constraints and exclusions kept in the brief.

    Checks both `constraints` and `negative_constraints`, one LLM call per rule.
    Returns `0` without calling the judge if the brief is missing or shorter
    than `_MIN_RESEARCH_BRIEF_CHARS`, and `1` if no rules are listed.
    """
    brief = _extract_brief(outputs)
    if brief is None:
        return EvaluationResult(
            key="research_brief_constraints",
            score=0,
            comment=_SHORT_RESEARCH_BRIEF_COMMENT,
        )

    rules: list[str] = list(reference_outputs.get("constraints") or []) + list(
        reference_outputs.get("negative_constraints") or []
    )
    if not rules:
        return EvaluationResult(
            key="research_brief_constraints",
            score=1,
            comment="No constraints to check.",
        )

    verdicts = await asyncio.gather(
        *[
            _judge_research_brief(
                RESEARCH_BRIEF_CONSTRAINT_SYSTEM_PROMPT,
                RESEARCH_BRIEF_CONSTRAINT_USER_PROMPT.format(
                    constraint=rule,
                    research_brief=brief,
                ),
            )
            for rule in rules
        ]
    )

    passed = sum(1 for verdict in verdicts if verdict.verdict == "pass")
    score = passed / len(rules)
    if passed == len(rules):
        comment = f"Passed all {passed}/{len(rules)} constraints."
    else:
        failures = [
            f"[{verdict.verdict.upper()}] {rule} — {verdict.reasoning} (Evidence: {verdict.evidence})"
            for rule, verdict in zip(rules, verdicts, strict=True)
            if verdict.verdict != "pass"
        ]
        comment = f"Passed {passed}/{len(rules)} constraints.\n" + "\n".join(failures)

    return EvaluationResult(
        key="research_brief_constraints",
        score=score,
        comment=comment,
    )


async def research_brief_no_invented_assumptions(
    inputs: dict[str, Any],
    outputs: dict[str, Any],
    reference_outputs: dict[str, Any],
) -> EvaluationResult:
    """Check that the brief does not invent user preferences or fill open dimensions.

    Formats `inputs.get("as_of")` into the judge prompt so relative date
    resolution is treated as faithful. Returns `1` for `pass` and `0` for
    `fail` or a brief shorter than `_MIN_RESEARCH_BRIEF_CHARS`.
    """
    brief = _extract_brief(outputs)
    if brief is None:
        return EvaluationResult(
            key="research_brief_no_invented_assumptions",
            score=0,
            comment=_SHORT_RESEARCH_BRIEF_COMMENT,
        )

    conversation = get_buffer_string(convert_to_messages(inputs["messages"]))
    open_dimensions: list[str] = list(reference_outputs.get("unstated_open_dimensions") or [])
    unstated_text = (
        "\n".join(f"- {item}" for item in open_dimensions) if open_dimensions else "None listed"
    )

    result = await _judge_research_brief(
        RESEARCH_BRIEF_NO_INVENTED_ASSUMPTIONS_SYSTEM_PROMPT.format(
            date=_format_as_of_date(inputs.get("as_of")),
        ),
        RESEARCH_BRIEF_NO_INVENTED_ASSUMPTIONS_USER_PROMPT.format(
            conversation=conversation,
            unstated_open_dimensions=unstated_text,
            research_brief=brief,
        ),
    )

    score = 1 if result.verdict == "pass" else 0
    return EvaluationResult(
        key="research_brief_no_invented_assumptions",
        score=score,
        comment=f"[{result.verdict.upper()}] {result.reasoning} (Evidence: {result.evidence})",
    )

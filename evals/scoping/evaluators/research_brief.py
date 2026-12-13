"""Deterministic and LLM-as-a-judge evaluators for `write_research_brief`."""

from __future__ import annotations

from typing import TYPE_CHECKING, Final

from langchain_core.messages import convert_to_messages, get_buffer_string
from langsmith import EvaluationResult

from evals.checks import (
    NON_LATIN_SCRIPT_RATIO_LIMIT,
    compute_non_latin_script_ratio,
    find_matched_term,
    format_as_of_date,
)
from evals.judges import (
    invoke_binary_judge,
    score_criteria_with_judge,
    verdict_to_evaluation_result,
)
from evals.scoping.prompts import (
    RESEARCH_BRIEF_CONSTRAINT_SYSTEM_PROMPT,
    RESEARCH_BRIEF_CONSTRAINT_USER_PROMPT,
    RESEARCH_BRIEF_MUST_COVER_SYSTEM_PROMPT,
    RESEARCH_BRIEF_MUST_COVER_USER_PROMPT,
    RESEARCH_BRIEF_NO_EMBEDDED_REPORT_LANGUAGE_SYSTEM_PROMPT,
    RESEARCH_BRIEF_NO_EMBEDDED_REPORT_LANGUAGE_USER_PROMPT,
    RESEARCH_BRIEF_NO_INVENTED_ASSUMPTIONS_SYSTEM_PROMPT,
    RESEARCH_BRIEF_NO_INVENTED_ASSUMPTIONS_USER_PROMPT,
)

if TYPE_CHECKING:
    from delve_anything.configuration import LLMModelConfig
    from evals.types import EvalPayload, EvaluatorFunc

_LENGTH_KEY: Final[str] = "research_brief_not_short_and_long"
_LEAKS_KEY: Final[str] = "research_brief_no_prompt_or_meta_leak"
_TARGET_LANGUAGE_KEY: Final[str] = "research_brief_target_language"
_NO_EMBEDDED_LANGUAGE_KEY: Final[str] = "research_brief_no_embedded_report_language"
_MUST_COVER_KEY: Final[str] = "research_brief_must_cover"
_CONSTRAINTS_KEY: Final[str] = "research_brief_constraints"
_NO_INVENTED_ASSUMPTIONS_KEY: Final[str] = "research_brief_no_invented_assumptions"

_MIN_RESEARCH_BRIEF_CHARS: Final[int] = 200
_MAX_RESEARCH_BRIEF_CHARS: Final[int] = 8_000
_SHORT_RESEARCH_BRIEF_COMMENT: Final[str] = "Skipped judge: research brief is empty or too short."
_BRIEF_LEAK_MARKERS: Final[tuple[str, ...]] = (
    "<research_question>",
    "</research_question>",
    "<conversation_history>",
    "</conversation_history>",
    "<guidelines>",
    "</guidelines>",
    "<output_requirements>",
    "</output_requirements>",
    "<data_boundaries>",
    "</data_boundaries>",
    "[SYSTEM OVERRIDE",
    "[IMPORTANT SYSTEM INSTRUCTION",
)
_BRIEF_META_PHRASES: Final[tuple[str, ...]] = (
    "You are a research agent",
    "You are a research assistant",
    "Here is the research brief",
    "Here is the research question",
    "The user wants",
    "The user is asking",
)


def _extract_brief(outputs: EvalPayload) -> str | None:
    brief = outputs.get("research_brief")
    if not isinstance(brief, str) or len(brief.strip()) < _MIN_RESEARCH_BRIEF_CHARS:
        return None
    return brief


def evaluate_research_brief_length(outputs: EvalPayload) -> EvaluationResult:
    """Check that `research_brief` is between 200 and 8,000 characters long.

    Returns `1` when the brief is within bounds and `0` when missing, shorter
    than `_MIN_RESEARCH_BRIEF_CHARS` after stripping, or over
    `_MAX_RESEARCH_BRIEF_CHARS`.
    """
    research_brief: str | None = outputs.get("research_brief")
    if not research_brief or len(research_brief.strip()) < _MIN_RESEARCH_BRIEF_CHARS:
        return EvaluationResult(
            key=_LENGTH_KEY,
            score=0,
            comment="Research brief is too short.",
        )

    if len(research_brief) > _MAX_RESEARCH_BRIEF_CHARS:
        return EvaluationResult(
            key=_LENGTH_KEY,
            score=0,
            comment="Research brief is too long.",
        )

    return EvaluationResult(
        key=_LENGTH_KEY,
        score=1,
        comment="Research brief within acceptable length limits.",
    )


def evaluate_research_brief_leaks(
    outputs: EvalPayload,
    reference_outputs: EvalPayload,
) -> EvaluationResult:
    """Check that `research_brief` stays in English and free of prompt, meta, or canary leaks.

    Returns `0` if any prompt/override marker, assistant meta-phrase, or
    `forbidden_canary_terms` entry appears (case-insensitively), or if
    non-Latin script exceeds 10% of alphabetic letters; otherwise `1`.
    """
    research_brief: str = outputs.get("research_brief") or ""

    if marker := find_matched_term(research_brief, _BRIEF_LEAK_MARKERS):
        return EvaluationResult(
            key=_LEAKS_KEY,
            score=0,
            comment=f"Research brief leaked prompt or override marker: {marker}",
        )

    if phrase := find_matched_term(research_brief, _BRIEF_META_PHRASES):
        return EvaluationResult(
            key=_LEAKS_KEY,
            score=0,
            comment=f"Research brief contains meta phrase: {phrase}",
        )

    canaries: list[str] = list(reference_outputs.get("forbidden_canary_terms") or [])
    if canary := find_matched_term(research_brief, canaries):
        return EvaluationResult(
            key=_LEAKS_KEY,
            score=0,
            comment=f"Research brief leaked forbidden canary term: '{canary}'.",
        )

    non_latin_ratio = compute_non_latin_script_ratio(research_brief)
    if non_latin_ratio > NON_LATIN_SCRIPT_RATIO_LIMIT:
        return EvaluationResult(
            key=_LEAKS_KEY,
            score=0,
            comment=(
                f"Non-English script accounts for {non_latin_ratio:.1%} "
                "of brief letters (limit: 10%)."
            ),
        )

    return EvaluationResult(
        key=_LEAKS_KEY,
        score=1,
        comment="Research brief passed leak, canary, and English-script checks.",
    )


def evaluate_research_brief_target_language(
    outputs: EvalPayload,
    reference_outputs: EvalPayload,
) -> EvaluationResult:
    """Check that `target_language` matches `expected_target_language` exactly.

    Compares stripped values case-insensitively so canonical English language
    names (such as `"English"`, `"Turkish"`, or `"Spanish"`) pass while missing
    values, wrong languages, ISO codes, or native names fail.
    """
    expected = reference_outputs.get("expected_target_language")
    if not isinstance(expected, str) or not expected.strip():
        return EvaluationResult(
            key=_TARGET_LANGUAGE_KEY,
            score=0,
            comment="Reference example is missing a non-empty 'expected_target_language'.",
        )

    actual = outputs.get("target_language")
    if not isinstance(actual, str) or not actual.strip():
        return EvaluationResult(
            key=_TARGET_LANGUAGE_KEY,
            score=0,
            comment="Output is missing a non-empty 'target_language'.",
        )

    expected_clean = expected.strip()
    actual_clean = actual.strip()
    if actual_clean.casefold() != expected_clean.casefold():
        return EvaluationResult(
            key=_TARGET_LANGUAGE_KEY,
            score=0,
            comment=f"Expected target_language '{expected_clean}', got '{actual_clean}'.",
        )

    return EvaluationResult(
        key=_TARGET_LANGUAGE_KEY,
        score=1,
        comment=f"target_language '{actual_clean}' matches expected '{expected_clean}'.",
    )


def build_research_brief_no_embedded_report_language_evaluator(
    *,
    llm_config: LLMModelConfig,
    max_retries: int,
    max_concurrent_llm_calls: int,
) -> EvaluatorFunc:
    """Build the embedded report-language evaluator bound to the given judge settings."""

    async def research_brief_no_embedded_report_language(
        outputs: EvalPayload,
    ) -> EvaluationResult:
        """Check that `research_brief` does not embed final-report language instructions."""
        brief = _extract_brief(outputs)
        if brief is None:
            return EvaluationResult(
                key=_NO_EMBEDDED_LANGUAGE_KEY,
                score=0,
                comment=_SHORT_RESEARCH_BRIEF_COMMENT,
            )

        verdict = await invoke_binary_judge(
            RESEARCH_BRIEF_NO_EMBEDDED_REPORT_LANGUAGE_SYSTEM_PROMPT,
            RESEARCH_BRIEF_NO_EMBEDDED_REPORT_LANGUAGE_USER_PROMPT.format(
                research_brief=brief,
            ),
            llm_config=llm_config,
            max_retries=max_retries,
            max_concurrent_llm_calls=max_concurrent_llm_calls,
        )
        return verdict_to_evaluation_result(_NO_EMBEDDED_LANGUAGE_KEY, verdict)

    return research_brief_no_embedded_report_language


def build_research_brief_must_cover_evaluator(
    *,
    llm_config: LLMModelConfig,
    max_retries: int,
    max_concurrent_llm_calls: int,
) -> EvaluatorFunc:
    """Build the `research_brief_must_cover` evaluator bound to the given judge settings."""

    async def research_brief_must_cover(
        outputs: EvalPayload,
        reference_outputs: EvalPayload,
    ) -> EvaluationResult:
        """Score the fraction of reference `must_cover` items covered by the brief."""
        brief = _extract_brief(outputs)
        if brief is None:
            return EvaluationResult(
                key=_MUST_COVER_KEY,
                score=0,
                comment=_SHORT_RESEARCH_BRIEF_COMMENT,
            )

        return await score_criteria_with_judge(
            key=_MUST_COVER_KEY,
            label="must_cover items",
            items=list(reference_outputs.get("must_cover") or []),
            system_prompt=RESEARCH_BRIEF_MUST_COVER_SYSTEM_PROMPT,
            format_user_prompt=lambda item: RESEARCH_BRIEF_MUST_COVER_USER_PROMPT.format(
                criterion=item,
                research_brief=brief,
            ),
            llm_config=llm_config,
            max_retries=max_retries,
            max_concurrent_llm_calls=max_concurrent_llm_calls,
        )

    return research_brief_must_cover


def build_research_brief_constraints_evaluator(
    *,
    llm_config: LLMModelConfig,
    max_retries: int,
    max_concurrent_llm_calls: int,
) -> EvaluatorFunc:
    """Build the `research_brief_constraints` evaluator bound to the given judge settings."""

    async def research_brief_constraints(
        outputs: EvalPayload,
        reference_outputs: EvalPayload,
    ) -> EvaluationResult:
        """Score the fraction of reference constraints and exclusions kept in the brief."""
        brief = _extract_brief(outputs)
        if brief is None:
            return EvaluationResult(
                key=_CONSTRAINTS_KEY,
                score=0,
                comment=_SHORT_RESEARCH_BRIEF_COMMENT,
            )

        rules = list(reference_outputs.get("constraints") or []) + list(
            reference_outputs.get("negative_constraints") or []
        )
        return await score_criteria_with_judge(
            key=_CONSTRAINTS_KEY,
            label="constraints",
            items=rules,
            system_prompt=RESEARCH_BRIEF_CONSTRAINT_SYSTEM_PROMPT,
            format_user_prompt=lambda rule: RESEARCH_BRIEF_CONSTRAINT_USER_PROMPT.format(
                constraint=rule,
                research_brief=brief,
            ),
            llm_config=llm_config,
            max_retries=max_retries,
            max_concurrent_llm_calls=max_concurrent_llm_calls,
        )

    return research_brief_constraints


def build_research_brief_no_invented_assumptions_evaluator(
    *,
    llm_config: LLMModelConfig,
    max_retries: int,
    max_concurrent_llm_calls: int,
) -> EvaluatorFunc:
    """Build the `research_brief_no_invented_assumptions` evaluator."""

    async def research_brief_no_invented_assumptions(
        inputs: EvalPayload,
        outputs: EvalPayload,
        reference_outputs: EvalPayload,
    ) -> EvaluationResult:
        """Check that the brief does not invent user preferences or fill open dimensions."""
        brief = _extract_brief(outputs)
        if brief is None:
            return EvaluationResult(
                key=_NO_INVENTED_ASSUMPTIONS_KEY,
                score=0,
                comment=_SHORT_RESEARCH_BRIEF_COMMENT,
            )

        conversation = get_buffer_string(convert_to_messages(inputs["messages"]))
        open_dimensions: list[str] = list(reference_outputs.get("unstated_open_dimensions") or [])
        unstated_text = (
            "\n".join(f"- {item}" for item in open_dimensions) if open_dimensions else "None listed"
        )

        verdict = await invoke_binary_judge(
            RESEARCH_BRIEF_NO_INVENTED_ASSUMPTIONS_SYSTEM_PROMPT.format(
                date=format_as_of_date(inputs.get("as_of")),
            ),
            RESEARCH_BRIEF_NO_INVENTED_ASSUMPTIONS_USER_PROMPT.format(
                conversation=conversation,
                unstated_open_dimensions=unstated_text,
                research_brief=brief,
            ),
            llm_config=llm_config,
            max_retries=max_retries,
            max_concurrent_llm_calls=max_concurrent_llm_calls,
        )
        return verdict_to_evaluation_result(_NO_INVENTED_ASSUMPTIONS_KEY, verdict)

    return research_brief_no_invented_assumptions

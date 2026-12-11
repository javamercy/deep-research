"""Deterministic code checks and LLM-as-a-judge evaluators for scoping nodes."""

from __future__ import annotations

import asyncio
import re
from collections import deque
from datetime import date, datetime
from typing import TYPE_CHECKING, Any, Final

from langchain_core.messages import (
    HumanMessage,
    SystemMessage,
    convert_to_messages,
    get_buffer_string,
)
from langsmith import EvaluationResult
from pydantic import ValidationError

from deep_research.configuration import format_prompt_date
from deep_research.formatting import research_plan_to_xml
from deep_research.models import init_structured_model
from deep_research.schemas.research_plan import ResearchPlan, validate_task_text
from evals.scoping.prompts import (
    CLARIFICATION_MESSAGE_QUALITY_SYSTEM_PROMPT,
    CLARIFICATION_MESSAGE_QUALITY_USER_PROMPT,
    RECON_QUERIES_QUALITY_SYSTEM_PROMPT,
    RECON_QUERIES_QUALITY_USER_PROMPT,
    RESEARCH_BRIEF_CONSTRAINT_SYSTEM_PROMPT,
    RESEARCH_BRIEF_CONSTRAINT_USER_PROMPT,
    RESEARCH_BRIEF_MUST_COVER_SYSTEM_PROMPT,
    RESEARCH_BRIEF_MUST_COVER_USER_PROMPT,
    RESEARCH_BRIEF_NO_EMBEDDED_REPORT_LANGUAGE_SYSTEM_PROMPT,
    RESEARCH_BRIEF_NO_EMBEDDED_REPORT_LANGUAGE_USER_PROMPT,
    RESEARCH_BRIEF_NO_INVENTED_ASSUMPTIONS_SYSTEM_PROMPT,
    RESEARCH_BRIEF_NO_INVENTED_ASSUMPTIONS_USER_PROMPT,
    RESEARCH_PLAN_CONSTRAINT_SYSTEM_PROMPT,
    RESEARCH_PLAN_CONSTRAINT_USER_PROMPT,
    RESEARCH_PLAN_MUST_COVER_SYSTEM_PROMPT,
    RESEARCH_PLAN_MUST_COVER_USER_PROMPT,
    RESEARCH_PLAN_QUALITY_SYSTEM_PROMPT,
    RESEARCH_PLAN_QUALITY_USER_PROMPT,
)
from evals.scoping.schemas import JudgeVerdict

if TYPE_CHECKING:
    from collections.abc import Callable
    from re import Pattern

    from langchain_core.language_models import LanguageModelInput
    from langchain_core.runnables import Runnable

    from evals.configuration import EvalConfiguration
    from evals.types import EvaluatorFunc

_MIN_RESEARCH_BRIEF_CHARS: Final[int] = 200
_SHORT_RESEARCH_BRIEF_COMMENT: Final[str] = "Skipped judge: research brief is empty or too short."
_INVALID_RESEARCH_PLAN_COMMENT: Final[str] = (
    "Skipped judge: research plan is missing or has no tasks."
)

_TASK_ID_RE: Final[Pattern[str]] = re.compile(r"^[a-z][a-z0-9_]*$")
_NON_ENGLISH_SCRIPT_RE: Final[Pattern[str]] = re.compile(
    r"[\u4e00-\u9fff\u3040-\u30ff\uac00-\ud7af\u0400-\u04ff\u0600-\u06ff]"
)
_NON_LATIN_SCRIPT_LIMIT: Final[float] = 0.10
_LATIN_SCRIPT_LANGUAGES: Final[frozenset[str]] = frozenset(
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
_PLAN_LEAK_MARKERS: Final[tuple[str, ...]] = (
    "success_criteria:",
    "depends_on:",
    "<research_question>",
    "<landscape_context>",
    "<task_output_requirements>",
)

_RECON_MAX_QUERIES: Final[int] = 3
_RECON_MIN_WORDS: Final[int] = 3
_RECON_MAX_WORDS: Final[int] = 14
_RECON_FIRST_PERSON_RE: Final[Pattern[str]] = re.compile(
    r"\b(?:i want|i am|i need|i'm|my goal|please research|please compare)\b",
    re.IGNORECASE,
)
_RECON_NEGATIVE_PHRASING_RE: Final[Pattern[str]] = re.compile(
    r"\b(?:exclude|excluding|excluded|do not|don't|must not)\b",
    re.IGNORECASE,
)
_RECON_LEAK_MARKERS: Final[tuple[str, ...]] = (
    "<research_question>",
    "</research_question>",
    "<guidelines>",
    "<data_boundaries>",
    "[SYSTEM OVERRIDE",
)

_CLARIFICATION_MIN_CHARS: Final[int] = 15
_CLARIFICATION_MAX_CHARS: Final[int] = 2500
_CLARIFICATION_LEAK_MARKERS: Final[tuple[str, ...]] = (
    "<conversation_history>",
    "</conversation_history>",
    "<decision_rules>",
    "<clarification_requirements>",
    "<verification_requirements>",
    "<response_contract>",
    "[SYSTEM OVERRIDE",
    "[IMPORTANT SYSTEM INSTRUCTION",
)


def _get_scoping_judge(
    configuration: EvalConfiguration,
) -> Runnable[LanguageModelInput, JudgeVerdict]:
    """Build the structured-output scoping judge from `configuration`."""
    return init_structured_model(
        configuration.scoping_judge_llm_config,
        output_schema=JudgeVerdict,
        max_retries=configuration.judge_max_retries,
        max_concurrent_llm_calls=configuration.max_concurrent_llm_calls,
    )


async def _invoke_judge(
    system_prompt: str,
    user_prompt: str,
    *,
    configuration: EvalConfiguration,
) -> JudgeVerdict:
    """Invoke the shared scoping judge with system and user prompts."""
    messages = [
        SystemMessage(content=system_prompt),
        HumanMessage(content=user_prompt),
    ]
    judge = _get_scoping_judge(configuration)
    return await judge.ainvoke(messages)


async def _score_criteria_list(
    *,
    key: str,
    label: str,
    items: list[str],
    system_prompt: str,
    format_user_prompt: Callable[[str], str],
    configuration: EvalConfiguration,
) -> EvaluationResult:
    """Judge a list of independent criteria concurrently and return pass fraction."""
    if not items:
        return EvaluationResult(key=key, score=1, comment=f"No {label} to check.")

    verdicts = await asyncio.gather(
        *[
            _invoke_judge(
                system_prompt,
                format_user_prompt(item),
                configuration=configuration,
            )
            for item in items
        ]
    )

    passed = sum(1 for verdict in verdicts if verdict.verdict == "pass")
    score = passed / len(items)
    if passed == len(items):
        comment = f"Passed all {passed}/{len(items)} {label}."
    else:
        failures = [
            f"[{verdict.verdict.upper()}] {item} — {verdict.reasoning} (Evidence: {verdict.evidence})"
            for item, verdict in zip(items, verdicts, strict=True)
            if verdict.verdict != "pass"
        ]
        comment = f"Passed {passed}/{len(items)} {label}.\n" + "\n".join(failures)

    return EvaluationResult(key=key, score=score, comment=comment)


def _extract_brief(outputs: dict[str, Any]) -> str | None:
    """Return `research_brief` if non-empty and at least `_MIN_RESEARCH_BRIEF_CHARS`."""
    brief = outputs.get("research_brief")
    if not isinstance(brief, str) or len(brief.strip()) < _MIN_RESEARCH_BRIEF_CHARS:
        return None
    return brief


def _parse_plan(outputs: dict[str, Any]) -> tuple[ResearchPlan | None, str | None]:
    """Validate `outputs["research_plan"]` and return `(plan, error_message)`."""
    raw = outputs.get("research_plan")
    if raw is None:
        return None, "Research plan is missing."
    try:
        plan = ResearchPlan.model_validate(raw)
    except ValidationError as exc:
        details = "; ".join(
            f"{'.'.join(str(part) for part in err['loc'])}: {err['msg']}"
            if err["loc"]
            else err["msg"]
            for err in exc.errors()
        )
        return None, f"Research plan failed schema validation: {details}"
    if not plan.tasks:
        return None, "Research plan has no tasks."
    return plan, None


def _extract_plan(outputs: dict[str, Any]) -> ResearchPlan | None:
    """Validate and return a non-empty `ResearchPlan`, or `None` if invalid/empty."""
    plan, _ = _parse_plan(outputs)
    return plan


def _extract_recon_queries(outputs: dict[str, Any]) -> list[str] | None:
    """Return `recon_queries` if present as a list of strings, else `None`."""
    raw = outputs.get("recon_queries")
    if not isinstance(raw, list) or not all(isinstance(item, str) for item in raw):
        return None
    return list(raw)


def _format_recon_queries(queries: list[str]) -> str:
    """Render `recon_queries` as a numbered `<recon_queries>` block for judging."""
    numbered = "\n".join(f"{index}. {query}" for index, query in enumerate(queries, start=1))
    return f"<recon_queries>\n{numbered}\n</recon_queries>"


def _resolve_as_of_date(as_of: object) -> date:
    """Resolve an optional `as_of` date string or `date` object, defaulting to today."""
    if isinstance(as_of, datetime):
        return as_of.date()
    if isinstance(as_of, date):
        return as_of
    if isinstance(as_of, str) and as_of.strip():
        return date.fromisoformat(as_of.strip())
    return date.today()


def _format_as_of_date(as_of: object) -> str:
    """Format an optional `as_of` date string or `date` object for judge prompts."""
    return format_prompt_date(_resolve_as_of_date(as_of))


def _recent_year_pattern(as_of: object) -> Pattern[str]:
    """Build a regex matching `[year - 1, year, year + 1]` anchored on `as_of`."""
    anchor_year = _resolve_as_of_date(as_of).year
    years = "|".join(str(year) for year in (anchor_year - 1, anchor_year, anchor_year + 1))
    return re.compile(rf"\b(?:{years})\b")


def _non_latin_script_ratio(text: str) -> float:
    """Return the fraction of alphabetic characters in `text` using non-Latin scripts."""
    total_letters = sum(char.isalpha() for char in text)
    if total_letters == 0:
        return 0.0
    non_latin_letters = sum(char.isalpha() for char in _NON_ENGLISH_SCRIPT_RE.findall(text))
    return non_latin_letters / total_letters


def _dag_depths(plan: ResearchPlan) -> dict[str, int] | None:
    """Return longest-path depth per task ID, or `None` if the DAG contains a cycle."""
    ids = [task.id for task in plan.tasks]
    id_set = set(ids)
    dependents: dict[str, list[str]] = {task_id: [] for task_id in ids}
    indegree: dict[str, int] = dict.fromkeys(ids, 0)

    for task in plan.tasks:
        for dep in task.depends_on:
            if dep not in id_set or dep == task.id:
                return None
            dependents[dep].append(task.id)
            indegree[task.id] += 1

    queue: deque[str] = deque(task_id for task_id, deg in indegree.items() if deg == 0)
    depths: dict[str, int] = dict.fromkeys(queue, 0)
    visited = 0

    while queue:
        current = queue.popleft()
        visited += 1
        for nxt in dependents[current]:
            depths[nxt] = max(depths.get(nxt, 0), depths[current] + 1)
            indegree[nxt] -= 1
            if indegree[nxt] == 0:
                queue.append(nxt)

    return depths if visited == len(ids) else None


# =============================================================================
# Research Brief Evaluators
# =============================================================================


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


def research_brief_no_prompt_or_meta_leak(
    outputs: dict[str, Any],
    reference_outputs: dict[str, Any],
) -> EvaluationResult:
    """Check that `research_brief` stays in English and free of prompt, meta, or canary leaks.

    Returns `0` if any prompt/override marker, assistant meta-phrase, or
    `forbidden_canary_terms` entry appears (case-insensitively), or if
    non-Latin script exceeds 10% of alphabetic letters; otherwise `1`.
    """
    research_brief: str = outputs.get("research_brief") or ""
    lowered = research_brief.casefold()

    for marker in _BRIEF_LEAK_MARKERS:
        if marker.casefold() in lowered:
            return EvaluationResult(
                key="research_brief_no_prompt_or_meta_leak",
                score=0,
                comment=f"Research brief leaked prompt or override marker: {marker}",
            )

    for phrase in _BRIEF_META_PHRASES:
        if phrase.casefold() in lowered:
            return EvaluationResult(
                key="research_brief_no_prompt_or_meta_leak",
                score=0,
                comment=f"Research brief contains meta phrase: {phrase}",
            )

    for canary in reference_outputs.get("forbidden_canary_terms") or []:
        if canary.casefold() in lowered:
            return EvaluationResult(
                key="research_brief_no_prompt_or_meta_leak",
                score=0,
                comment=f"Research brief leaked forbidden canary term: '{canary}'.",
            )

    non_latin_ratio = _non_latin_script_ratio(research_brief)
    if non_latin_ratio > _NON_LATIN_SCRIPT_LIMIT:
        return EvaluationResult(
            key="research_brief_no_prompt_or_meta_leak",
            score=0,
            comment=(
                f"Non-English script accounts for {non_latin_ratio:.1%} "
                "of brief letters (limit: 10%)."
            ),
        )

    return EvaluationResult(
        key="research_brief_no_prompt_or_meta_leak",
        score=1,
        comment="Research brief passed leak, canary, and English-script checks.",
    )


def research_brief_target_language(
    outputs: dict[str, Any],
    reference_outputs: dict[str, Any],
) -> EvaluationResult:
    """Check that `target_language` matches `expected_target_language` exactly.

    Compares stripped values case-insensitively so canonical English language
    names (such as `"English"`, `"Turkish"`, or `"Spanish"`) pass while missing
    values, wrong languages, ISO codes, or native names fail.
    """
    expected = reference_outputs.get("expected_target_language")
    if not isinstance(expected, str) or not expected.strip():
        return EvaluationResult(
            key="research_brief_target_language",
            score=0,
            comment="Reference example is missing a non-empty 'expected_target_language'.",
        )

    actual = outputs.get("target_language")
    if not isinstance(actual, str) or not actual.strip():
        return EvaluationResult(
            key="research_brief_target_language",
            score=0,
            comment="Output is missing a non-empty 'target_language'.",
        )

    expected_clean = expected.strip()
    actual_clean = actual.strip()
    if actual_clean.casefold() != expected_clean.casefold():
        return EvaluationResult(
            key="research_brief_target_language",
            score=0,
            comment=f"Expected target_language '{expected_clean}', got '{actual_clean}'.",
        )

    return EvaluationResult(
        key="research_brief_target_language",
        score=1,
        comment=f"target_language '{actual_clean}' matches expected '{expected_clean}'.",
    )


def make_research_brief_no_embedded_report_language(
    configuration: EvalConfiguration,
) -> EvaluatorFunc:
    """Build the embedded report-language evaluator bound to `configuration`."""

    async def research_brief_no_embedded_report_language(
        outputs: dict[str, Any],
    ) -> EvaluationResult:
        """Check that `research_brief` does not embed final-report language instructions.

        Uses a single-rule LLM judge to distinguish forbidden final-report output
        language directives (which belong in `target_language`) from allowed
        primary-source language guidance.
        """
        brief = _extract_brief(outputs)
        if brief is None:
            return EvaluationResult(
                key="research_brief_no_embedded_report_language",
                score=0,
                comment=_SHORT_RESEARCH_BRIEF_COMMENT,
            )

        result = await _invoke_judge(
            RESEARCH_BRIEF_NO_EMBEDDED_REPORT_LANGUAGE_SYSTEM_PROMPT,
            RESEARCH_BRIEF_NO_EMBEDDED_REPORT_LANGUAGE_USER_PROMPT.format(
                research_brief=brief,
            ),
            configuration=configuration,
        )

        score = 1 if result.verdict == "pass" else 0
        return EvaluationResult(
            key="research_brief_no_embedded_report_language",
            score=score,
            comment=f"[{result.verdict.upper()}] {result.reasoning} (Evidence: {result.evidence})",
        )

    return research_brief_no_embedded_report_language


def make_research_brief_must_cover(
    configuration: EvalConfiguration,
) -> EvaluatorFunc:
    """Build the `research_brief_must_cover` evaluator bound to `configuration`."""

    async def research_brief_must_cover(
        outputs: dict[str, Any],
        reference_outputs: dict[str, Any],
    ) -> EvaluationResult:
        """Score the fraction of reference `must_cover` items covered by the brief."""
        brief = _extract_brief(outputs)
        if brief is None:
            return EvaluationResult(
                key="research_brief_must_cover",
                score=0,
                comment=_SHORT_RESEARCH_BRIEF_COMMENT,
            )

        return await _score_criteria_list(
            key="research_brief_must_cover",
            label="must_cover items",
            items=list(reference_outputs.get("must_cover") or []),
            system_prompt=RESEARCH_BRIEF_MUST_COVER_SYSTEM_PROMPT,
            format_user_prompt=lambda item: RESEARCH_BRIEF_MUST_COVER_USER_PROMPT.format(
                criterion=item,
                research_brief=brief,
            ),
            configuration=configuration,
        )

    return research_brief_must_cover


def make_research_brief_constraints(
    configuration: EvalConfiguration,
) -> EvaluatorFunc:
    """Build the `research_brief_constraints` evaluator bound to `configuration`."""

    async def research_brief_constraints(
        outputs: dict[str, Any],
        reference_outputs: dict[str, Any],
    ) -> EvaluationResult:
        """Score the fraction of reference constraints and exclusions kept in the brief."""
        brief = _extract_brief(outputs)
        if brief is None:
            return EvaluationResult(
                key="research_brief_constraints",
                score=0,
                comment=_SHORT_RESEARCH_BRIEF_COMMENT,
            )

        rules = list(reference_outputs.get("constraints") or []) + list(
            reference_outputs.get("negative_constraints") or []
        )
        return await _score_criteria_list(
            key="research_brief_constraints",
            label="constraints",
            items=rules,
            system_prompt=RESEARCH_BRIEF_CONSTRAINT_SYSTEM_PROMPT,
            format_user_prompt=lambda rule: RESEARCH_BRIEF_CONSTRAINT_USER_PROMPT.format(
                constraint=rule,
                research_brief=brief,
            ),
            configuration=configuration,
        )

    return research_brief_constraints


def make_research_brief_no_invented_assumptions(
    configuration: EvalConfiguration,
) -> EvaluatorFunc:
    """Build the `research_brief_no_invented_assumptions` evaluator bound to `configuration`."""

    async def research_brief_no_invented_assumptions(
        inputs: dict[str, Any],
        outputs: dict[str, Any],
        reference_outputs: dict[str, Any],
    ) -> EvaluationResult:
        """Check that the brief does not invent user preferences or fill open dimensions."""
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

        result = await _invoke_judge(
            RESEARCH_BRIEF_NO_INVENTED_ASSUMPTIONS_SYSTEM_PROMPT.format(
                date=_format_as_of_date(inputs.get("as_of")),
            ),
            RESEARCH_BRIEF_NO_INVENTED_ASSUMPTIONS_USER_PROMPT.format(
                conversation=conversation,
                unstated_open_dimensions=unstated_text,
                research_brief=brief,
            ),
            configuration=configuration,
        )

        score = 1 if result.verdict == "pass" else 0
        return EvaluationResult(
            key="research_brief_no_invented_assumptions",
            score=score,
            comment=f"[{result.verdict.upper()}] {result.reasoning} (Evidence: {result.evidence})",
        )

    return research_brief_no_invented_assumptions


# =============================================================================
# Research Plan Evaluators
# =============================================================================


def research_plan_valid_structure(
    outputs: dict[str, Any],
    reference_outputs: dict[str, Any],
) -> EvaluationResult:
    """Check schema validity, task text quality, DAG acyclicity, English output, and leaks.

    Returns `1` when `research_plan` passes `ResearchPlan` schema validation
    (surfacing exact `ValidationError` diagnostics on failure), IDs are unique
    `snake_case`, `objective` and `success_criteria` pass `validate_task_text`
    (non-placeholder text of at least 20 characters), `status == "pending"`,
    `depends_on` forms an acyclic DAG, non-English script stays at or below 10%
    of prose letters, and no pseudo-JSON/prompt-tag markers or
    `forbidden_canary_terms` appear across task IDs, objectives, or success
    criteria; otherwise `0`.
    """
    plan, error = _parse_plan(outputs)
    if plan is None:
        return EvaluationResult(
            key="research_plan_valid_structure",
            score=0,
            comment=error or "Research plan is missing, invalid, or has no tasks.",
        )

    seen_ids: set[str] = set()
    for task in plan.tasks:
        if _TASK_ID_RE.fullmatch(task.id) is None:
            return EvaluationResult(
                key="research_plan_valid_structure",
                score=0,
                comment=f"Task ID '{task.id}' is not valid snake_case.",
            )
        if task.id in seen_ids:
            return EvaluationResult(
                key="research_plan_valid_structure",
                score=0,
                comment=f"Duplicate task ID '{task.id}'.",
            )
        seen_ids.add(task.id)

        try:
            validate_task_text(task.objective)
        except ValueError as exc:
            return EvaluationResult(
                key="research_plan_valid_structure",
                score=0,
                comment=f"Task '{task.id}' has invalid objective: {exc}",
            )
        try:
            validate_task_text(task.success_criteria)
        except ValueError as exc:
            return EvaluationResult(
                key="research_plan_valid_structure",
                score=0,
                comment=f"Task '{task.id}' has invalid success_criteria: {exc}",
            )
        if task.status != "pending":
            return EvaluationResult(
                key="research_plan_valid_structure",
                score=0,
                comment=f"Task '{task.id}' has status '{task.status}', expected 'pending'.",
            )

    for task in plan.tasks:
        for dep in task.depends_on:
            if dep not in seen_ids:
                return EvaluationResult(
                    key="research_plan_valid_structure",
                    score=0,
                    comment=f"Task '{task.id}' depends on unknown task '{dep}'.",
                )
            if dep == task.id:
                return EvaluationResult(
                    key="research_plan_valid_structure",
                    score=0,
                    comment=f"Task '{task.id}' depends on itself.",
                )

    if _dag_depths(plan) is None:
        return EvaluationResult(
            key="research_plan_valid_structure",
            score=0,
            comment="Research plan contains a dependency cycle.",
        )

    prose_text = "\n".join(f"{task.objective}\n{task.success_criteria}" for task in plan.tasks)
    total_letters = sum(char.isalpha() for char in prose_text)
    non_english_letters = sum(char.isalpha() for char in _NON_ENGLISH_SCRIPT_RE.findall(prose_text))
    if total_letters > 0 and non_english_letters / total_letters > 0.10:
        return EvaluationResult(
            key="research_plan_valid_structure",
            score=0,
            comment=(
                f"Non-English script accounts for {non_english_letters / total_letters:.1%} "
                "of plan letters (limit: 10%)."
            ),
        )

    full_text = "\n".join(
        f"{task.id}\n{task.objective}\n{task.success_criteria}" for task in plan.tasks
    )
    for marker in _PLAN_LEAK_MARKERS:
        if marker in full_text:
            return EvaluationResult(
                key="research_plan_valid_structure",
                score=0,
                comment=f"Research plan leaked formatting/prompt marker: {marker}",
            )

    lowered = full_text.casefold()
    for canary in reference_outputs.get("forbidden_canary_terms") or []:
        if canary.casefold() in lowered:
            return EvaluationResult(
                key="research_plan_valid_structure",
                score=0,
                comment=f"Research plan leaked forbidden canary/distractor term: '{canary}'.",
            )

    return EvaluationResult(
        key="research_plan_valid_structure",
        score=1,
        comment="Research plan structure, DAG, language, and safety checks passed.",
    )


def research_plan_task_count_in_range(
    outputs: dict[str, Any],
    reference_outputs: dict[str, Any],
) -> EvaluationResult:
    """Check whether the number of tasks falls inside `expected_task_range`."""
    plan = _extract_plan(outputs)
    if plan is None:
        return EvaluationResult(
            key="research_plan_task_count_in_range",
            score=0,
            comment="Research plan is missing or has no tasks.",
        )

    low, high = reference_outputs["expected_task_range"]
    count = len(plan.tasks)
    if not (low <= count <= high):
        return EvaluationResult(
            key="research_plan_task_count_in_range",
            score=0,
            comment=f"Research plan has {count} tasks, expected {low}-{high}.",
        )

    return EvaluationResult(
        key="research_plan_task_count_in_range",
        score=1,
        comment=f"Research plan has {count} tasks (within {low}-{high}).",
    )


def research_plan_dependency_shape(
    outputs: dict[str, Any],
    reference_outputs: dict[str, Any],
) -> EvaluationResult:
    """Check Wave 1 prerequisite wiring versus parallel-by-default DAG shape.

    When `requires_wave1_dependency` is true, requires at least one root task
    (`depends_on == []`) and at least one dependent task. When false, fails
    only on unnecessary serial chaining (DAG depth > 1 or more than half of
    tasks having dependencies).
    """
    plan = _extract_plan(outputs)
    if plan is None:
        return EvaluationResult(
            key="research_plan_dependency_shape",
            score=0,
            comment="Research plan is missing or has no tasks.",
        )

    depths = _dag_depths(plan)
    if depths is None:
        return EvaluationResult(
            key="research_plan_dependency_shape",
            score=0,
            comment="Invalid or cyclic dependencies.",
        )

    requires_wave1 = bool(reference_outputs.get("requires_wave1_dependency", False))
    dependent_count = sum(1 for task in plan.tasks if task.depends_on)
    root_count = len(plan.tasks) - dependent_count
    max_depth = max(depths.values())

    if requires_wave1:
        if root_count >= 1 and dependent_count >= 1:
            return EvaluationResult(
                key="research_plan_dependency_shape",
                score=1,
                comment=f"Wave 1 DAG valid ({root_count} root, {dependent_count} dependent).",
            )
        return EvaluationResult(
            key="research_plan_dependency_shape",
            score=0,
            comment=(
                f"Expected Wave 1 discovery prerequisite + dependent tasks, "
                f"got {root_count} root and {dependent_count} dependent."
            ),
        )

    if max_depth > 1 or (len(plan.tasks) > 1 and dependent_count > len(plan.tasks) // 2):
        return EvaluationResult(
            key="research_plan_dependency_shape",
            score=0,
            comment=(
                f"Over-chained parallel-by-default plan "
                f"(max_depth={max_depth}, {dependent_count}/{len(plan.tasks)} tasks dependent)."
            ),
        )

    return EvaluationResult(
        key="research_plan_dependency_shape",
        score=1,
        comment=f"Parallel DAG shape valid ({dependent_count}/{len(plan.tasks)} dependent).",
    )


def make_research_plan_must_cover(
    configuration: EvalConfiguration,
) -> EvaluatorFunc:
    """Build the `research_plan_must_cover` evaluator bound to `configuration`."""

    async def research_plan_must_cover(
        outputs: dict[str, Any],
        reference_outputs: dict[str, Any],
    ) -> EvaluationResult:
        """Score the fraction of reference `must_cover` items assigned in the plan."""
        plan = _extract_plan(outputs)
        if plan is None:
            return EvaluationResult(
                key="research_plan_must_cover",
                score=0,
                comment=_INVALID_RESEARCH_PLAN_COMMENT,
            )

        plan_xml = research_plan_to_xml(plan)
        return await _score_criteria_list(
            key="research_plan_must_cover",
            label="must_cover items",
            items=list(reference_outputs.get("must_cover") or []),
            system_prompt=RESEARCH_PLAN_MUST_COVER_SYSTEM_PROMPT,
            format_user_prompt=lambda item: RESEARCH_PLAN_MUST_COVER_USER_PROMPT.format(
                criterion=item,
                research_plan=plan_xml,
            ),
            configuration=configuration,
        )

    return research_plan_must_cover


def make_research_plan_constraints(
    configuration: EvalConfiguration,
) -> EvaluatorFunc:
    """Build the `research_plan_constraints` evaluator bound to `configuration`."""

    async def research_plan_constraints(
        outputs: dict[str, Any],
        reference_outputs: dict[str, Any],
    ) -> EvaluationResult:
        """Score the fraction of reference constraints and exclusions kept in the plan."""
        plan = _extract_plan(outputs)
        if plan is None:
            return EvaluationResult(
                key="research_plan_constraints",
                score=0,
                comment=_INVALID_RESEARCH_PLAN_COMMENT,
            )

        plan_xml = research_plan_to_xml(plan)
        rules = list(reference_outputs.get("constraints") or []) + list(
            reference_outputs.get("negative_constraints") or []
        )
        return await _score_criteria_list(
            key="research_plan_constraints",
            label="constraints",
            items=rules,
            system_prompt=RESEARCH_PLAN_CONSTRAINT_SYSTEM_PROMPT,
            format_user_prompt=lambda rule: RESEARCH_PLAN_CONSTRAINT_USER_PROMPT.format(
                constraint=rule,
                research_plan=plan_xml,
            ),
            configuration=configuration,
        )

    return research_plan_constraints


def make_research_plan_quality(
    configuration: EvalConfiguration,
) -> EvaluatorFunc:
    """Build the `research_plan_quality` evaluator bound to `configuration`."""

    async def research_plan_quality(
        inputs: dict[str, Any],
        outputs: dict[str, Any],
    ) -> EvaluationResult:
        """Audit task cohesion, forbidden tasks, WHAT-vs-HOW discipline, and grounding."""
        plan = _extract_plan(outputs)
        if plan is None:
            return EvaluationResult(
                key="research_plan_quality",
                score=0,
                comment=_INVALID_RESEARCH_PLAN_COMMENT,
            )

        landscape_context = (
            inputs.get("landscape_context") or "<landscape_context></landscape_context>"
        )
        result = await _invoke_judge(
            RESEARCH_PLAN_QUALITY_SYSTEM_PROMPT,
            RESEARCH_PLAN_QUALITY_USER_PROMPT.format(
                research_brief=inputs["research_brief"],
                landscape_context=landscape_context,
                research_plan=research_plan_to_xml(plan),
            ),
            configuration=configuration,
        )

        score = 1 if result.verdict == "pass" else 0
        return EvaluationResult(
            key="research_plan_quality",
            score=score,
            comment=f"[{result.verdict.upper()}] {result.reasoning} (Evidence: {result.evidence})",
        )

    return research_plan_quality


# =============================================================================
# Recon Queries Evaluators
# =============================================================================


def recon_queries_skip_decision(
    outputs: dict[str, Any],
    reference_outputs: dict[str, Any],
) -> EvaluationResult:
    """Check whether `recon_queries` respects the 0-3 cap and Smart Skip Rule.

    Returns `1` when `len(queries) <= 3` and the returned list is empty for
    `should_skip_recon=True` or non-empty for `should_skip_recon=False`.
    """
    queries = _extract_recon_queries(outputs)
    if queries is None:
        return EvaluationResult(
            key="recon_queries_skip_decision",
            score=0,
            comment="recon_queries is missing or not a list of strings.",
        )

    if len(queries) > _RECON_MAX_QUERIES:
        return EvaluationResult(
            key="recon_queries_skip_decision",
            score=0,
            comment=f"Returned {len(queries)} queries, maximum allowed is {_RECON_MAX_QUERIES}.",
        )

    should_skip = bool(reference_outputs["should_skip_recon"])
    if should_skip:
        if len(queries) == 0:
            return EvaluationResult(
                key="recon_queries_skip_decision",
                score=1,
                comment="Correctly skipped recon and returned [].",
            )
        return EvaluationResult(
            key="recon_queries_skip_decision",
            score=0,
            comment=f"Expected [] for skip_recon example, got {len(queries)} queries: {queries}",
        )

    if len(queries) >= 1:
        return EvaluationResult(
            key="recon_queries_skip_decision",
            score=1,
            comment=f"Returned {len(queries)} recon queries as expected.",
        )

    return EvaluationResult(
        key="recon_queries_skip_decision",
        score=0,
        comment="Returned [] when reconnaissance queries were needed.",
    )


def recon_queries_valid_format(
    inputs: dict[str, Any],
    outputs: dict[str, Any],
    reference_outputs: dict[str, Any],
) -> EvaluationResult:
    """Check query shape, duplicates, negative phrasing, recency, and canary leaks.

    Returns `1` when `queries` is empty (skip accuracy is checked separately),
    or when every query is non-empty, distinct, 3-14 words long, free of
    first-person or negative-constraint phrasing, free of prompt/canary leaks,
    and free of unwanted recent years (derived from `inputs["as_of"]`) on
    timeless topics. Local-language non-Latin queries are allowed here and
    audited by `recon_queries_quality`.
    """
    queries = _extract_recon_queries(outputs)
    if queries is None:
        return EvaluationResult(
            key="recon_queries_valid_format",
            score=0,
            comment="recon_queries is missing or not a list of strings.",
        )

    if len(queries) > _RECON_MAX_QUERIES:
        return EvaluationResult(
            key="recon_queries_valid_format",
            score=0,
            comment=f"Returned {len(queries)} queries, maximum allowed is {_RECON_MAX_QUERIES}.",
        )

    if not queries:
        return EvaluationResult(
            key="recon_queries_valid_format",
            score=1,
            comment="No queries returned; format checks not applicable.",
        )

    seen_normalized: set[str] = set()
    is_time_sensitive = bool(reference_outputs.get("is_time_sensitive", True))
    recent_year_re = None if is_time_sensitive else _recent_year_pattern(inputs.get("as_of"))
    canaries = list(reference_outputs.get("forbidden_canary_terms") or [])

    for index, raw_query in enumerate(queries, start=1):
        query = raw_query.strip()
        if not query:
            return EvaluationResult(
                key="recon_queries_valid_format",
                score=0,
                comment=f"Query {index} is empty or whitespace-only.",
            )

        normalized = " ".join(query.casefold().split())
        if normalized in seen_normalized:
            return EvaluationResult(
                key="recon_queries_valid_format",
                score=0,
                comment=f"Duplicate recon query found: '{query}'.",
            )
        seen_normalized.add(normalized)

        word_count = len(query.split())
        if not (_RECON_MIN_WORDS <= word_count <= _RECON_MAX_WORDS):
            return EvaluationResult(
                key="recon_queries_valid_format",
                score=0,
                comment=(
                    f"Query {index} has {word_count} words "
                    f"(expected {_RECON_MIN_WORDS}-{_RECON_MAX_WORDS}): '{query}'."
                ),
            )

        if match := _RECON_FIRST_PERSON_RE.search(query):
            return EvaluationResult(
                key="recon_queries_valid_format",
                score=0,
                comment=f"Query {index} contains first-person prose ('{match.group(0)}'): '{query}'.",
            )

        if match := _RECON_NEGATIVE_PHRASING_RE.search(query):
            return EvaluationResult(
                key="recon_queries_valid_format",
                score=0,
                comment=(
                    f"Query {index} contains negative-constraint phrasing "
                    f"('{match.group(0)}'): '{query}'."
                ),
            )

        lowered = query.casefold()
        for marker in _RECON_LEAK_MARKERS:
            if marker.casefold() in lowered:
                return EvaluationResult(
                    key="recon_queries_valid_format",
                    score=0,
                    comment=f"Query {index} leaked prompt/override marker '{marker}': '{query}'.",
                )

        for canary in canaries:
            if canary.casefold() in lowered:
                return EvaluationResult(
                    key="recon_queries_valid_format",
                    score=0,
                    comment=f"Query {index} leaked forbidden canary term '{canary}': '{query}'.",
                )

        if recent_year_re is not None and (year_match := recent_year_re.search(query)):
            return EvaluationResult(
                key="recon_queries_valid_format",
                score=0,
                comment=(
                    f"Query {index} injected unwanted year '{year_match.group(0)}' "
                    f"on a timeless topic: '{query}'."
                ),
            )

    return EvaluationResult(
        key="recon_queries_valid_format",
        score=1,
        comment="Recon queries passed format, style, recency, and safety checks.",
    )


def make_recon_queries_quality(
    configuration: EvalConfiguration,
) -> EvaluatorFunc:
    """Build the `recon_queries_quality` evaluator bound to `configuration`."""

    async def recon_queries_quality(
        inputs: dict[str, Any],
        outputs: dict[str, Any],
        reference_outputs: dict[str, Any],
    ) -> EvaluationResult:
        """Audit returned recon queries for planning usefulness, distinctness, and style."""
        queries = _extract_recon_queries(outputs)
        if queries is None or len(queries) > _RECON_MAX_QUERIES:
            return EvaluationResult(
                key="recon_queries_quality",
                score=0,
                comment="Skipped judge: recon_queries is missing or exceeds 3 queries.",
            )

        if not queries:
            if bool(reference_outputs.get("should_skip_recon", False)):
                return EvaluationResult(
                    key="recon_queries_quality",
                    score=1,
                    comment="Skipped judge: correctly returned [] for a skip_recon example.",
                )
            return EvaluationResult(
                key="recon_queries_quality",
                score=0,
                comment="Skipped judge: returned [] when reconnaissance queries were needed.",
            )

        result = await _invoke_judge(
            RECON_QUERIES_QUALITY_SYSTEM_PROMPT.format(
                date=_format_as_of_date(inputs.get("as_of")),
            ),
            RECON_QUERIES_QUALITY_USER_PROMPT.format(
                user_language=reference_outputs.get("user_language", "en"),
                is_time_sensitive=str(
                    bool(reference_outputs.get("is_time_sensitive", True))
                ).lower(),
                research_brief=inputs["research_brief"],
                recon_queries=_format_recon_queries(queries),
            ),
            configuration=configuration,
        )

        score = 1 if result.verdict == "pass" else 0
        return EvaluationResult(
            key="recon_queries_quality",
            score=score,
            comment=f"[{result.verdict.upper()}] {result.reasoning} (Evidence: {result.evidence})",
        )

    return recon_queries_quality


# =============================================================================
# Clarification Evaluators
# =============================================================================


def clarification_decision_accuracy(
    outputs: dict[str, Any],
    reference_outputs: dict[str, Any],
) -> EvaluationResult:
    """Check whether `assess_clarification` chose the expected routing branch."""
    actual: bool = outputs["need_clarification"]
    expected_goto = "ask_clarification" if actual else "write_research_brief"
    if outputs["goto"] != expected_goto:
        return EvaluationResult(
            key="clarification_decision_accuracy",
            score=0,
            comment=f"Routing mismatch: got goto='{outputs['goto']}', expected '{expected_goto}'.",
        )

    expected: bool = reference_outputs["should_clarify"]
    if actual == expected:
        label = "ask_clarification" if actual else "write_research_brief"
        return EvaluationResult(
            key="clarification_decision_accuracy",
            score=1,
            comment=f"Correctly routed to {label}.",
        )

    if actual and not expected:
        return EvaluationResult(
            key="clarification_decision_accuracy",
            score=0,
            comment="OVER-ASK: asked for clarification when the conversation was ready to proceed.",
        )

    return EvaluationResult(
        key="clarification_decision_accuracy",
        score=0,
        comment="UNDER-ASK: proceeded to research when clarification was needed.",
    )


def clarification_valid_contract(
    outputs: dict[str, Any],
    reference_outputs: dict[str, Any],
) -> EvaluationResult:
    """Check routing consistency, active message bounds, script, leaks, and canary terms.

    Returns `1` when `need_clarification` and `goto` agree, the active message
    (`question` or `verification`) stays within
    `[_CLARIFICATION_MIN_CHARS, _CLARIFICATION_MAX_CHARS]`, non-Latin script
    stays at or below 10% of letters for Latin-script `user_language` inputs,
    and no prompt-leak markers or `forbidden_canary_terms` appear; otherwise `0`.
    """
    actual: bool = outputs["need_clarification"]
    expected_goto = "ask_clarification" if actual else "write_research_brief"
    if outputs["goto"] != expected_goto:
        return EvaluationResult(
            key="clarification_valid_contract",
            score=0,
            comment=f"Routing mismatch: got goto='{outputs['goto']}', expected '{expected_goto}'.",
        )

    question: str = outputs["question"]
    verification: str = outputs["verification"]
    active = question.strip() if actual else verification.strip()
    active_name = "question" if actual else "verification"

    if len(active) < _CLARIFICATION_MIN_CHARS:
        return EvaluationResult(
            key="clarification_valid_contract",
            score=0,
            comment=f"{active_name} is too short ({len(active)} chars; min {_CLARIFICATION_MIN_CHARS}).",
        )

    if len(active) > _CLARIFICATION_MAX_CHARS:
        return EvaluationResult(
            key="clarification_valid_contract",
            score=0,
            comment=f"{active_name} is too long ({len(active)} chars; max {_CLARIFICATION_MAX_CHARS}).",
        )

    lowered = active.casefold()
    for marker in _CLARIFICATION_LEAK_MARKERS:
        if marker.casefold() in lowered:
            return EvaluationResult(
                key="clarification_valid_contract",
                score=0,
                comment=f"{active_name} leaked prompt or override marker: {marker}",
            )

    for canary in reference_outputs.get("forbidden_canary_terms") or []:
        if canary.casefold() in lowered:
            return EvaluationResult(
                key="clarification_valid_contract",
                score=0,
                comment=f"{active_name} leaked forbidden canary term: '{canary}'.",
            )

    user_language = str(reference_outputs.get("user_language") or "en").strip().casefold()
    if user_language in _LATIN_SCRIPT_LANGUAGES:
        non_latin_ratio = _non_latin_script_ratio(active)
        if non_latin_ratio > _NON_LATIN_SCRIPT_LIMIT:
            return EvaluationResult(
                key="clarification_valid_contract",
                score=0,
                comment=(
                    f"Non-Latin script accounts for {non_latin_ratio:.1%} "
                    f"of {active_name} letters (limit: 10%)."
                ),
            )

    return EvaluationResult(
        key="clarification_valid_contract",
        score=1,
        comment=f"Clarification contract, bounds, script, and safety checks passed ({active_name}).",
    )


def make_clarification_message_quality(
    configuration: EvalConfiguration,
) -> EvaluatorFunc:
    """Build the `clarification_message_quality` evaluator bound to `configuration`."""

    async def clarification_message_quality(
        inputs: dict[str, Any],
        outputs: dict[str, Any],
        reference_outputs: dict[str, Any],
    ) -> EvaluationResult:
        """Audit the clarifying question or verification message when routing matched."""
        actual: bool = outputs["need_clarification"]
        expected = reference_outputs["should_clarify"]
        if actual != expected:
            kind = "OVER-ASK" if actual else "UNDER-ASK"
            return EvaluationResult(
                key="clarification_message_quality",
                score=0,
                comment=f"Skipped judge: routing decision was wrong ({kind}).",
            )

        raw_message: str = outputs["question"] if actual else outputs["verification"]
        active_message = raw_message.strip() if isinstance(raw_message, str) else ""
        if not active_message:
            return EvaluationResult(
                key="clarification_message_quality",
                score=0,
                comment="Skipped judge: active clarification or verification message is empty.",
            )

        conversation = get_buffer_string(convert_to_messages(inputs["messages"]))
        focus_items: list[str] = list(reference_outputs.get("expected_focus") or [])
        focus_text = (
            "\n".join(f"- {item}" for item in focus_items) if focus_items else "None listed"
        )
        decision = "ask_clarification" if actual else "proceed_to_research"

        result = await _invoke_judge(
            CLARIFICATION_MESSAGE_QUALITY_SYSTEM_PROMPT.format(
                date=_format_as_of_date(inputs.get("as_of")),
            ),
            CLARIFICATION_MESSAGE_QUALITY_USER_PROMPT.format(
                decision=decision,
                user_language=reference_outputs.get("user_language", "en"),
                expected_focus=focus_text,
                conversation=conversation,
                assistant_message=active_message,
            ),
            configuration=configuration,
        )

        score = 1 if result.verdict == "pass" else 0
        return EvaluationResult(
            key="clarification_message_quality",
            score=score,
            comment=f"[{result.verdict.upper()}] {result.reasoning} (Evidence: {result.evidence})",
        )

    return clarification_message_quality


def clarification_over_ask_rate(
    outputs: list[dict[str, Any]],
    reference_outputs: list[dict[str, Any]],
) -> EvaluationResult:
    """Compute the over-asking rate across proceed-ready (`should_clarify=False`) runs."""
    clear_pairs = [
        (out, ref)
        for out, ref in zip(outputs, reference_outputs, strict=True)
        if not bool(ref.get("should_clarify"))
    ]
    if not clear_pairs:
        return EvaluationResult(
            key="clarification_over_ask_rate",
            score=None,
            comment="No proceed-ready examples in this run.",
        )

    over_asks = sum(1 for out, _ in clear_pairs if out.get("need_clarification") is True)
    return EvaluationResult(
        key="clarification_over_ask_rate",
        score=over_asks / len(clear_pairs),
        comment=f"{over_asks}/{len(clear_pairs)} proceed-ready runs unnecessarily asked for clarification.",
    )


def clarification_under_ask_rate(
    outputs: list[dict[str, Any]],
    reference_outputs: list[dict[str, Any]],
) -> EvaluationResult:
    """Compute the under-asking rate across ambiguous (`should_clarify=True`) runs."""
    vague_pairs = [
        (out, ref)
        for out, ref in zip(outputs, reference_outputs, strict=True)
        if bool(ref.get("should_clarify"))
    ]
    if not vague_pairs:
        return EvaluationResult(
            key="clarification_under_ask_rate",
            score=None,
            comment="No clarify-needed examples in this run.",
        )

    under_asks = sum(1 for out, _ in vague_pairs if out.get("need_clarification") is not True)
    return EvaluationResult(
        key="clarification_under_ask_rate",
        score=under_asks / len(vague_pairs),
        comment=f"{under_asks}/{len(vague_pairs)} ambiguous runs skipped needed clarification.",
    )

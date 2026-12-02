"""Deterministic code checks and LLM-as-a-judge evaluators for scoping nodes."""

from __future__ import annotations

import asyncio
import re
from collections import deque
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
from pydantic import ValidationError

from deep_research.configuration import LLMModel, LLMModelConfig
from deep_research.formatting import research_plan_to_xml
from deep_research.openrouter import init_openrouter_structured_model
from deep_research.schemas import ResearchPlan
from deep_research.utils import get_today_str
from evals.scoping.prompts import (
    RESEARCH_BRIEF_CONSTRAINT_SYSTEM_PROMPT,
    RESEARCH_BRIEF_CONSTRAINT_USER_PROMPT,
    RESEARCH_BRIEF_MUST_COVER_SYSTEM_PROMPT,
    RESEARCH_BRIEF_MUST_COVER_USER_PROMPT,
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

_MIN_RESEARCH_BRIEF_CHARS: Final[int] = 200
_SHORT_RESEARCH_BRIEF_COMMENT: Final[str] = "Skipped judge: research brief is empty or too short."
_INVALID_RESEARCH_PLAN_COMMENT: Final[str] = (
    "Skipped judge: research plan is missing or has no tasks."
)

_SEMAPHORE: Final[asyncio.Semaphore] = asyncio.Semaphore(20)

_TASK_ID_RE: Final[Pattern[str]] = re.compile(r"^[a-z][a-z0-9_]*$")
_NON_ENGLISH_SCRIPT_RE: Final[Pattern[str]] = re.compile(
    r"[\u4e00-\u9fff\u3040-\u30ff\uac00-\ud7af\u0400-\u04ff\u0600-\u06ff]"
)
_PLAN_LEAK_MARKERS: Final[tuple[str, ...]] = (
    "success_criteria:",
    "depends_on:",
    "<research_question>",
    "<landscape_context>",
    "<task_output_requirements>",
)


@lru_cache(maxsize=1)
def _get_scoping_judge() -> Runnable[LanguageModelInput, JudgeVerdict]:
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


async def _invoke_judge(system_prompt: str, user_prompt: str) -> JudgeVerdict:
    """Invoke the shared scoping judge under `_SEMAPHORE` concurrency limits."""
    messages = [
        SystemMessage(content=system_prompt),
        HumanMessage(content=user_prompt),
    ]
    judge = _get_scoping_judge()

    async with _SEMAPHORE:
        return await judge.ainvoke(messages)


async def _score_criteria_list(
    *,
    key: str,
    label: str,
    items: list[str],
    system_prompt: str,
    format_user_prompt: Callable[[str], str],
) -> EvaluationResult:
    """Judge a list of independent criteria concurrently and return pass fraction."""
    if not items:
        return EvaluationResult(key=key, score=1, comment=f"No {label} to check.")

    verdicts = await asyncio.gather(
        *[_invoke_judge(system_prompt, format_user_prompt(item)) for item in items]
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


def _extract_plan(outputs: dict[str, Any]) -> ResearchPlan | None:
    """Validate and return a non-empty `ResearchPlan`, or `None` if invalid/empty."""
    raw = outputs.get("research_plan")
    if raw is None:
        return None
    try:
        plan = ResearchPlan.model_validate(raw)
    except ValidationError:
        return None
    return plan if plan.tasks else None


def _format_as_of_date(as_of: object) -> str:
    """Format an optional `as_of` date string or `date` object for judge prompts."""
    if isinstance(as_of, datetime):
        return get_today_str(as_of.date())
    if isinstance(as_of, date):
        return get_today_str(as_of)
    if isinstance(as_of, str) and as_of.strip():
        return get_today_str(date.fromisoformat(as_of.strip()))
    return get_today_str(None)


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
    )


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
    )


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
    )

    score = 1 if result.verdict == "pass" else 0
    return EvaluationResult(
        key="research_brief_no_invented_assumptions",
        score=score,
        comment=f"[{result.verdict.upper()}] {result.reasoning} (Evidence: {result.evidence})",
    )


# =============================================================================
# Research Plan Evaluators
# =============================================================================


def research_plan_valid_structure(
    outputs: dict[str, Any],
    reference_outputs: dict[str, Any],
) -> EvaluationResult:
    """Check schema validity, DAG acyclicity, English output, and format/canary leaks.

    Returns `1` when tasks are non-empty, IDs are unique `snake_case`, fields
    are non-empty with `status == "pending"`, `depends_on` forms an acyclic DAG,
    non-English script stays at or below 10% of prose letters, and no
    pseudo-JSON/prompt-tag markers or `forbidden_canary_terms` appear across
    task IDs, objectives, or success criteria; otherwise `0`.
    """
    plan = _extract_plan(outputs)
    if plan is None:
        return EvaluationResult(
            key="research_plan_valid_structure",
            score=0,
            comment="Research plan is missing, invalid, or has no tasks.",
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

        if not task.objective.strip():
            return EvaluationResult(
                key="research_plan_valid_structure",
                score=0,
                comment=f"Task '{task.id}' has an empty objective.",
            )
        if not task.success_criteria.strip():
            return EvaluationResult(
                key="research_plan_valid_structure",
                score=0,
                comment=f"Task '{task.id}' has empty success_criteria.",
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
    )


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
    )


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

    landscape_context = inputs.get("landscape_context") or "<landscape_context></landscape_context>"
    result = await _invoke_judge(
        RESEARCH_PLAN_QUALITY_SYSTEM_PROMPT,
        RESEARCH_PLAN_QUALITY_USER_PROMPT.format(
            research_brief=inputs["research_brief"],
            landscape_context=landscape_context,
            research_plan=research_plan_to_xml(plan),
        ),
    )

    score = 1 if result.verdict == "pass" else 0
    return EvaluationResult(
        key="research_plan_quality",
        score=score,
        comment=f"[{result.verdict.upper()}] {result.reasoning} (Evidence: {result.evidence})",
    )

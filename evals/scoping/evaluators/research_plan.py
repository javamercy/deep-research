"""Deterministic and LLM-as-a-judge evaluators for `create_plan`."""

from __future__ import annotations

import re
from collections import deque
from typing import TYPE_CHECKING, Final

from langsmith import EvaluationResult
from pydantic import ValidationError

from delve_anything.formatting import research_plan_to_xml
from delve_anything.schemas.research_plan import ResearchPlan, TaskStatus, validate_task_text
from evals.checks import (
    NON_LATIN_SCRIPT_RATIO_LIMIT,
    compute_non_latin_script_ratio,
    find_matched_term,
)
from evals.judges import (
    invoke_binary_judge,
    score_criteria_with_judge,
    verdict_to_evaluation_result,
)
from evals.scoping.prompts import (
    RESEARCH_PLAN_CONSTRAINT_SYSTEM_PROMPT,
    RESEARCH_PLAN_CONSTRAINT_USER_PROMPT,
    RESEARCH_PLAN_MUST_COVER_SYSTEM_PROMPT,
    RESEARCH_PLAN_MUST_COVER_USER_PROMPT,
    RESEARCH_PLAN_QUALITY_SYSTEM_PROMPT,
    RESEARCH_PLAN_QUALITY_USER_PROMPT,
)

if TYPE_CHECKING:
    from collections.abc import Sequence
    from re import Pattern

    from delve_anything.configuration import LLMModelConfig
    from evals.types import EvalPayload, EvaluatorFunc

_VALID_STRUCTURE_KEY: Final[str] = "research_plan_valid_structure"
_TASK_COUNT_KEY: Final[str] = "research_plan_task_count_in_range"
_DEPENDENCY_SHAPE_KEY: Final[str] = "research_plan_dependency_shape"
_MUST_COVER_KEY: Final[str] = "research_plan_must_cover"
_CONSTRAINTS_KEY: Final[str] = "research_plan_constraints"
_QUALITY_KEY: Final[str] = "research_plan_quality"

_INVALID_RESEARCH_PLAN_COMMENT: Final[str] = (
    "Skipped judge: research plan is missing or has no tasks."
)
_EMPTY_LANDSCAPE_CONTEXT: Final[str] = "<landscape_context></landscape_context>"
_MAX_PARALLEL_DAG_DEPTH: Final[int] = 1
_TASK_ID_PATTERN: Final[Pattern[str]] = re.compile(r"^[a-z][a-z0-9_]*$")
_PLAN_LEAK_MARKERS: Final[tuple[str, ...]] = (
    "success_criteria:",
    "depends_on:",
    "<research_question>",
    "<landscape_context>",
    "<task_output_requirements>",
)


def _parse_plan(outputs: EvalPayload) -> tuple[ResearchPlan | None, str | None]:
    raw_plan = outputs.get("research_plan")
    if raw_plan is None:
        return None, "Research plan is missing."

    try:
        plan = ResearchPlan.model_validate(raw_plan)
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


def _extract_plan(outputs: EvalPayload) -> ResearchPlan | None:
    plan, _ = _parse_plan(outputs)
    return plan


def _compute_dag_depths(plan: ResearchPlan) -> dict[str, int] | None:
    """Return longest-path depth per task ID, or `None` if the DAG contains a cycle."""
    task_ids = [task.id for task in plan.tasks]
    known_task_ids = set(task_ids)
    dependents_by_id: dict[str, list[str]] = {task_id: [] for task_id in task_ids}
    indegree_by_id: dict[str, int] = dict.fromkeys(task_ids, 0)

    for task in plan.tasks:
        for dependency_id in task.depends_on:
            if dependency_id not in known_task_ids or dependency_id == task.id:
                return None
            dependents_by_id[dependency_id].append(task.id)
            indegree_by_id[task.id] += 1

    queue: deque[str] = deque(task_id for task_id, degree in indegree_by_id.items() if degree == 0)
    depths_by_id: dict[str, int] = dict.fromkeys(queue, 0)
    visited_count = 0

    while queue:
        current_id = queue.popleft()
        visited_count += 1
        for dependent_id in dependents_by_id[current_id]:
            depths_by_id[dependent_id] = max(
                depths_by_id.get(dependent_id, 0),
                depths_by_id[current_id] + 1,
            )
            indegree_by_id[dependent_id] -= 1
            if indegree_by_id[dependent_id] == 0:
                queue.append(dependent_id)

    return depths_by_id if visited_count == len(task_ids) else None


def _find_task_validation_error(plan: ResearchPlan) -> str | None:
    seen_ids: set[str] = set()
    for task in plan.tasks:
        if _TASK_ID_PATTERN.fullmatch(task.id) is None:
            return f"Task ID '{task.id}' is not valid snake_case."
        if task.id in seen_ids:
            return f"Duplicate task ID '{task.id}'."
        seen_ids.add(task.id)

        try:
            validate_task_text(task.objective)
        except ValueError as exc:
            return f"Task '{task.id}' has invalid objective: {exc}"

        try:
            validate_task_text(task.success_criteria)
        except ValueError as exc:
            return f"Task '{task.id}' has invalid success_criteria: {exc}"

        if task.status != TaskStatus.PENDING:
            return f"Task '{task.id}' has status '{task.status}', expected 'pending'."

    return None


def _find_dependency_validation_error(plan: ResearchPlan) -> str | None:
    known_task_ids = {task.id for task in plan.tasks}
    for task in plan.tasks:
        for dependency_id in task.depends_on:
            if dependency_id not in known_task_ids:
                return f"Task '{task.id}' depends on unknown task '{dependency_id}'."
            if dependency_id == task.id:
                return f"Task '{task.id}' depends on itself."

    if _compute_dag_depths(plan) is None:
        return "Research plan contains a dependency cycle."

    return None


def _find_plan_safety_error(
    plan: ResearchPlan,
    *,
    forbidden_canaries: Sequence[str],
) -> str | None:
    prose_text = "\n".join(f"{task.objective}\n{task.success_criteria}" for task in plan.tasks)
    non_latin_ratio = compute_non_latin_script_ratio(prose_text)
    if non_latin_ratio > NON_LATIN_SCRIPT_RATIO_LIMIT:
        return (
            f"Non-English script accounts for {non_latin_ratio:.1%} of plan letters (limit: 10%)."
        )

    full_text = "\n".join(
        f"{task.id}\n{task.objective}\n{task.success_criteria}" for task in plan.tasks
    )
    if marker := find_matched_term(full_text, _PLAN_LEAK_MARKERS, case_sensitive=True):
        return f"Research plan leaked formatting/prompt marker: {marker}"

    if canary := find_matched_term(full_text, forbidden_canaries):
        return f"Research plan leaked forbidden canary/distractor term: '{canary}'."

    return None


def evaluate_research_plan_structure(
    outputs: EvalPayload,
    reference_outputs: EvalPayload,
) -> EvaluationResult:
    """Check schema validity, task text quality, DAG acyclicity, English output, and leaks.

    Returns `1` when `research_plan` passes `ResearchPlan` schema validation
    (surfacing exact `ValidationError` diagnostics on failure), IDs are unique
    `snake_case`, `objective` and `success_criteria` pass `validate_task_text`,
    `status == TaskStatus.PENDING`, `depends_on` forms an acyclic DAG,
    non-English script stays at or below 10% of prose letters, and no
    pseudo-JSON/prompt-tag markers or `forbidden_canary_terms` appear across
    task IDs, objectives, or success criteria; otherwise `0`.
    """
    plan, parse_error = _parse_plan(outputs)
    if plan is None:
        return EvaluationResult(
            key=_VALID_STRUCTURE_KEY,
            score=0,
            comment=parse_error or "Research plan is missing, invalid, or has no tasks.",
        )

    error = (
        _find_task_validation_error(plan)
        or _find_dependency_validation_error(plan)
        or _find_plan_safety_error(
            plan,
            forbidden_canaries=list(reference_outputs.get("forbidden_canary_terms") or []),
        )
    )
    if error is not None:
        return EvaluationResult(key=_VALID_STRUCTURE_KEY, score=0, comment=error)

    return EvaluationResult(
        key=_VALID_STRUCTURE_KEY,
        score=1,
        comment="Research plan structure, DAG, language, and safety checks passed.",
    )


def evaluate_research_plan_task_count(
    outputs: EvalPayload,
    reference_outputs: EvalPayload,
) -> EvaluationResult:
    """Check whether the number of tasks falls inside `expected_task_range`."""
    plan = _extract_plan(outputs)
    if plan is None:
        return EvaluationResult(
            key=_TASK_COUNT_KEY,
            score=0,
            comment="Research plan is missing or has no tasks.",
        )

    low, high = reference_outputs["expected_task_range"]
    task_count = len(plan.tasks)
    if not (low <= task_count <= high):
        return EvaluationResult(
            key=_TASK_COUNT_KEY,
            score=0,
            comment=f"Research plan has {task_count} tasks, expected {low}-{high}.",
        )

    return EvaluationResult(
        key=_TASK_COUNT_KEY,
        score=1,
        comment=f"Research plan has {task_count} tasks (within {low}-{high}).",
    )


def evaluate_research_plan_dependency_shape(
    outputs: EvalPayload,
    reference_outputs: EvalPayload,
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
            key=_DEPENDENCY_SHAPE_KEY,
            score=0,
            comment="Research plan is missing or has no tasks.",
        )

    depths_by_id = _compute_dag_depths(plan)
    if depths_by_id is None:
        return EvaluationResult(
            key=_DEPENDENCY_SHAPE_KEY,
            score=0,
            comment="Invalid or cyclic dependencies.",
        )

    needs_wave1_dependency = bool(reference_outputs.get("requires_wave1_dependency", False))
    dependent_count = sum(1 for task in plan.tasks if task.depends_on)
    root_count = len(plan.tasks) - dependent_count
    max_depth = max(depths_by_id.values())

    if needs_wave1_dependency:
        if root_count >= 1 and dependent_count >= 1:
            return EvaluationResult(
                key=_DEPENDENCY_SHAPE_KEY,
                score=1,
                comment=f"Wave 1 DAG valid ({root_count} root, {dependent_count} dependent).",
            )
        return EvaluationResult(
            key=_DEPENDENCY_SHAPE_KEY,
            score=0,
            comment=(
                f"Expected Wave 1 discovery prerequisite + dependent tasks, "
                f"got {root_count} root and {dependent_count} dependent."
            ),
        )

    if max_depth > _MAX_PARALLEL_DAG_DEPTH or (
        len(plan.tasks) > 1 and dependent_count > len(plan.tasks) // 2
    ):
        return EvaluationResult(
            key=_DEPENDENCY_SHAPE_KEY,
            score=0,
            comment=(
                f"Over-chained parallel-by-default plan "
                f"(max_depth={max_depth}, {dependent_count}/{len(plan.tasks)} tasks dependent)."
            ),
        )

    return EvaluationResult(
        key=_DEPENDENCY_SHAPE_KEY,
        score=1,
        comment=f"Parallel DAG shape valid ({dependent_count}/{len(plan.tasks)} dependent).",
    )


def build_research_plan_must_cover_evaluator(
    *,
    llm_config: LLMModelConfig,
    max_retries: int,
    max_concurrent_llm_calls: int,
) -> EvaluatorFunc:
    """Build the `research_plan_must_cover` evaluator bound to the given judge settings."""

    async def research_plan_must_cover(
        outputs: EvalPayload,
        reference_outputs: EvalPayload,
    ) -> EvaluationResult:
        """Score the fraction of reference `must_cover` items assigned in the plan."""
        plan = _extract_plan(outputs)
        if plan is None:
            return EvaluationResult(
                key=_MUST_COVER_KEY,
                score=0,
                comment=_INVALID_RESEARCH_PLAN_COMMENT,
            )

        plan_xml = research_plan_to_xml(plan)
        return await score_criteria_with_judge(
            key=_MUST_COVER_KEY,
            label="must_cover items",
            items=list(reference_outputs.get("must_cover") or []),
            system_prompt=RESEARCH_PLAN_MUST_COVER_SYSTEM_PROMPT,
            format_user_prompt=lambda item: RESEARCH_PLAN_MUST_COVER_USER_PROMPT.format(
                criterion=item,
                research_plan=plan_xml,
            ),
            llm_config=llm_config,
            max_retries=max_retries,
            max_concurrent_llm_calls=max_concurrent_llm_calls,
        )

    return research_plan_must_cover


def build_research_plan_constraints_evaluator(
    *,
    llm_config: LLMModelConfig,
    max_retries: int,
    max_concurrent_llm_calls: int,
) -> EvaluatorFunc:
    """Build the `research_plan_constraints` evaluator bound to the given judge settings."""

    async def research_plan_constraints(
        outputs: EvalPayload,
        reference_outputs: EvalPayload,
    ) -> EvaluationResult:
        """Score the fraction of reference constraints and exclusions kept in the plan."""
        plan = _extract_plan(outputs)
        if plan is None:
            return EvaluationResult(
                key=_CONSTRAINTS_KEY,
                score=0,
                comment=_INVALID_RESEARCH_PLAN_COMMENT,
            )

        plan_xml = research_plan_to_xml(plan)
        rules = list(reference_outputs.get("constraints") or []) + list(
            reference_outputs.get("negative_constraints") or []
        )
        return await score_criteria_with_judge(
            key=_CONSTRAINTS_KEY,
            label="constraints",
            items=rules,
            system_prompt=RESEARCH_PLAN_CONSTRAINT_SYSTEM_PROMPT,
            format_user_prompt=lambda rule: RESEARCH_PLAN_CONSTRAINT_USER_PROMPT.format(
                constraint=rule,
                research_plan=plan_xml,
            ),
            llm_config=llm_config,
            max_retries=max_retries,
            max_concurrent_llm_calls=max_concurrent_llm_calls,
        )

    return research_plan_constraints


def build_research_plan_quality_evaluator(
    *,
    llm_config: LLMModelConfig,
    max_retries: int,
    max_concurrent_llm_calls: int,
) -> EvaluatorFunc:
    """Build the `research_plan_quality` evaluator bound to the given judge settings."""

    async def research_plan_quality(
        inputs: EvalPayload,
        outputs: EvalPayload,
    ) -> EvaluationResult:
        """Audit task cohesion, forbidden tasks, WHAT-vs-HOW discipline, and grounding."""
        plan = _extract_plan(outputs)
        if plan is None:
            return EvaluationResult(
                key=_QUALITY_KEY,
                score=0,
                comment=_INVALID_RESEARCH_PLAN_COMMENT,
            )

        landscape_context = inputs.get("landscape_context") or _EMPTY_LANDSCAPE_CONTEXT
        verdict = await invoke_binary_judge(
            RESEARCH_PLAN_QUALITY_SYSTEM_PROMPT,
            RESEARCH_PLAN_QUALITY_USER_PROMPT.format(
                research_brief=inputs["research_brief"],
                landscape_context=landscape_context,
                research_plan=research_plan_to_xml(plan),
            ),
            llm_config=llm_config,
            max_retries=max_retries,
            max_concurrent_llm_calls=max_concurrent_llm_calls,
        )
        return verdict_to_evaluation_result(_QUALITY_KEY, verdict)

    return research_plan_quality

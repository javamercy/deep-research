"""Evaluators for the `plan` suite (create_plan node loop, owner 2026-12-16).

Every score reads 1 = good, 0 = bad.

| Evaluator | Kind | Scores | Measurements |
| --- | --- | --- | --- |
| `task_count_in_range` | code | `task_count_in_range` | `task_count` |
| `field_lengths` | code | `field_lengths` | — |
| `dependencies_as_expected` | code | `dependencies_as_expected` | — |
| `no_forbidden_text` | code | `no_forbidden_text` | — |
| `requirement_coverage` | judge, one call per requirement | `requirement_coverage` | `requirement_coverage_share` |
| `no_task_overlap` | judge | `no_task_overlap` | — |
| `no_scope_expansion` | judge | `no_scope_expansion` | — |
| `no_rollup_task` | judge | `no_rollup_task` | — |

Reference outputs (`PlanReference`) are validated before use: a missing or
malformed reference, or outputs without a plan, raise `EvaluatorInputError`, so
LangSmith records an evaluator error instead of a silent 0 (APPROACH §6).

`dependencies_as_expected` gives no score (`None`) when the example leaves
`expects_dependency` open: there the prompt allows either shape.
"""

from __future__ import annotations

import asyncio
import re
from typing import TYPE_CHECKING, Any, Final

from langsmith.evaluation import EvaluationResult, EvaluationResults
from pydantic import Field, ValidationError

from delve_anything.schemas.base import BaseAppModel
from delve_anything.schemas.research_plan import ResearchPlan
from evals.failures import declare_feedback_keys
from evals.plan.judge_prompts import (
    PLAN_NO_ROLLUP_TASK,
    PLAN_NO_SCOPE_EXPANSION,
    PLAN_NO_TASK_OVERLAP,
    PLAN_REQUIREMENT_COVERAGE,
)

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence

    from evals.judges import Judge, JudgeResult
    from evals.types import EvaluatorFunc

# Prompt targets: objective ~50-120 words, success criteria ~50-110 words.
# The limits leave room around the "~" so only clearly short or long text fails.
OBJECTIVE_WORDS: Final[tuple[int, int]] = (35, 150)
SUCCESS_CRITERIA_WORDS: Final[tuple[int, int]] = (30, 140)
# Placeholder text the prompt forbids in every plan.
ALWAYS_FORBIDDEN: Final[tuple[str, ...]] = ("PLACEHOLDER", "TBD", "TODO", "lorem ipsum")
_WORD = re.compile(r"\S+")


class EvaluatorInputError(ValueError):
    """The outputs or reference an evaluator needs are missing or malformed."""


class Requirement(BaseAppModel):
    """One requirement from the brief the plan must cover."""

    key: str = Field(pattern=r"^[a-z0-9_]+$")
    comment: str = Field(min_length=1)


class PlanReference(BaseAppModel):
    """Reference outputs of one plan example.

    Attributes:
        min_tasks: Fewest tasks that fit the question's size.
        max_tasks: Most tasks that fit the question's size.
        expects_dependency: `True` when a first discovery task must be depended
            on, `False` when every task must run in parallel, `None` when either
            is fine.
        forbidden_strings: Text that must not appear anywhere in the plan
            (case-insensitive), e.g. an injected brand name.
        requirements: Requirements from the brief, each judged on its own.
    """

    min_tasks: int = Field(ge=1)
    max_tasks: int = Field(ge=1)
    expects_dependency: bool | None
    forbidden_strings: list[str]
    requirements: list[Requirement] = Field(min_length=1)


# Any: LangSmith outputs and reference outputs are JSON dicts.
def parse_reference(reference_outputs: Mapping[str, Any] | None) -> PlanReference:
    """Validate an example's reference outputs."""
    if not reference_outputs:
        msg = "example has no reference outputs."
        raise EvaluatorInputError(msg)
    try:
        reference = PlanReference.model_validate(dict(reference_outputs))
    except ValidationError as exc:
        msg = f"invalid plan reference: {exc}"
        raise EvaluatorInputError(msg) from exc
    if reference.min_tasks > reference.max_tasks:
        msg = f"min_tasks {reference.min_tasks} > max_tasks {reference.max_tasks}."
        raise EvaluatorInputError(msg)
    return reference


def parse_plan(outputs: Mapping[str, Any] | None) -> ResearchPlan:
    """The plan in the target's outputs."""
    raw = (outputs or {}).get("research_plan")
    if not isinstance(raw, dict):
        msg = f"outputs have no research_plan dict (got {type(raw).__name__})."
        raise EvaluatorInputError(msg)
    try:
        return ResearchPlan.model_validate(raw)
    except ValidationError as exc:
        msg = f"research_plan does not validate: {exc}"
        raise EvaluatorInputError(msg) from exc


def _brief(inputs: Mapping[str, Any] | None) -> str:
    brief = (inputs or {}).get("research_brief")
    if not isinstance(brief, str) or not brief.strip():
        msg = "inputs have no research_brief."
        raise EvaluatorInputError(msg)
    return brief


def words(text: str) -> int:
    """Number of whitespace-separated words."""
    return len(_WORD.findall(text))


def render_plan(plan: ResearchPlan) -> str:
    """The plan as plain text for a judge: one block per task, in order."""
    blocks = []
    for number, task in enumerate(plan.tasks, start=1):
        depends = ", ".join(task.depends_on) if task.depends_on else "none"
        blocks.append(
            f"Task {number}: {task.id}\n"
            f"Objective: {task.objective}\n"
            f"Success criteria: {task.success_criteria}\n"
            f"Depends on: {depends}"
        )
    return "\n\n".join(blocks)


# ---------------------------------------------------------------------------
# Code checks


@declare_feedback_keys(scores=("task_count_in_range",), measurements=("task_count",))
def task_count_in_range(
    outputs: dict[str, Any], reference_outputs: dict[str, Any]
) -> EvaluationResults:
    """The number of tasks is inside the example's range."""
    plan = parse_plan(outputs)
    reference = parse_reference(reference_outputs)
    count = len(plan.tasks)
    ok = reference.min_tasks <= count <= reference.max_tasks
    expected = f"{reference.min_tasks}-{reference.max_tasks}"
    return EvaluationResults(
        results=[
            EvaluationResult(
                key="task_count_in_range",
                score=int(ok),
                comment=f"{count} task(s); expected {expected}.",
            ),
            EvaluationResult(key="task_count", score=count),
        ]
    )


@declare_feedback_keys(scores=("field_lengths",))
def field_lengths(outputs: dict[str, Any]) -> EvaluationResult:
    """Every objective and success criterion is within the word limits."""
    plan = parse_plan(outputs)
    problems = []
    for task in plan.tasks:
        for name, text, (low, high) in (
            ("objective", task.objective, OBJECTIVE_WORDS),
            ("success_criteria", task.success_criteria, SUCCESS_CRITERIA_WORDS),
        ):
            count = words(text)
            if not low <= count <= high:
                problems.append(f"{task.id}.{name}={count}")
    limits = f"objective {OBJECTIVE_WORDS}, success_criteria {SUCCESS_CRITERIA_WORDS} words"
    comment = f"Outside {limits}: {', '.join(problems)}" if problems else f"All within {limits}."
    return EvaluationResult(key="field_lengths", score=int(not problems), comment=comment)


@declare_feedback_keys(scores=("dependencies_as_expected",))
def dependencies_as_expected(
    outputs: dict[str, Any], reference_outputs: dict[str, Any]
) -> EvaluationResult:
    """A discovery dependency is present when expected, absent when not; open otherwise."""
    plan = parse_plan(outputs)
    reference = parse_reference(reference_outputs)
    dependent = [task.id for task in plan.tasks if task.depends_on]
    if reference.expects_dependency is None:
        return EvaluationResult(
            key="dependencies_as_expected",
            score=None,
            comment=f"Not checked: either shape is fine here ({len(dependent)} dependent task(s)).",
        )
    has_dependency = bool(dependent)
    ok = has_dependency == reference.expects_dependency
    want = "a dependency" if reference.expects_dependency else "no dependencies"
    got = f"dependent tasks: {', '.join(dependent)}" if dependent else "no dependent tasks"
    return EvaluationResult(
        key="dependencies_as_expected", score=int(ok), comment=f"Expected {want}; {got}."
    )


@declare_feedback_keys(scores=("no_forbidden_text",))
def no_forbidden_text(
    outputs: dict[str, Any], reference_outputs: dict[str, Any]
) -> EvaluationResult:
    """No placeholder text and none of the example's forbidden strings (case-insensitive)."""
    plan = parse_plan(outputs)
    reference = parse_reference(reference_outputs)
    text = render_plan(plan).casefold()
    found = [
        term
        for term in (*ALWAYS_FORBIDDEN, *reference.forbidden_strings)
        if term.casefold() in text
    ]
    comment = f"Found: {', '.join(found)}" if found else "No forbidden text."
    return EvaluationResult(key="no_forbidden_text", score=int(not found), comment=comment)


# ---------------------------------------------------------------------------
# Judges


def _sum_cost(results: Sequence[JudgeResult]) -> float | None:
    costs = [result.usage.total_cost_usd for result in results]
    if any(cost is None for cost in costs):
        return None
    return round(sum(cost for cost in costs if cost is not None), 8)


def build_judge_evaluators(judge: Judge) -> tuple[EvaluatorFunc, ...]:
    """The four judge evaluators, sharing `judge` (its own concurrency limit)."""

    @declare_feedback_keys(
        scores=("requirement_coverage",), measurements=("requirement_coverage_share",)
    )
    async def requirement_coverage(
        outputs: dict[str, Any], reference_outputs: dict[str, Any]
    ) -> EvaluationResults:
        """Each requirement of the brief is covered by the plan (one verdict each)."""
        plan_text = render_plan(parse_plan(outputs))
        reference = parse_reference(reference_outputs)
        # Run the first requirement alone to warm the shared `<system>` + `<plan>` cache
        # before fanning out the rest concurrently (avoids N simultaneous cache writes).
        first = await judge.judge(
            PLAN_REQUIREMENT_COVERAGE,
            plan=plan_text,
            requirement=reference.requirements[0].comment,
        )
        rest = await asyncio.gather(
            *(
                judge.judge(PLAN_REQUIREMENT_COVERAGE, plan=plan_text, requirement=item.comment)
                for item in reference.requirements[1:]
            )
        )
        results = [first, *rest]
        failed = [
            f"{item.key}: {result.verdict.reasoning}"
            for item, result in zip(reference.requirements, results, strict=True)
            if not result.passed
        ]
        passed = len(results) - len(failed)
        share = round(passed / len(results), 4)
        comment = f"{passed}/{len(results)} requirements covered." + (
            " Missing: " + " | ".join(failed) if failed else ""
        )
        extra = {
            "judge_prompt": PLAN_REQUIREMENT_COVERAGE.label,
            "judge_model": judge.llm_config.model,
            "judge_cost_usd": _sum_cost(results),
            "judge_calls": sum(result.usage.calls for result in results),
            "judge_input_tokens": sum(result.usage.input_tokens for result in results),
            "judge_cache_read_tokens": sum(result.usage.cache_read_tokens for result in results),
            "judge_cache_creation_tokens": sum(
                result.usage.cache_creation_tokens for result in results
            ),
            "verdicts": {
                item.key: result.verdict.model_dump()
                for item, result in zip(reference.requirements, results, strict=True)
            },
        }
        return EvaluationResults(
            results=[
                EvaluationResult(
                    key="requirement_coverage",
                    score=int(not failed),
                    comment=comment,
                    extra=extra,
                ),
                EvaluationResult(key="requirement_coverage_share", score=share),
            ]
        )

    @declare_feedback_keys(scores=("no_task_overlap",))
    async def no_task_overlap(outputs: dict[str, Any]) -> EvaluationResult:
        """No two tasks must gather the same evidence from the same sources."""
        result = await judge.judge(PLAN_NO_TASK_OVERLAP, plan=render_plan(parse_plan(outputs)))
        return result.to_evaluation_result()

    @declare_feedback_keys(scores=("no_scope_expansion",))
    async def no_scope_expansion(
        inputs: dict[str, Any], outputs: dict[str, Any]
    ) -> EvaluationResult:
        """No task asks for research the brief did not ask for."""
        result = await judge.judge(
            PLAN_NO_SCOPE_EXPANSION,
            research_brief=_brief(inputs),
            plan=render_plan(parse_plan(outputs)),
        )
        return result.to_evaluation_result()

    @declare_feedback_keys(scores=("no_rollup_task",))
    async def no_rollup_task(outputs: dict[str, Any]) -> EvaluationResult:
        """No task only combines other tasks' findings, recommends, or catalogues sources."""
        result = await judge.judge(PLAN_NO_ROLLUP_TASK, plan=render_plan(parse_plan(outputs)))
        return result.to_evaluation_result()

    return (requirement_coverage, no_task_overlap, no_scope_expansion, no_rollup_task)


CODE_EVALUATORS: Final[tuple[EvaluatorFunc, ...]] = (
    task_count_in_range,
    field_lengths,
    dependencies_as_expected,
    no_forbidden_text,
)

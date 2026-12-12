"""Atomic plan changes, dispatch eligibility, and supervisor status deltas.

Spec: docs/architecture/CONTEXT.md, Patterns 02 and 06.
Baseline: format_plan_status docstring and the existing update diagnostics.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import pytest

from deep_research.plan_updates import (
    PlanMutationError,
    apply_plan_update,
    format_plan_status,
    promote_tasks_to_in_progress,
    validate_delegation_target,
)
from deep_research.schemas.research_plan import ResearchPlan, ResearchTask, TaskStatus
from deep_research.tools.supervisor import AddResearchTask, UpdateResearchPlan, UpdateResearchTask

if TYPE_CHECKING:
    from collections.abc import Sequence


def _build_task(
    task_id: str,
    *,
    status: TaskStatus = TaskStatus.PENDING,
    depends_on: list[str] | None = None,
) -> ResearchTask:
    return ResearchTask(
        id=task_id,
        objective="Identify the competing rail operators.",
        success_criteria="Verify each operator against a timetable.",
        depends_on=[] if depends_on is None else depends_on,
        status=status,
    )


def _build_patch(
    task_id: str,
    *,
    status: TaskStatus | None = None,
    depends_on: list[str] | None = None,
) -> UpdateResearchTask:
    return UpdateResearchTask(
        task_id=task_id,
        status=status,
        objective=None,
        success_criteria=None,
        depends_on=depends_on,
        reason="The route plan changed.",
    )


def _build_addition(task_id: str) -> AddResearchTask:
    return AddResearchTask(
        id=task_id,
        objective="Compare published fares for each route.",
        success_criteria="Verify adult single fares on weekdays.",
        reason="A price comparison is required by the brief.",
    )


def _task_statuses(tasks: Sequence[ResearchTask]) -> dict[str, TaskStatus]:
    return {task.id: task.status for task in tasks}


def test_batch_completes_prerequisite_and_dependent_together() -> None:
    plan = ResearchPlan(
        tasks=[_build_task("routes", depends_on=["operators"]), _build_task("operators")]
    )
    update = UpdateResearchPlan(
        updates=[
            _build_patch("routes", status=TaskStatus.COMPLETED),
            _build_patch("operators", status=TaskStatus.COMPLETED),
        ],
    )

    updated, added = apply_plan_update(
        plan, update, added_so_far=1, max_added_tasks=1, is_final_iteration=True
    )

    assert _task_statuses(updated.tasks) == {"routes": "completed", "operators": "completed"}
    assert updated.tasks[0].depends_on == ["operators"]
    assert _task_statuses(plan.tasks) == {"routes": "pending", "operators": "pending"}
    assert added == 1


def test_batch_can_cancel_prerequisite_when_it_also_clears_dependent_link() -> None:
    plan = ResearchPlan(
        tasks=[_build_task("operators"), _build_task("routes", depends_on=["operators"])]
    )
    update = UpdateResearchPlan(
        updates=[
            _build_patch("operators", status=TaskStatus.CANCELED),
            _build_patch("routes", depends_on=[]),
        ]
    )

    updated, _ = apply_plan_update(
        plan, update, added_so_far=0, max_added_tasks=1, is_final_iteration=False
    )

    assert _task_statuses(updated.tasks) == {"operators": "canceled", "routes": "pending"}
    assert updated.tasks[1].depends_on == []
    assert updated.tasks[1].objective == "Identify the competing rail operators."
    assert updated.tasks[1].success_criteria == "Verify each operator against a timetable."
    assert plan.tasks[1].depends_on == ["operators"]


def test_scope_revision_replaces_both_text_fields_and_preserves_status() -> None:
    plan = ResearchPlan(tasks=[_build_task("routes", status=TaskStatus.IN_PROGRESS)])
    patch = UpdateResearchTask(
        task_id="routes",
        status=None,
        objective="Identify providers operating in the winter season.",
        success_criteria="Confirm their schedules for January and February.",
        depends_on=None,
        reason="The brief limits the comparison to winter.",
    )

    updated, _ = apply_plan_update(
        plan,
        UpdateResearchPlan(updates=[patch]),
        added_so_far=0,
        max_added_tasks=1,
        is_final_iteration=False,
    )

    (task,) = updated.tasks
    assert task.objective == "Identify providers operating in the winter season."
    assert task.success_criteria == "Confirm their schedules for January and February."
    assert task.status == "in_progress"


@pytest.mark.parametrize(
    ("task_id", "status", "error"),
    [
        pytest.param(
            "routes",
            TaskStatus.COMPLETED,
            "Cannot mark task 'routes' as 'completed' while prerequisite",
            id="incomplete-prerequisite",
        ),
        pytest.param(
            "operators",
            TaskStatus.CANCELED,
            "Active task 'routes' still depends on canceled task",
            id="canceled-prerequisite",
        ),
    ],
)
def test_invalid_status_change_leaves_original_plan_intact(
    *, task_id: str, status: TaskStatus, error: str
) -> None:
    plan = ResearchPlan(
        tasks=[
            _build_task("country"),
            _build_task("operators"),
            _build_task("routes", depends_on=["operators"]),
        ],
    )
    update = UpdateResearchPlan(
        updates=[
            _build_patch("country", status=TaskStatus.COMPLETED),
            _build_patch(task_id, status=status),
        ]
    )

    with pytest.raises(PlanMutationError, match=error):
        apply_plan_update(plan, update, added_so_far=0, max_added_tasks=1, is_final_iteration=False)

    assert _task_statuses(plan.tasks) == {
        "country": "pending",
        "operators": "pending",
        "routes": "pending",
    }


@pytest.mark.parametrize("status", [TaskStatus.COMPLETED, TaskStatus.CANCELED])
def test_terminal_task_cannot_be_reopened(status: TaskStatus) -> None:
    plan = ResearchPlan(tasks=[_build_task("routes", status=status)])
    update = UpdateResearchPlan(updates=[_build_patch("routes", status=TaskStatus.PENDING)])

    with pytest.raises(PlanMutationError, match="cannot be modified"):
        apply_plan_update(plan, update, added_so_far=0, max_added_tasks=1, is_final_iteration=False)


def test_update_cannot_create_dependency_cycle() -> None:
    plan = ResearchPlan(
        tasks=[_build_task("operators"), _build_task("routes", depends_on=["operators"])]
    )
    update = UpdateResearchPlan(updates=[_build_patch("operators", depends_on=["routes"])])

    with pytest.raises(PlanMutationError, match="contains a dependency cycle"):
        apply_plan_update(plan, update, added_so_far=0, max_added_tasks=1, is_final_iteration=False)


def test_plan_update_rejects_unknown_patch_target() -> None:
    plan = ResearchPlan(tasks=[_build_task("routes")])
    update = UpdateResearchPlan(updates=[_build_patch("unknown", status=TaskStatus.COMPLETED)])

    with pytest.raises(PlanMutationError, match="referenced unknown task_id"):
        apply_plan_update(plan, update, added_so_far=0, max_added_tasks=1, is_final_iteration=False)


def test_plan_update_rejects_addition_with_existing_id() -> None:
    plan = ResearchPlan(tasks=[_build_task("routes")])
    update = UpdateResearchPlan(additions=[_build_addition("routes")])

    with pytest.raises(PlanMutationError, match="existing id"):
        apply_plan_update(plan, update, added_so_far=0, max_added_tasks=1, is_final_iteration=False)


def test_addition_at_remaining_budget_appends_pending_task() -> None:
    plan = ResearchPlan(tasks=[_build_task("routes")])
    update = UpdateResearchPlan(additions=[_build_addition("fares")])

    updated, added = apply_plan_update(
        plan, update, added_so_far=1, max_added_tasks=2, is_final_iteration=False
    )

    assert [(task.id, task.status) for task in updated.tasks] == [
        ("routes", "pending"),
        ("fares", "pending"),
    ]
    assert added == 2


@pytest.mark.parametrize(
    ("max_added_tasks", "is_final_iteration", "error"),
    [
        pytest.param(1, False, "remaining addition budget is 0 of 1", id="exhausted-budget"),
        pytest.param(2, True, "disallowed on the final supervisor iteration", id="final-iteration"),
    ],
)
def test_addition_respects_cumulative_budget_and_deadline(
    *, max_added_tasks: int, is_final_iteration: bool, error: str
) -> None:
    plan = ResearchPlan(tasks=[_build_task("routes")])
    update = UpdateResearchPlan(additions=[_build_addition("fares")])

    with pytest.raises(PlanMutationError, match=error):
        apply_plan_update(
            plan,
            update,
            added_so_far=1,
            max_added_tasks=max_added_tasks,
            is_final_iteration=is_final_iteration,
        )


@pytest.mark.parametrize(
    ("task_id", "error"),
    [
        pytest.param("unknown", r"Active plan tasks: \['operators', 'routes'\]", id="unknown"),
        pytest.param("historic", "cannot be researched", id="completed"),
        pytest.param("obsolete", "cannot be researched", id="canceled"),
        pytest.param("routes", "prerequisite task", id="blocked"),
    ],
)
def test_delegation_rejects_unavailable_task(task_id: str, error: str) -> None:
    plan = ResearchPlan(
        tasks=[
            _build_task("operators"),
            _build_task("routes", depends_on=["operators"]),
            _build_task("historic", status=TaskStatus.COMPLETED),
            _build_task("obsolete", status=TaskStatus.CANCELED),
        ],
    )

    with pytest.raises(PlanMutationError, match=error):
        validate_delegation_target(plan, task_id)


def test_dispatch_promotes_only_selected_pending_tasks() -> None:
    plan = ResearchPlan(
        tasks=[
            _build_task("routes"),
            _build_task("fares"),
            _build_task("historic", status=TaskStatus.COMPLETED),
        ],
    )

    updated = promote_tasks_to_in_progress(plan, {"routes", "historic"})

    assert _task_statuses(updated.tasks) == {
        "routes": "in_progress",
        "fares": "pending",
        "historic": "completed",
    }
    assert _task_statuses(plan.tasks) == {
        "routes": "pending",
        "fares": "pending",
        "historic": "completed",
    }


def test_status_delta_expands_scope_changes_and_additions_only() -> None:
    baseline = _build_task("baseline", status=TaskStatus.COMPLETED)
    routes = _build_task("routes", depends_on=["baseline"])
    fares = _build_task("fares", depends_on=["baseline"])
    legacy = _build_task("legacy", status=TaskStatus.CANCELED)
    obsolete = _build_task("obsolete")
    previous_plan = ResearchPlan(tasks=[baseline, routes, fares, legacy, obsolete])
    current_plan = ResearchPlan(
        tasks=[
            baseline,
            routes.with_updates(status=TaskStatus.COMPLETED),
            fares.with_updates(
                success_criteria="Verify each published fare.\nCompare like-for-like fares."
            ),
            legacy,
            obsolete.with_updates(status=TaskStatus.CANCELED),
            _build_task("weekends", depends_on=["baseline"]),
        ],
    )

    status = format_plan_status(
        current_plan, previous_plan=previous_plan, added_tasks=1, max_added_tasks=2
    )

    assert status.splitlines() == [
        '<plan_status additions_used="1" max_additions="2" canceled="obsolete">',
        "- baseline: completed",
        "- routes: completed",
        "- fares: pending [updated] (depends_on: baseline)",
        "  objective: Identify the competing rail operators.",
        "  success_criteria: Verify each published fare.",
        "    Compare like-for-like fares.",
        "- weekends: pending [added] (depends_on: baseline)",
        "  objective: Identify the competing rail operators.",
        "  success_criteria: Verify each operator against a timetable.",
        "</plan_status>",
    ]

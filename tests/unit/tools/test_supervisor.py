"""Supervisor tool payload validation.

Spec: docs/architecture/CONTEXT.md, Patterns 02 and 06.
Baseline: the supervisor tool schemas' field descriptions and validators.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import pytest
from pydantic import ValidationError

from deep_research.tools.supervisor import (
    AddResearchTask,
    ConductResearch,
    UpdateResearchPlan,
    UpdateResearchTask,
)

if TYPE_CHECKING:
    from deep_research.schemas.research_plan import TaskStatus


@pytest.fixture
def task_patch() -> UpdateResearchTask:
    return UpdateResearchTask(
        task_id="routes",
        status="in_progress",
        objective=None,
        success_criteria=None,
        depends_on=None,
        reason=None,
    )


@pytest.fixture
def new_task() -> AddResearchTask:
    return AddResearchTask(
        id="fares",
        objective="Compare rail fares along the routes.",
        success_criteria="Verify published fares for each route.",
        reason="The brief requires price comparisons.",
    )


def test_delegation_normalizes_its_task_id() -> None:
    delegation = ConductResearch(
        task_id=" routes ",
        research_topic="Verify the published timetable for each route.",
    )

    assert delegation.task_id == "routes"


def test_delegation_rejects_placeholder_instructions() -> None:
    with pytest.raises(ValidationError, match="non-placeholder characters"):
        ConductResearch(task_id="routes", research_topic="TBD")


def test_reason_alone_cannot_mutate_a_task(task_patch: UpdateResearchTask) -> None:
    with pytest.raises(ValidationError, match="must specify at least one change"):
        task_patch.with_updates(status=None, reason="The brief requires a comparison.")


@pytest.mark.parametrize(
    ("status", "depends_on", "reason"),
    [
        pytest.param("canceled", None, None, id="cancel"),
        pytest.param(None, [], " \t", id="clear-prerequisites"),
    ],
)
def test_substantive_patch_requires_a_nonblank_reason(
    task_patch: UpdateResearchTask,
    *,
    status: TaskStatus | None,
    depends_on: list[str] | None,
    reason: str | None,
) -> None:
    with pytest.raises(ValidationError, match="non-empty reason is required"):
        task_patch.with_updates(status=status, depends_on=depends_on, reason=reason)


def test_cancellation_cannot_also_revise_scope(task_patch: UpdateResearchTask) -> None:
    with pytest.raises(ValidationError, match="cannot simultaneously revise"):
        task_patch.with_updates(
            status="canceled", depends_on=[], reason="This route no longer operates."
        )


def test_patch_normalizes_replacement_prerequisites(task_patch: UpdateResearchTask) -> None:
    revised = task_patch.with_updates(
        depends_on=[" routes_east ", "routes_west", "routes_east"],
        reason="Both routes must be identified.",
    )

    assert revised.depends_on == ["routes_east", "routes_west"]


def test_addition_rejects_blank_prerequisite_id(new_task: AddResearchTask) -> None:
    with pytest.raises(ValidationError, match="Dependency task id"):
        new_task.with_updates(depends_on=[" "])


def test_plan_update_requires_at_least_one_operation() -> None:
    with pytest.raises(ValidationError, match="requires at least one entry"):
        UpdateResearchPlan()


def test_plan_update_rejects_duplicate_patch_target(task_patch: UpdateResearchTask) -> None:
    with pytest.raises(ValidationError, match="Duplicate update for task_id 'routes'"):
        UpdateResearchPlan(updates=[task_patch, task_patch.with_updates(task_id=" routes ")])


def test_plan_update_rejects_duplicate_addition_id(new_task: AddResearchTask) -> None:
    with pytest.raises(ValidationError, match="Duplicate addition id 'fares'"):
        UpdateResearchPlan(additions=[new_task, new_task.with_updates(id=" fares ")])


def test_plan_update_rejects_target_used_for_both_operations(
    task_patch: UpdateResearchTask, new_task: AddResearchTask
) -> None:
    with pytest.raises(ValidationError, match="cannot appear in both 'updates' and 'additions'"):
        UpdateResearchPlan(updates=[task_patch], additions=[new_task.with_updates(id="routes")])

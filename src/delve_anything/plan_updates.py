"""Research plan mutation, readiness validation, and delta status formatting."""

from __future__ import annotations

from typing import TYPE_CHECKING, Final

from pydantic import ValidationError

from delve_anything.schemas.research_plan import ResearchPlan, ResearchTask, TaskStatus

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence
    from collections.abc import Set as AbstractSet

    from delve_anything.tools.supervisor import (
        AddResearchTask,
        UpdateResearchPlan,
        UpdateResearchTask,
    )

TERMINAL_TASK_STATUSES: Final[frozenset[TaskStatus]] = frozenset(
    {TaskStatus.COMPLETED, TaskStatus.CANCELED}
)


class PlanMutationError(ValueError):
    """Recoverable plan mutation or delegation guardrail error returned to the supervisor."""


def _validate_additions_budget(
    addition_count: int,
    *,
    added_so_far: int,
    max_added_tasks: int,
    is_final_iteration: bool,
) -> None:
    """Enforce final-iteration and cumulative task-addition caps."""
    if addition_count == 0:
        return
    if is_final_iteration:
        raise PlanMutationError(
            "Adding new plan tasks is disallowed on the final supervisor iteration."
        )
    if added_so_far + addition_count > max_added_tasks:
        remaining = max(0, max_added_tasks - added_so_far)
        raise PlanMutationError(
            f"Cannot add {addition_count} task(s): remaining addition budget is "
            f"{remaining} of {max_added_tasks}."
        )


def _validate_update_targets(
    existing_ids: AbstractSet[str],
    *,
    updates_by_id: Mapping[str, UpdateResearchTask],
    additions: Sequence[AddResearchTask],
) -> None:
    """Verify update targets exist and addition IDs do not collide with existing tasks."""
    unknown_ids = sorted(updates_by_id.keys() - existing_ids)
    if unknown_ids:
        raise PlanMutationError(f"UpdateResearchPlan referenced unknown task_id(s): {unknown_ids}.")

    duplicate_add_ids = sorted(addition.id for addition in additions if addition.id in existing_ids)
    if duplicate_add_ids:
        raise PlanMutationError(f"Cannot add task(s) with existing id(s): {duplicate_add_ids}.")


def _apply_task_patches(
    tasks: Sequence[ResearchTask],
    updates_by_id: Mapping[str, UpdateResearchTask],
) -> list[ResearchTask]:
    """Apply sparse patches to non-terminal tasks, returning validated task copies."""
    updated_tasks: list[ResearchTask] = []
    for task in tasks:
        patch = updates_by_id.get(task.id)
        if patch is None:
            updated_tasks.append(task)
            continue

        if task.status in TERMINAL_TASK_STATUSES:
            raise PlanMutationError(f"Task {task.id!r} is '{task.status}' and cannot be modified.")

        patch_fields: dict[str, object] = {
            field: value
            for field, value in (
                ("status", patch.status),
                ("objective", patch.objective),
                ("success_criteria", patch.success_criteria),
                ("depends_on", patch.depends_on),
            )
            if value is not None
        }
        try:
            updated_tasks.append(task.with_updates(**patch_fields))
        except ValidationError as exc:
            raise PlanMutationError(str(exc)) from exc

    return updated_tasks


def _validate_status_dependencies(plan: ResearchPlan) -> None:
    """Enforce status consistency across `depends_on` edges after a plan mutation."""
    tasks_by_id: Mapping[str, ResearchTask] = {task.id: task for task in plan.tasks}

    for task in plan.tasks:
        if task.status == TaskStatus.COMPLETED:
            unfinished = [
                dependency_id
                for dependency_id in task.depends_on
                if tasks_by_id[dependency_id].status != TaskStatus.COMPLETED
            ]
            if unfinished:
                raise PlanMutationError(
                    f"Cannot mark task {task.id!r} as 'completed' while prerequisite(s) "
                    f"{unfinished} are not 'completed'."
                )

        if task.status != TaskStatus.CANCELED:
            canceled_dependencies = [
                dependency_id
                for dependency_id in task.depends_on
                if tasks_by_id[dependency_id].status == TaskStatus.CANCELED
            ]
            if canceled_dependencies:
                raise PlanMutationError(
                    f"Active task {task.id!r} still depends on canceled task(s) "
                    f"{canceled_dependencies}. Update its `depends_on` list or cancel it too."
                )


def _format_indented_field(label: str, value: str) -> str:
    """Format a multi-line task field cleanly indented under a `<plan_status>` bullet."""
    indented = value.replace("\n", "\n    ")
    return f"  {label}: {indented}"


def apply_plan_update(
    plan: ResearchPlan,
    plan_update: UpdateResearchPlan,
    *,
    added_so_far: int,
    max_added_tasks: int,
    is_final_iteration: bool,
) -> tuple[ResearchPlan, int]:
    """Return a validated copy of `plan` with `plan_update` applied atomically.

    Enforces addition budgets, final-iteration restrictions, non-terminal task
    mutability, DAG acyclicity, and status-dependency consistency.

    Args:
        plan: Active research plan before applying the update.
        plan_update: Validated sparse diff of task updates and emergent additions.
        added_so_far: Number of tasks already added in earlier turns.
        max_added_tasks: Maximum cumulative task additions allowed for the run.
        is_final_iteration: Whether the supervisor is on its final allowed turn.

    Returns:
        `(updated_plan, new_added_count)` after applying all updates and additions.

    Raises:
        PlanMutationError: If any budget, target, immutability, DAG, or status
            dependency constraint is violated.
    """
    _validate_additions_budget(
        len(plan_update.additions),
        added_so_far=added_so_far,
        max_added_tasks=max_added_tasks,
        is_final_iteration=is_final_iteration,
    )

    existing_ids = {task.id for task in plan.tasks}
    updates_by_id = {update.task_id: update for update in plan_update.updates}
    _validate_update_targets(
        existing_ids,
        updates_by_id=updates_by_id,
        additions=plan_update.additions,
    )

    updated_tasks = _apply_task_patches(plan.tasks, updates_by_id)
    for addition in plan_update.additions:
        updated_tasks.append(
            ResearchTask(
                id=addition.id,
                objective=addition.objective,
                success_criteria=addition.success_criteria,
                depends_on=addition.depends_on,
                status=TaskStatus.PENDING,
            )
        )

    try:
        updated_plan = ResearchPlan(tasks=updated_tasks)
    except ValidationError as exc:
        raise PlanMutationError(str(exc)) from exc

    _validate_status_dependencies(updated_plan)
    return updated_plan, added_so_far + len(plan_update.additions)


def validate_delegation_target(plan: ResearchPlan, task_id: str) -> None:
    """Verify that `task_id` is an active task with all prerequisites completed.

    Raises:
        PlanMutationError: If `task_id` is unknown, already terminal, or still
            has unfinished `depends_on` prerequisites.
    """
    tasks_by_id = {task.id: task for task in plan.tasks}
    target_task = tasks_by_id.get(task_id)
    if target_task is None:
        active_ids = [task.id for task in plan.tasks if task.status not in TERMINAL_TASK_STATUSES]
        raise PlanMutationError(f"Unknown task_id {task_id!r}. Active plan tasks: {active_ids}.")

    if target_task.status in TERMINAL_TASK_STATUSES:
        raise PlanMutationError(
            f"Task {task_id!r} is '{target_task.status}' and cannot be researched."
        )

    unfinished_dependencies = [
        dependency_id
        for dependency_id in target_task.depends_on
        if tasks_by_id[dependency_id].status != TaskStatus.COMPLETED
    ]
    if unfinished_dependencies:
        raise PlanMutationError(
            f"Cannot start task {task_id!r}: prerequisite task(s) "
            f"{unfinished_dependencies} are not 'completed'."
        )


def promote_tasks_to_in_progress(plan: ResearchPlan, task_ids: AbstractSet[str]) -> ResearchPlan:
    """Return a validated copy of `plan` with dispatched `pending` tasks marked `in_progress`."""
    if not task_ids:
        return plan

    updated_tasks = [
        task.with_updates(status=TaskStatus.IN_PROGRESS)
        if task.id in task_ids and task.status == TaskStatus.PENDING
        else task
        for task in plan.tasks
    ]
    return plan.with_updates(tasks=updated_tasks)


def format_plan_status(
    plan: ResearchPlan,
    *,
    previous_plan: ResearchPlan | None,
    added_tasks: int,
    max_added_tasks: int,
) -> str:
    """Render a compact `<plan_status>` block with details only for added or revised tasks.

    Omits `canceled` tasks from the bullet list and records task IDs newly
    canceled since `previous_plan` in the `canceled` attribute when present.
    Renders unchanged tasks as single-line `id: status` entries (including
    `depends_on` for non-completed tasks with prerequisites), and expands
    `objective` and `success_criteria` only for tasks added or scope-revised
    since `previous_plan`.
    """
    previous_tasks_by_id = (
        {task.id: task for task in previous_plan.tasks} if previous_plan is not None else None
    )
    attributes = [
        f'additions_used="{added_tasks}"',
        f'max_additions="{max_added_tasks}"',
    ]
    canceled_ids = [
        task.id
        for task in plan.tasks
        if task.status == TaskStatus.CANCELED
        and (
            previous_tasks_by_id is None
            or task.id not in previous_tasks_by_id
            or previous_tasks_by_id[task.id].status != TaskStatus.CANCELED
        )
    ]
    if canceled_ids:
        attributes.append(f'canceled="{",".join(canceled_ids)}"')

    lines = [f"<plan_status {' '.join(attributes)}>"]
    for task in plan.tasks:
        if task.status == TaskStatus.CANCELED:
            continue

        previous_task = (
            previous_tasks_by_id.get(task.id) if previous_tasks_by_id is not None else None
        )
        is_added = previous_tasks_by_id is not None and previous_task is None
        is_scope_revised = previous_task is not None and (
            task.objective != previous_task.objective
            or task.success_criteria != previous_task.success_criteria
        )

        tag = " [added]" if is_added else (" [updated]" if is_scope_revised else "")
        depends_on = (
            f" (depends_on: {', '.join(task.depends_on)})"
            if task.status != TaskStatus.COMPLETED and task.depends_on
            else ""
        )
        lines.append(f"- {task.id}: {task.status}{tag}{depends_on}")

        if is_added or is_scope_revised:
            lines.append(_format_indented_field("objective", task.objective))
            lines.append(_format_indented_field("success_criteria", task.success_criteria))

    lines.append("</plan_status>")
    return "\n".join(lines)

"""Research plan schemas and task validation helpers."""

from collections import deque
from collections.abc import Mapping, Sequence
from enum import StrEnum
from typing import Final, Self

from pydantic import Field, field_validator, model_validator

from delve_anything.schemas.base import BaseAppModel

_MIN_TASK_TEXT_CHARS: Final[int] = 20
_PLACEHOLDER_VALUES: Final[frozenset[str]] = frozenset({"placeholder", "tbd", "todo", "n/a", "..."})


def _validate_acyclic_dependencies(dependencies_by_task_id: Mapping[str, Sequence[str]]) -> None:
    """Validate that task dependencies reference known tasks and form an acyclic DAG."""
    dependents: dict[str, list[str]] = {task_id: [] for task_id in dependencies_by_task_id}
    indegree: dict[str, int] = dict.fromkeys(dependencies_by_task_id, 0)

    for task_id, dependency_ids in dependencies_by_task_id.items():
        for dependency_id in dependency_ids:
            if dependency_id not in dependencies_by_task_id:
                raise ValueError(f"Task {task_id!r} depends on unknown task {dependency_id!r}.")
            if dependency_id == task_id:
                raise ValueError(f"Task {task_id!r} cannot depend on itself.")
            dependents[dependency_id].append(task_id)
            indegree[task_id] += 1

    queue: deque[str] = deque(task_id for task_id, degree in indegree.items() if degree == 0)
    visited = 0
    while queue:
        current_id = queue.popleft()
        visited += 1
        for dependent_id in dependents[current_id]:
            indegree[dependent_id] -= 1
            if indegree[dependent_id] == 0:
                queue.append(dependent_id)

    if visited != len(dependencies_by_task_id):
        raise ValueError("ResearchPlan contains a dependency cycle.")


def validate_non_blank_task_id(value: str, *, label: str = "Task id") -> str:
    """Strip outer whitespace and require a non-empty task identifier without whitespace."""
    cleaned = value.strip()
    if not cleaned or any(char.isspace() for char in cleaned):
        raise ValueError(f"{label} {value!r} must be non-empty and contain no whitespace.")
    return cleaned


def validate_task_text(value: str) -> str:
    """Reject empty, stub, or placeholder task text."""
    cleaned = value.strip()
    if len(cleaned) < _MIN_TASK_TEXT_CHARS or cleaned.casefold() in _PLACEHOLDER_VALUES:
        raise ValueError(
            f"Task text must be at least {_MIN_TASK_TEXT_CHARS} non-placeholder characters."
        )
    return value


def normalize_depends_on(depends_on: Sequence[str]) -> list[str]:
    """Validate prerequisite task IDs and deduplicate while preserving order."""
    normalized = [
        validate_non_blank_task_id(dependency_id, label="Dependency task id")
        for dependency_id in depends_on
    ]
    return list(dict.fromkeys(normalized))


class TaskStatus(StrEnum):
    """Lifecycle status of a research task."""

    PENDING = "pending"
    IN_PROGRESS = "in_progress"
    COMPLETED = "completed"
    CANCELED = "canceled"


class ResearchTask(BaseAppModel):
    """Single investigative task within a research plan.

    Define a distinct, non-overlapping investigation goal with concise,
    verifiable plain-prose success criteria and only genuine prerequisite
    dependencies in `depends_on`.
    """

    id: str = Field(
        description=(
            "Unique snake_case identifier (lowercase letters, digits, underscores) "
            "reflecting the task objective."
        ),
    )
    objective: str = Field(
        description=(
            "Concise investigative goal (2-4 plain sentences) defining what to research, "
            "key dimensions, and exclusions."
        ),
    )
    success_criteria: str = Field(
        description=(
            "Concise, verifiable plain-prose evidence criteria (2-4 short sentences; "
            "no JSON/list wrappers, placeholders, or report-layout instructions)."
        ),
    )
    depends_on: list[str] = Field(
        description=(
            "Exact IDs of prerequisite tasks in this plan that must finish first, "
            "or an empty list if this task can run in parallel."
        ),
    )
    status: TaskStatus = Field(
        default=TaskStatus.PENDING,
        description="Task status. Must be 'pending' for every task in an initial plan.",
    )

    @field_validator("id")
    @classmethod
    def validate_id(cls, value: str) -> str:
        """Strip outer whitespace and require a non-empty task identifier without whitespace."""
        return validate_non_blank_task_id(value)

    @field_validator("objective", "success_criteria")
    @classmethod
    def validate_text_fields(cls, value: str) -> str:
        """Strip whitespace and require non-empty task text."""
        return validate_task_text(value)

    @field_validator("depends_on")
    @classmethod
    def validate_depends_on(cls, value: list[str]) -> list[str]:
        """Strip prerequisite IDs, drop blank entries, and deduplicate preserving order."""
        cleaned = [dependency_id.strip() for dependency_id in value if dependency_id.strip()]
        return list(dict.fromkeys(cleaned))


class ResearchPlan(BaseAppModel):
    """Structured set of investigative tasks decomposing the research question."""

    tasks: list[ResearchTask] = Field(
        description="Non-empty list of investigative tasks decomposing the research question.",
    )

    @model_validator(mode="after")
    def validate_plan_dag(self) -> Self:
        """Ensure the plan is non-empty with unique IDs and an acyclic dependency DAG."""
        if not self.tasks:
            raise ValueError("ResearchPlan must contain at least one task.")

        dependencies_by_task_id: dict[str, list[str]] = {}
        for task in self.tasks:
            if task.id in dependencies_by_task_id:
                raise ValueError("ResearchPlan task IDs must be unique.")
            dependencies_by_task_id[task.id] = task.depends_on

        _validate_acyclic_dependencies(dependencies_by_task_id)
        return self

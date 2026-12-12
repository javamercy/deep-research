"""Task identity normalization and plan dependency validation.

Spec: docs/architecture/CONTEXT.md, Pattern 02.
Baseline: ResearchTask field validators and ResearchPlan validator.
"""

import pytest
from pydantic import ValidationError

from deep_research.schemas.research_plan import ResearchPlan, ResearchTask


def _build_task(task_id: str, depends_on: list[str]) -> ResearchTask:
    return ResearchTask(
        id=task_id,
        objective="Identify the competing rail operators.",
        success_criteria="Verify each operator against a timetable.",
        depends_on=depends_on,
    )


def test_task_normalizes_identifiers_and_preserves_dependency_order() -> None:
    task = _build_task(" routes ", [" north ", "south", "", "north", " south "])

    assert task.id == "routes"
    assert task.depends_on == ["north", "south"]


@pytest.mark.parametrize(
    "task_id",
    [pytest.param(" \t", id="blank"), pytest.param("rail\toperator", id="embedded-whitespace")],
)
def test_task_rejects_whitespace_in_identity(task_id: str) -> None:
    with pytest.raises(ValidationError, match="must be non-empty and contain no whitespace"):
        _build_task(task_id, [])


@pytest.mark.parametrize(
    "field",
    [pytest.param("objective", id="objective"), pytest.param("success_criteria", id="criteria")],
)
def test_task_rejects_blank_required_text(field: str) -> None:
    task = _build_task("routes", [])

    with pytest.raises(ValidationError, match=field):
        task.with_updates(**{field: " \t"})


def test_plan_accepts_shared_prerequisite_in_any_task_order() -> None:
    tasks = [
        _build_task("east", ["baseline"]),
        _build_task("west", ["baseline"]),
        _build_task("baseline", []),
    ]

    plan = ResearchPlan(tasks=tasks)

    assert [(task.id, task.depends_on, task.status) for task in plan.tasks] == [
        ("east", ["baseline"], "pending"),
        ("west", ["baseline"], "pending"),
        ("baseline", [], "pending"),
    ]


@pytest.mark.parametrize(
    ("dependencies_by_task", "error"),
    [
        pytest.param([], "at least one task", id="empty"),
        pytest.param([("a", []), (" a ", [])], "task IDs must be unique", id="duplicate"),
        pytest.param([("a", ["b"])], "depends on unknown task 'b'", id="unknown-prerequisite"),
        pytest.param([("a", ["a"])], "cannot depend on itself", id="self-dependency"),
        pytest.param(
            [("a", ["b"]), ("b", ["c"]), ("c", ["a"]), ("d", [])],
            "contains a dependency cycle",
            id="cycle-with-independent-task",
        ),
    ],
)
def test_plan_rejects_invalid_dependency_graph(
    dependencies_by_task: list[tuple[str, list[str]]], error: str
) -> None:
    tasks = [_build_task(task_id, depends_on) for task_id, depends_on in dependencies_by_task]

    with pytest.raises(ValidationError, match=error):
        ResearchPlan(tasks=tasks)

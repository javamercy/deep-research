"""Evaluate discovery prerequisites and unnecessary serial work.

Baseline: evaluate_research_plan_dependency_shape.
"""

import pytest
from evals.scoping.evaluators.research_plan import evaluate_research_plan_dependency_shape

from delve_anything.schemas.research_plan import ResearchPlan, ResearchTask


def _build_task(task_id: str, *dependencies: str) -> ResearchTask:
    return ResearchTask(
        id=task_id,
        objective=f"Find reliable public statistics for {task_id}.",
        success_criteria="Verify figures against two independent sources.",
        depends_on=list(dependencies),
    )


@pytest.mark.parametrize(
    ("tasks", "requires_discovery", "expected"),
    [
        pytest.param([_build_task("cost"), _build_task("time")], True, 0, id="missing-discovery"),
        pytest.param(
            [_build_task("routes"), _build_task("time", "routes")], True, 1, id="discovery"
        ),
        pytest.param(
            [_build_task("routes"), _build_task("time", "routes")], False, 1, id="half-dependent"
        ),
        pytest.param(
            [_build_task("routes"), _build_task("cost", "routes"), _build_task("time", "routes")],
            False,
            0,
            id="majority-dependent",
        ),
        pytest.param(
            [
                _build_task("routes"),
                _build_task("cost", "routes"),
                _build_task("fares", "cost"),
                _build_task("time"),
            ],
            False,
            0,
            id="too-deep",
        ),
    ],
)
def test_dependency_shape_reflects_discovery_requirement(
    tasks: list[ResearchTask], requires_discovery: bool, expected: int
) -> None:
    plan = ResearchPlan(tasks=tasks)

    evaluation = evaluate_research_plan_dependency_shape(
        {"research_plan": plan.model_dump()}, {"requires_wave1_dependency": requires_discovery}
    )

    assert evaluation.score == expected

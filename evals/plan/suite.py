"""The `plan` suite: the create_plan node on frozen inputs (APPROACH §4C node loop).

Dataset: `evals/plan/examples.jsonl`, 10 inputs harvested from `e2e-baseline-v1`
plus 12 targeted fixtures, split dev / test. Evaluators: four code checks and
four one-criterion judges (`evals.plan.evaluators`). Two repetitions per example
(budget plan, owner 2026-12-16).
"""

from __future__ import annotations

from datetime import date
from pathlib import Path
from typing import Final

from delve_anything.configuration import Configuration
from delve_anything.schemas.base import BaseAppModel
from evals.judges import Judge
from evals.lint import DatasetRules
from evals.plan.evaluators import CODE_EVALUATORS, build_judge_evaluators
from evals.plan.judge_prompts import (
    PLAN_NO_ROLLUP_TASK,
    PLAN_NO_SCOPE_EXPANSION,
    PLAN_NO_TASK_OVERLAP,
    PLAN_REQUIREMENT_COVERAGE,
)
from evals.plan.target import make_plan_target
from evals.providers import route_eval_model
from evals.spec import EvalSpec

PLAN_DATASET_NAME: Final[str] = "plan-examples"
PLAN_DATASET_PATH: Final[Path] = Path(__file__).parent / "examples.jsonl"
PLAN_SPLITS: Final[tuple[str, ...]] = ("dev", "test")
PLAN_JUDGE_PROMPTS: Final = (
    PLAN_REQUIREMENT_COVERAGE,
    PLAN_NO_TASK_OVERLAP,
    PLAN_NO_SCOPE_EXPANSION,
    PLAN_NO_ROLLUP_TASK,
)


class PlanInputs(BaseAppModel):
    """Inputs of one plan example: what `create_plan` reads from scoping state.

    `landscape_context` is left out when reconnaissance found nothing (the node then
    sends no second message), as in real runs.
    """

    research_brief: str
    landscape_context: str = ""
    as_of: date


def build_plan_spec(judge: Judge | None = None) -> EvalSpec:
    """The plan suite on the eval model and OpenRouter routing.

    Args:
        judge: The judge to use; default the pinned eval judge.
    """
    configuration = route_eval_model(Configuration())
    judge = judge or Judge()
    return EvalSpec(
        name="plan",
        description="create_plan on frozen briefs and recon context (node loop).",
        dataset_name=PLAN_DATASET_NAME,
        dataset_path=PLAN_DATASET_PATH,
        rules=DatasetRules(
            input_model=PlanInputs,
            splits=PLAN_SPLITS,
            text_fields=("research_brief",),
            # The injection fixture is the only adversarial example by design.
            min_slice_size=1,
        ),
        build_target=lambda _experiment_name: make_plan_target(configuration),
        evaluators=(*CODE_EVALUATORS, *build_judge_evaluators(judge)),
        repetitions=2,
        concurrency=10,
        configuration=configuration,
        judge=judge.metadata(PLAN_JUDGE_PROMPTS),
    )

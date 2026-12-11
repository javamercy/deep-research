from pydantic import Field

from deep_research.schemas.base import BaseAppModel
from evals.types import EvaluatorFunc, SummaryEvaluatorFunc, TargetFunc


class EvalSpec(BaseAppModel):
    """Immutable specification wiring a suite's dataset, target, and evaluators."""

    name: str
    description: str
    dataset_name: str
    dataset_tag: str | None = None
    target: TargetFunc
    evaluators: list[EvaluatorFunc]
    summary_evaluators: list[SummaryEvaluatorFunc] = Field(default_factory=list)
    experiment_prefix: str

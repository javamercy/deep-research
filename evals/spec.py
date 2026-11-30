from deep_research.schemas import FrozenBaseModel
from evals.types import EvaluatorFunc, TargetFunc


class EvalSpec(FrozenBaseModel):
    """Immutable specification wiring a suite's dataset, target, and evaluators."""

    name: str
    description: str
    dataset_name: str
    dataset_tag: str | None = None
    target: TargetFunc
    evaluators: list[EvaluatorFunc]
    experiment_prefix: str

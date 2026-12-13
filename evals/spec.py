"""Immutable specification model wiring a LangSmith evaluation suite."""

from delve_anything.schemas.base import BaseAppModel
from evals.types import EvaluatorFunc, SummaryEvaluatorFunc, TargetFunc


class EvalSpec(BaseAppModel):
    """Immutable specification wiring a suite's dataset, target, and evaluators.

    Attributes:
        name: Short identifier for the suite (matches its registry key in
            `evals.run`).
        description: Human-readable description attached to LangSmith
            experiments created for this suite.
        dataset_name: Name of the LangSmith dataset evaluated by this suite.
        dataset_tag: Optional LangSmith dataset version tag passed as `as_of`
            when listing examples, or `None` to evaluate against the latest
            dataset version.
        target: Async callable invoked once per example with its `inputs` dict.
        evaluators: Row-level evaluators run against each example's output.
        summary_evaluators: Optional experiment-level evaluators aggregated
            across all runs in the experiment.
        experiment_prefix: Default prefix for LangSmith experiment names when
            not overridden via CLI.
    """

    name: str
    description: str
    dataset_name: str
    dataset_tag: str | None = None
    target: TargetFunc
    evaluators: tuple[EvaluatorFunc, ...]
    summary_evaluators: tuple[SummaryEvaluatorFunc, ...] = ()
    experiment_prefix: str

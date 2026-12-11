"""Shared callable type aliases for evaluation targets and evaluators."""

from collections.abc import Awaitable, Callable

from langsmith import EvaluationResult

type TargetFunc = Callable[[dict], Awaitable[dict]]

type EvaluatorFunc = Callable[..., EvaluationResult] | Callable[..., Awaitable[EvaluationResult]]

type SummaryEvaluatorFunc = Callable[..., EvaluationResult]

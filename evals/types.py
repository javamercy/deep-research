"""Shared callable type aliases for LangSmith evaluation targets and evaluators."""

from collections.abc import Awaitable, Callable
from typing import Any

from langsmith.evaluation import EvaluationResult, EvaluationResults

# Any: LangSmith example inputs, outputs, and reference outputs are heterogeneous JSON-like dicts.
type EvalPayload = dict[str, Any]

type TargetFunc = Callable[[EvalPayload], Awaitable[EvalPayload]]

type EvaluatorFunc = (
    Callable[..., EvaluationResult | EvaluationResults]
    | Callable[..., Awaitable[EvaluationResult | EvaluationResults]]
)

type SummaryEvaluatorFunc = Callable[..., EvaluationResult | EvaluationResults]

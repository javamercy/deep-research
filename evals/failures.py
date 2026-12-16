"""Failed-run policy (APPROACH §7): classification, bounded transient retry, 0-score guard, error rate.

Enforces four rules across every experiment run by `evals.run`:
1. Crashes and timeouts score 0 on every scored metric and are tagged with their
   error type. Plain-number metrics (lower or higher is not "good", e.g. cost)
   get no value, so a failed run never looks best. Evaluators declare which keys
   are which with `declare_feedback_keys` (APPROACH §6, "every score reads 1 = good").
2. At most 1 automatic retry, and only for transient provider errors, logged.
3. Error rate is reported with every experiment via `error_rate_summary_evaluator`.
4. Environment failures are tagged separately (`is_environment: True`) but still count.

Verified against `langsmith` 0.16.12 (`run_evaluator`, `EvaluationResult.extra`,
and `Client._log_evaluation_feedback`): `extra` persists custom metadata on feedback,
while `extra={"error": True}` is reserved by LangSmith for evaluator crashes and
must not be set for failed-run 0 scores.
"""

from __future__ import annotations

import logging
from collections.abc import Callable, Mapping, Sequence
from typing import TYPE_CHECKING, Any, Final

from langsmith.evaluation import EvaluationResult, EvaluationResults, run_evaluator

from delve_anything.recovery import classify_error
from delve_anything.schemas.recovery import sanitize_error_message

if TYPE_CHECKING:
    from langsmith import schemas

    from evals.budget import BudgetGuard
    from evals.types import EvalPayload, EvaluatorFunc, TargetFunc

logger: logging.Logger = logging.getLogger(__name__)

# Feedback keys a failed run gets, worked out from its example (e.g. one per assertion).
type FeedbackKeysForExample = Callable[[schemas.Example | None], Sequence[str]]

MAX_TRANSIENT_RETRIES: Final[int] = 1
_SCORE_KEYS_ATTR: Final[str] = "__eval_score_keys__"
_MEASUREMENT_KEYS_ATTR: Final[str] = "__eval_measurement_keys__"
_HANDLES_FAILED_RUNS_ATTR: Final[str] = "__eval_handles_failed_runs__"


def declare_feedback_keys[F: Callable[..., Any]](
    *,
    scores: Sequence[str] = (),
    measurements: Sequence[str] = (),
    handles_failed_runs: bool = False,
) -> Callable[[F], F]:
    """Declare an evaluator's feedback keys for the failed-run policy.

    Args:
        scores: Keys that read 1 = good, 0 = bad; a failed run gets 0.
        measurements: Plain-number keys (cost, counts, shares); a failed run gets
            no value, never a 0 that could read as best.
        handles_failed_runs: The evaluator scores failed runs itself (run health),
            so the guard passes them through instead of replacing its feedback.
    """

    def mark(evaluator: F) -> F:
        setattr(evaluator, _SCORE_KEYS_ATTR, tuple(scores))
        setattr(evaluator, _MEASUREMENT_KEYS_ATTR, tuple(measurements))
        setattr(evaluator, _HANDLES_FAILED_RUNS_ATTR, handles_failed_runs)
        return evaluator

    return mark


def declared_keys(evaluator: object) -> tuple[tuple[str, ...], tuple[str, ...]]:
    """`(score_keys, measurement_keys)` declared with `declare_feedback_keys`, else empty."""
    return (
        tuple(getattr(evaluator, _SCORE_KEYS_ATTR, ())),
        tuple(getattr(evaluator, _MEASUREMENT_KEYS_ATTR, ())),
    )


def handles_failed_runs(evaluator: object) -> bool:
    """Whether the evaluator scores failed runs itself."""
    return bool(getattr(evaluator, _HANDLES_FAILED_RUNS_ATTR, False))


_TRANSIENT_CATEGORIES: Final[frozenset[str]] = frozenset(
    {"rate_limit", "timeout", "network", "provider_5xx"}
)
_ENVIRONMENT_CATEGORIES: Final[frozenset[str]] = frozenset(
    {
        "auth",
        "quota",
        "config",
        "rate_limit",
        "timeout",
        "network",
        "provider_5xx",
        "circuit_open",
        "budget_exceeded",
        "os_error",
        "run_file_missing",
        "simulated_user",
    }
)
_TIMEOUT_INDICATORS: Final[tuple[str, ...]] = ("timeout", "timed out")
_RATE_LIMIT_INDICATORS: Final[tuple[str, ...]] = ("ratelimit", "rate limit", "429")
_NETWORK_INDICATORS: Final[tuple[str, ...]] = (
    "connectionerror",
    "connecterror",
    "network",
    "dns",
)
_SERVER_5XX_INDICATORS: Final[tuple[str, ...]] = ("500", "502", "503", "504", "529", "overloaded")
_AUTH_INDICATORS: Final[tuple[str, ...]] = ("401", "403", "unauthorized", "invalid api key")
_QUOTA_INDICATORS: Final[tuple[str, ...]] = ("402", "quota", "insufficient credits")


class BudgetExceededError(RuntimeError):
    """Raised or recorded when cumulative experiment spend reaches the budget cap."""


def _infer_category_from_text(error_type: str, message: str) -> str:
    combined = f"{error_type} {message}".casefold()
    if "budgetexceeded" in combined or "budget_exceeded" in combined:
        return "budget_exceeded"
    if "clarificationlimit" in combined:
        return "clarification_limit"
    if "simulateduser" in combined:
        return "simulated_user"
    if "runfilemissing" in combined:
        return "run_file_missing"
    if any(token in combined for token in _TIMEOUT_INDICATORS):
        return "timeout"
    if any(token in combined for token in _RATE_LIMIT_INDICATORS):
        return "rate_limit"
    if any(token in combined for token in _NETWORK_INDICATORS):
        return "network"
    if any(token in combined for token in _SERVER_5XX_INDICATORS):
        return "provider_5xx"
    if any(token in combined for token in _AUTH_INDICATORS):
        return "auth"
    if any(token in combined for token in _QUOTA_INDICATORS):
        return "quota"
    return "internal"


def describe_run_error(exc: BaseException) -> dict[str, Any]:
    """Classify an exception into the structured error record stored on failed runs."""
    error_type = type(exc).__name__
    if isinstance(exc, BudgetExceededError):
        return {
            "type": error_type,
            "message": sanitize_error_message(str(exc)),
            "category": "budget_exceeded",
            "error_class": "environment",
            "is_environment": True,
            "is_transient": False,
        }
    if error_type == "ClarificationLimitError":
        return {
            "type": error_type,
            "message": sanitize_error_message(str(exc)),
            "category": "clarification_limit",
            "error_class": "agent",
            "is_environment": False,
            "is_transient": False,
        }
    if error_type == "SimulatedUserError":
        cause = exc.__cause__
        cause_transient = (
            cause is not None
            and isinstance(cause, Exception)
            and describe_run_error(cause)["is_transient"]
        )
        return {
            "type": error_type,
            "message": sanitize_error_message(str(exc)),
            "category": "simulated_user",
            "error_class": "environment",
            "is_environment": True,
            "is_transient": bool(cause_transient),
        }
    if error_type == "RunFileMissingError":
        return {
            "type": error_type,
            "message": sanitize_error_message(str(exc)),
            "category": "run_file_missing",
            "error_class": "environment",
            "is_environment": True,
            "is_transient": False,
        }

    classified = classify_error(exc)
    error_class: str = classified.error_class
    category: str = "contract" if error_class == "contract" else classified.category
    # Classify generic OS/disk failures only after `classify_error` checks network/timeout subclasses.
    if category == "internal" and isinstance(exc, OSError):
        category = "os_error"
        error_class = "environment"

    is_transient = error_class == "transient" and category in _TRANSIENT_CATEGORIES
    is_environment = category in _ENVIRONMENT_CATEGORIES
    return {
        "type": error_type,
        "message": classified.sanitized_message,
        "category": category,
        "error_class": error_class,
        "is_environment": is_environment,
        "is_transient": is_transient,
    }


def _event_field(event: object, key: str) -> Any:
    if isinstance(event, Mapping):
        return event.get(key)
    return getattr(event, key, None)


def describe_failed_run_status(recovery_events: Sequence[object]) -> dict[str, Any]:
    """Build a structured error record when the graph ends cleanly with `run_status='failed'`."""
    fatal_events = [e for e in recovery_events if _event_field(e, "impact") == "fatal"]
    chosen = (
        fatal_events[-1] if fatal_events else (recovery_events[-1] if recovery_events else None)
    )
    if chosen is None:
        return {
            "type": "RunFailed",
            "message": "Graph ended with run_status='failed'.",
            "category": "internal",
            "error_class": "internal",
            "is_environment": False,
            "is_transient": False,
        }
    category = str(_event_field(chosen, "error_category") or "internal")
    raw_message = str(_event_field(chosen, "message") or "Graph ended with run_status='failed'.")
    is_transient = category in _TRANSIENT_CATEGORIES
    is_environment = category in _ENVIRONMENT_CATEGORIES
    return {
        "type": f"RunFailed({category})",
        "message": sanitize_error_message(raw_message),
        "category": category,
        "error_class": "transient"
        if is_transient
        else ("environment" if is_environment else "agent"),
        "is_environment": is_environment,
        "is_transient": is_transient,
    }


def _normalize_error_mapping(raw: Mapping[str, Any]) -> dict[str, Any]:
    if (
        isinstance(raw.get("category"), str)
        and isinstance(raw.get("is_environment"), bool)
        and isinstance(raw.get("is_transient"), bool)
    ):
        return dict(raw)
    error_type = str(raw.get("type") or "RunError")
    message = sanitize_error_message(str(raw.get("message") or ""))
    category = str(raw.get("category") or _infer_category_from_text(error_type, message))
    is_transient = category in _TRANSIENT_CATEGORIES
    is_environment = category in _ENVIRONMENT_CATEGORIES
    return {
        "type": error_type,
        "message": message,
        "category": category,
        "error_class": str(
            raw.get("error_class")
            or ("transient" if is_transient else ("environment" if is_environment else "agent"))
        ),
        "is_environment": is_environment,
        "is_transient": is_transient,
    }


def _normalize_error_string(raw: str) -> dict[str, Any]:
    text = raw.strip()
    error_type, sep, detail = text.partition(":")
    if sep and error_type and " " not in error_type.strip():
        type_name = error_type.strip()
        message = sanitize_error_message(detail.strip() or text)
    else:
        type_name = "RunError"
        message = sanitize_error_message(text)
    category = _infer_category_from_text(type_name, message)
    is_transient = category in _TRANSIENT_CATEGORIES
    is_environment = category in _ENVIRONMENT_CATEGORIES
    return {
        "type": type_name,
        "message": message,
        "category": category,
        "error_class": "transient"
        if is_transient
        else ("environment" if is_environment else "agent"),
        "is_environment": is_environment,
        "is_transient": is_transient,
    }


def extract_run_error(
    *,
    run_error: object = None,
    outputs: Mapping[str, Any] | None = None,
) -> dict[str, Any] | None:
    """Return a normalized error dict if the run failed, or `None` if it succeeded."""
    if isinstance(outputs, Mapping):
        output_error = outputs.get("error")
        if isinstance(output_error, Mapping) and output_error:
            return _normalize_error_mapping(output_error)
        if isinstance(output_error, str) and output_error.strip():
            return _normalize_error_string(output_error)
    if isinstance(run_error, Mapping) and run_error:
        return _normalize_error_mapping(run_error)
    if isinstance(run_error, str) and run_error.strip():
        return _normalize_error_string(run_error)
    return None


def _numeric_cost(outputs: Mapping[str, Any]) -> float | None:
    raw = outputs.get("total_cost_usd")
    if isinstance(raw, (int, float)) and not isinstance(raw, bool):
        return float(raw)
    return None


def _retry_cost(retry_log: Sequence[Mapping[str, Any]]) -> float | None:
    """Agent cost of the attempts that were retried; `None` when any is unknown."""
    costs = [entry.get("cost_usd") for entry in retry_log]
    if any(cost is None for cost in costs):
        return None
    return round(sum(float(cost) for cost in costs if cost is not None), 6)


def wrap_target_with_failure_policy(
    target: TargetFunc,
    *,
    max_transient_retries: int = MAX_TRANSIENT_RETRIES,
    budget_guard: BudgetGuard | None = None,
) -> TargetFunc:
    """Wrap an async eval target with budget enforcement and bounded transient retry.

    Retries at most `max_transient_retries` time(s), only for transient provider
    errors, and logs every retry. Uncaught target exceptions after retries are
    returned as structured error outputs so the run is scored 0 instead of dropped.

    Every attempt first reserves budget on `budget_guard`; when the reservation
    would pass the cap, the attempt does not start. The outputs carry `retries`
    (one entry per retried attempt, with its `cost_usd`) and `retry_cost_usd`,
    their summed cost (`None` when any is unknown), so the spend ledger counts
    every attempt and not only the last one in `total_cost_usd`.
    """
    if max_transient_retries < 0:
        msg = f"max_transient_retries must be >= 0, got {max_transient_retries!r}."
        raise ValueError(msg)

    async def guarded_target(inputs: EvalPayload) -> EvalPayload:
        retry_log: list[dict[str, Any]] = []
        task_label = str(inputs.get("task_id") or inputs.get("id") or "example")

        def finish(outputs: EvalPayload) -> EvalPayload:
            outputs["retries"] = retry_log
            outputs["retry_cost_usd"] = _retry_cost(retry_log)
            return outputs

        for attempt in range(1, max_transient_retries + 2):
            if budget_guard is not None and not budget_guard.try_reserve():
                exc = BudgetExceededError(
                    f"Budget cap ${budget_guard.max_budget_usd:.4f} would be passed "
                    f"(spent ${budget_guard.spent_usd:.4f}, "
                    f"${budget_guard.reserved_usd:.4f} reserved for runs in flight); "
                    f"skipping {task_label}."
                )
                logger.warning("%s", exc)
                return finish({"error": describe_run_error(exc)})

            cost: float | None = None
            try:
                raw_outputs = await target(inputs)
            except Exception as exc:
                outputs: EvalPayload = {"error": describe_run_error(exc)}
            else:
                outputs = dict(raw_outputs)
                cost = _numeric_cost(outputs)
            finally:
                if budget_guard is not None:
                    budget_guard.settle(cost)

            error = extract_run_error(outputs=outputs)
            if error is None:
                return finish(outputs)
            outputs["error"] = error

            can_retry = (
                error["is_transient"]
                and attempt <= max_transient_retries
                and (budget_guard is None or budget_guard.can_start())
            )
            if not can_retry:
                return finish(outputs)
            retry_log.append(
                {
                    "attempt": attempt,
                    "error_type": error["type"],
                    "category": error["category"],
                    "message": error["message"],
                    "cost_usd": cost,
                }
            )
            logger.warning(
                "Retrying %s after transient provider error (attempt %d/%d): %s [%s] %s",
                task_label,
                attempt,
                max_transient_retries + 1,
                error["type"],
                error["category"],
                error["message"],
            )

        # Unreachable because the loop returns on the final attempt; keeps static typing total.
        return finish({"error": describe_failed_run_status(())})

    return guarded_target


def _failed_run_extra(error: Mapping[str, Any]) -> dict[str, Any]:
    return {
        "failed_run": True,
        "error_type": error["type"],
        "error_category": error["category"],
        "is_environment_error": bool(error["is_environment"]),
    }


def _no_value_for_failed_run(key: str, error: Mapping[str, Any]) -> EvaluationResult:
    """A measurement on a failed run: no number, so averages and 'best' ignore it."""
    env_tag = "environment" if error["is_environment"] else "agent"
    return EvaluationResult(
        key=key,
        score=None,
        comment=f"Not measured: failed run ({env_tag} error: {error['type']}).",
        extra=_failed_run_extra(error),
    )


def _zero_score_for_failed_run(key: str, error: Mapping[str, Any]) -> EvaluationResult:
    env_tag = "environment" if error["is_environment"] else "agent"
    comment = (
        f"Failed run ({env_tag} error: {error['type']} [{error['category']}]) — {error['message']}"
    )
    return EvaluationResult(
        key=key,
        score=0,
        value="fail",
        comment=comment,
        extra=_failed_run_extra(error),
    )


def wrap_evaluator_for_failed_runs(
    evaluator: EvaluatorFunc,
    *,
    feedback_keys: Sequence[str] | FeedbackKeysForExample | None = None,
) -> EvaluatorFunc:
    """Wrap an evaluator so crashed or errored runs always score 0 and are tagged.

    Healthy runs are forwarded to `evaluator` unchanged. Failed runs never invoke
    `evaluator` (avoiding wasted judge calls or KeyErrors) and emit `score=0`
    tagged with `error_type`, `error_category`, and `is_environment_error`.
    Measurement keys declared with `evals.failures.declare_feedback_keys` get no value
    instead of 0. An evaluator declared `handles_failed_runs` is returned as is.

    Args:
        evaluator: The evaluator to guard.
        feedback_keys: The keys a failed run gets a 0 under, so it lands in the
            same columns a healthy run fills. A sequence for fixed keys, or a
            function of the example for keys that differ per example (one per
            assertion in its reference outputs). Default: the declared score
            keys, else the keys LangSmith reads from the evaluator's code, else
            its name.
    """
    if handles_failed_runs(evaluator):
        return evaluator
    inner = run_evaluator(evaluator)
    declared_scores, measurement_keys = declared_keys(evaluator)
    default_keys = (
        declared_scores
        or tuple(k for k in inner.feedback_keys if k not in measurement_keys)
        or (() if measurement_keys else (getattr(evaluator, "__name__", "evaluation"),))
    )

    def keys_for(example: schemas.Example | None) -> tuple[str, ...]:
        if feedback_keys is None:
            return default_keys
        if callable(feedback_keys):
            return tuple(feedback_keys(example)) or default_keys
        return tuple(feedback_keys) or default_keys

    async def guarded_evaluator(
        run: schemas.Run,
        example: schemas.Example | None = None,
    ) -> EvaluationResult | EvaluationResults:
        error = extract_run_error(
            run_error=getattr(run, "error", None),
            outputs=getattr(run, "outputs", None),
        )
        if error is not None:
            results = [_zero_score_for_failed_run(key, error) for key in keys_for(example)]
            results += [_no_value_for_failed_run(key, error) for key in measurement_keys]
            if len(results) == 1:
                return results[0]
            return EvaluationResults(results=results)
        return await inner.aevaluate_run(run, example)

    # Copy only the name, not `functools.wraps`: LangSmith reads the evaluator's
    # signature (`inspect.signature` follows `__wrapped__`) to decide how to call
    # it, and this wrapper must be called with `(run, example)`.
    name = getattr(evaluator, "__name__", "evaluation")
    guarded_evaluator.__name__ = name
    guarded_evaluator.__qualname__ = name
    guarded_evaluator.__doc__ = evaluator.__doc__
    return guarded_evaluator


def error_rate_summary_evaluator(
    runs: Sequence[schemas.Run],
    examples: Sequence[schemas.Example],
) -> EvaluationResults:
    """Report overall and environment error rates across every run in an experiment."""
    del examples
    total = len(runs)
    errors = [
        err
        for run in runs
        if (err := extract_run_error(run_error=run.error, outputs=run.outputs)) is not None
    ]
    errored_count = len(errors)
    env_count = sum(1 for err in errors if err["is_environment"])
    agent_count = errored_count - env_count

    error_rate = round(errored_count / total, 6) if total else 0.0
    env_rate = round(env_count / total, 6) if total else 0.0
    counts_extra = {
        "total_runs": total,
        "errored_runs": errored_count,
        "environment_errored_runs": env_count,
        "agent_errored_runs": agent_count,
    }
    return EvaluationResults(
        results=[
            EvaluationResult(
                key="error_rate",
                score=error_rate,
                comment=(
                    f"{errored_count}/{total} run(s) failed "
                    f"({env_count} environment, {agent_count} agent)."
                ),
                extra=counts_extra,
            ),
            EvaluationResult(
                key="environment_error_rate",
                score=env_rate,
                comment=f"{env_count}/{total} run(s) failed with environment errors.",
                extra=counts_extra,
            ),
        ]
    )

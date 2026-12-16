"""Failed-run policy: error classification, bounded transient retry, 0-score guard, error rate.

Spec: docs/evals/APPROACH.md §7 (Failed runs).
"""

from __future__ import annotations

import asyncio
import inspect
from datetime import UTC, datetime
from typing import Any
from uuid import uuid4

import httpx
import pytest
from evals.budget import BudgetGuard
from evals.e2e.target import ClarificationLimitError
from evals.failures import (
    BudgetExceededError,
    declare_feedback_keys,
    declared_keys,
    describe_failed_run_status,
    describe_run_error,
    error_rate_summary_evaluator,
    extract_run_error,
    handles_failed_runs,
    wrap_evaluator_for_failed_runs,
    wrap_target_with_failure_policy,
)
from langsmith import schemas
from langsmith.evaluation import EvaluationResult, EvaluationResults, run_evaluator

from delve_anything.recovery import ContractViolationError
from delve_anything.schemas.recovery import RecoveryEvent


def _http_status_error(status_code: int, message: str = "provider error") -> httpx.HTTPStatusError:
    request = httpx.Request("POST", "https://openrouter.ai/api/v1/chat/completions")
    response = httpx.Response(status_code, text=message, request=request)
    return httpx.HTTPStatusError(message, request=request, response=response)


def _make_run(
    *,
    outputs: dict[str, Any] | None = None,
    error: str | None = None,
) -> schemas.Run:
    return schemas.Run(
        id=uuid4(),
        name="e2e_target",
        run_type="chain",
        start_time=datetime.now(UTC),
        inputs={"question": "test"},
        outputs=outputs,
        error=error,
    )


@pytest.mark.parametrize(
    ("exc", "expected_category", "expected_env", "expected_transient"),
    [
        pytest.param(httpx.ReadTimeout("timed out"), "timeout", True, True, id="httpx-timeout"),
        pytest.param(
            _http_status_error(429, "rate limit"), "rate_limit", True, True, id="http-429"
        ),
        pytest.param(
            _http_status_error(503, "upstream down"), "provider_5xx", True, True, id="http-503"
        ),
        pytest.param(_http_status_error(401, "invalid key"), "auth", True, False, id="http-401"),
        pytest.param(_http_status_error(402, "no credits"), "quota", True, False, id="http-402"),
        pytest.param(
            BudgetExceededError("over cap"), "budget_exceeded", True, False, id="budget-exceeded"
        ),
        pytest.param(OSError("disk full"), "os_error", True, False, id="os-error"),
        pytest.param(
            _http_status_error(413, "context too long"),
            "context_length",
            False,
            False,
            id="context-length",
        ),
        pytest.param(
            ClarificationLimitError("too many turns"),
            "clarification_limit",
            False,
            False,
            id="clarification-limit",
        ),
        pytest.param(ContractViolationError("bad wiring"), "contract", False, False, id="contract"),
        pytest.param(KeyError("missing_key"), "internal", False, False, id="internal-bug"),
    ],
)
def test_describe_run_error_classifies_environment_and_transient_errors(
    exc: BaseException,
    expected_category: str,
    expected_env: bool,
    expected_transient: bool,
) -> None:
    described = describe_run_error(exc)

    assert described["type"] == type(exc).__name__
    assert described["category"] == expected_category
    assert described["is_environment"] is expected_env
    assert described["is_transient"] is expected_transient


def test_describe_run_error_redacts_secrets_from_message() -> None:
    exc = RuntimeError("Failed with key sk-or-secret1234567890 in header")

    described = describe_run_error(exc)

    assert "sk-or-secret1234567890" not in described["message"]
    assert "[REDACTED]" in described["message"]


def test_describe_failed_run_status_reads_fatal_recovery_event() -> None:
    transient_event = RecoveryEvent(
        stage="research",
        node="conduct_research",
        severity="error",
        impact="fatal",
        error_category="rate_limit",
        action_taken="abort",
        message="429 too many requests",
    )
    agent_event = RecoveryEvent(
        stage="writing",
        node="write_report",
        severity="error",
        impact="fatal",
        error_category="zero_evidence",
        action_taken="abort",
        message="No sources available",
    )

    transient_err = describe_failed_run_status([transient_event])
    agent_err = describe_failed_run_status([agent_event])
    fallback_err = describe_failed_run_status([])

    assert transient_err["category"] == "rate_limit"
    assert transient_err["is_environment"] is True
    assert transient_err["is_transient"] is True

    assert agent_err["category"] == "zero_evidence"
    assert agent_err["is_environment"] is False
    assert agent_err["is_transient"] is False

    assert fallback_err["category"] == "internal"
    assert fallback_err["is_environment"] is False


def test_extract_run_error_handles_enriched_legacy_and_langsmith_errors() -> None:
    assert extract_run_error(run_error=None, outputs={"error": None, "final_report": "ok"}) is None

    enriched = {
        "type": "ReadTimeout",
        "message": "timed out",
        "category": "timeout",
        "is_environment": True,
        "is_transient": True,
    }
    assert extract_run_error(outputs={"error": enriched}) == enriched

    legacy = extract_run_error(outputs={"error": {"type": "KeyError", "message": "'x'"}})
    assert legacy is not None
    assert legacy["type"] == "KeyError"
    assert legacy["is_environment"] is False
    assert legacy["is_transient"] is False

    from_ls = extract_run_error(run_error="TimeoutError: provider timed out", outputs=None)
    assert from_ls is not None
    assert from_ls["type"] == "TimeoutError"
    assert from_ls["category"] == "timeout"
    assert from_ls["is_environment"] is True


async def test_target_wrapper_retries_once_on_transient_provider_error_and_logs(
    caplog: pytest.LogCaptureFixture,
) -> None:
    attempts = 0

    async def flaky_target(inputs: dict[str, Any]) -> dict[str, Any]:
        nonlocal attempts
        attempts += 1
        if attempts == 1:
            raise _http_status_error(503, "upstream overloaded")
        return {"error": None, "final_report": f"ok:{inputs['task_id']}", "total_cost_usd": 0.12}

    wrapped = wrap_target_with_failure_policy(flaky_target, max_transient_retries=1)

    with caplog.at_level("WARNING"):
        outputs = await wrapped({"task_id": "t1"})

    assert attempts == 2
    assert outputs["error"] is None
    assert outputs["final_report"] == "ok:t1"
    assert len(outputs["retries"]) == 1
    assert outputs["retries"][0]["category"] == "provider_5xx"
    assert any("retry" in record.message.lower() for record in caplog.records)


async def test_target_wrapper_retries_at_most_once_and_returns_error_output() -> None:
    attempts = 0

    async def always_503(_inputs: dict[str, Any]) -> dict[str, Any]:
        nonlocal attempts
        attempts += 1
        raise _http_status_error(503, "still down")

    wrapped = wrap_target_with_failure_policy(always_503, max_transient_retries=1)

    outputs = await wrapped({"task_id": "t1"})

    assert attempts == 2
    assert outputs["error"]["category"] == "provider_5xx"
    assert outputs["error"]["is_environment"] is True
    assert len(outputs["retries"]) == 1
    # The attempt raised, so its cost is unknown, and the ledger must say so.
    assert outputs["retries"][0]["cost_usd"] is None
    assert outputs["retry_cost_usd"] is None


async def test_target_wrapper_retries_caught_transient_error_in_outputs() -> None:
    attempts = 0

    async def caught_transient(_inputs: dict[str, Any]) -> dict[str, Any]:
        nonlocal attempts
        attempts += 1
        if attempts == 1:
            return {
                "error": describe_run_error(_http_status_error(429, "rate limit")),
                "total_cost_usd": 0.05,
            }
        return {"error": None, "final_report": "recovered", "total_cost_usd": 0.10}

    guard = BudgetGuard(max_budget_usd=1.0)
    wrapped = wrap_target_with_failure_policy(
        caught_transient, max_transient_retries=1, budget_guard=guard
    )

    outputs = await wrapped({"task_id": "t1"})

    assert attempts == 2
    assert outputs["error"] is None
    assert outputs["final_report"] == "recovered"
    assert len(outputs["retries"]) == 1
    assert outputs["retries"][0]["cost_usd"] == 0.05
    assert outputs["total_cost_usd"] == 0.10
    assert outputs["retry_cost_usd"] == 0.05
    assert guard.spent_usd == pytest.approx(0.15)


async def test_target_wrapper_does_not_retry_non_transient_errors() -> None:
    attempts = 0

    async def bad_target(_inputs: dict[str, Any]) -> dict[str, Any]:
        nonlocal attempts
        attempts += 1
        raise ValueError("broken prompt")

    wrapped = wrap_target_with_failure_policy(bad_target, max_transient_retries=1)

    outputs = await wrapped({"task_id": "t1"})

    assert attempts == 1
    assert outputs["error"]["type"] == "ValueError"
    assert outputs["error"]["is_environment"] is False
    assert outputs["retries"] == []
    assert outputs["retry_cost_usd"] == 0.0


async def test_target_wrapper_stops_when_budget_guard_is_exceeded() -> None:
    calls = 0

    async def costly_target(_inputs: dict[str, Any]) -> dict[str, Any]:
        nonlocal calls
        calls += 1
        return {"error": None, "total_cost_usd": 0.60}

    guard = BudgetGuard(max_budget_usd=0.50)
    wrapped = wrap_target_with_failure_policy(costly_target, budget_guard=guard)

    first = await wrapped({"task_id": "t1"})
    second = await wrapped({"task_id": "t2"})

    assert calls == 1
    assert first["error"] is None
    assert second["error"]["category"] == "budget_exceeded"
    assert second["error"]["is_environment"] is True
    assert second["error"]["is_transient"] is False


async def test_target_wrapper_reservation_stops_concurrent_runs_from_overshooting() -> None:
    started = 0
    release = asyncio.Event()

    async def slow_target(_inputs: dict[str, Any]) -> dict[str, Any]:
        nonlocal started
        started += 1
        await release.wait()
        return {"error": None, "total_cost_usd": 0.50}

    guard = BudgetGuard(max_budget_usd=1.0, reserve_per_run_usd=0.50)
    wrapped = wrap_target_with_failure_policy(slow_target, budget_guard=guard)

    tasks = [asyncio.create_task(wrapped({"task_id": f"t{i}"})) for i in range(3)]
    await asyncio.sleep(0)
    release.set()
    results = await asyncio.gather(*tasks)

    # Without reservations all 3 would start while spend is still $0 and end at $1.50.
    assert started == 2
    assert guard.spent_usd == pytest.approx(1.0)
    assert [r["error"] is None for r in results].count(True) == 2
    skipped = [r for r in results if r["error"] is not None]
    assert len(skipped) == 1
    assert skipped[0]["error"]["category"] == "budget_exceeded"


async def test_target_wrapper_skips_retry_that_does_not_fit_budget_and_keeps_original_error() -> (
    None
):
    attempts = 0

    async def transient_failure(_inputs: dict[str, Any]) -> dict[str, Any]:
        nonlocal attempts
        attempts += 1
        return {
            "error": describe_run_error(_http_status_error(503, "down")),
            "total_cost_usd": 0.60,
        }

    guard = BudgetGuard(max_budget_usd=1.0, reserve_per_run_usd=0.50)
    wrapped = wrap_target_with_failure_policy(transient_failure, budget_guard=guard)

    outputs = await wrapped({"task_id": "t1"})

    assert attempts == 1
    assert outputs["error"]["category"] == "provider_5xx"
    assert outputs["retries"] == []
    assert guard.reserved_usd == 0.0


async def test_evaluator_wrapper_scores_zero_on_failed_run_without_calling_inner() -> None:
    called = False

    def groundedness(outputs: dict[str, Any]) -> EvaluationResult:
        nonlocal called
        called = True
        return EvaluationResult(key="groundedness", score=1, value="pass")

    wrapped = wrap_evaluator_for_failed_runs(groundedness, feedback_keys=("groundedness",))
    failed_run = _make_run(outputs={"error": describe_run_error(httpx.ReadTimeout("slow"))})

    result = await wrapped(failed_run, None)

    assert called is False
    assert isinstance(result, EvaluationResult)
    assert result.key == "groundedness"
    assert result.score == 0
    assert result.value == "fail"
    assert result.extra is not None
    assert result.extra["failed_run"] is True
    assert result.extra["error_type"] == "ReadTimeout"
    assert result.extra["error_category"] == "timeout"
    assert result.extra["is_environment_error"] is True
    assert "error" not in result.extra


async def test_evaluator_wrapper_scores_zero_for_all_keys_on_multi_key_evaluator() -> None:
    def multi(outputs: dict[str, Any]) -> EvaluationResults:
        return EvaluationResults(
            results=[
                EvaluationResult(key="metric_a", score=1),
                EvaluationResult(key="metric_b", score=1),
            ]
        )

    wrapped = wrap_evaluator_for_failed_runs(multi, feedback_keys=("metric_a", "metric_b"))
    crashed_run = _make_run(outputs=None, error="RuntimeError: boom")

    result = await wrapped(crashed_run, None)

    assert isinstance(result, dict)
    assert [(r.key, r.score) for r in result["results"]] == [("metric_a", 0), ("metric_b", 0)]
    assert all(r.extra and r.extra["failed_run"] is True for r in result["results"])


async def test_evaluator_wrapper_delegates_on_healthy_run() -> None:
    async def check_report(outputs: dict[str, Any]) -> EvaluationResult:
        return EvaluationResult(
            key="has_report", score=1 if outputs.get("final_report") else 0, value="pass"
        )

    wrapped = wrap_evaluator_for_failed_runs(check_report)
    healthy = _make_run(outputs={"error": None, "final_report": "# Report"})

    result = await wrapped(healthy, None)

    assert isinstance(result, EvaluationResult)
    assert result.key == "has_report"
    assert result.score == 1


def _make_example(*, outputs: dict[str, Any] | None = None) -> schemas.Example:
    return schemas.Example(
        id=uuid4(),
        dataset_id=uuid4(),
        inputs={"question": "test"},
        outputs=outputs,
        created_at=datetime.now(UTC),
    )


def _has_report(outputs: dict[str, Any], reference_outputs: dict[str, Any]) -> dict[str, Any]:
    """Named-argument evaluator, the style `aevaluate` evaluators use."""
    expected = reference_outputs.get("expect_report", True)
    return {"key": "has_report", "score": int(bool(outputs.get("final_report")) == expected)}


async def test_wrapped_named_arg_evaluator_runs_through_langsmith_dispatch_on_healthy_run() -> None:
    # `aevaluate` calls evaluators through `run_evaluator`, which picks the call
    # style from the function's signature. The wrapper must expose `(run, example)`.
    wrapped = run_evaluator(wrap_evaluator_for_failed_runs(_has_report))
    run = _make_run(outputs={"error": None, "final_report": "# Report"})

    result = await wrapped.aevaluate_run(run, _make_example(outputs={"expect_report": True}))

    assert isinstance(result, EvaluationResult)
    assert result.key == "has_report"
    assert result.score == 1


async def test_wrapped_named_arg_evaluator_runs_through_langsmith_dispatch_on_failed_run() -> None:
    wrapped = run_evaluator(wrap_evaluator_for_failed_runs(_has_report))
    run = _make_run(outputs=None, error="RuntimeError: boom")

    result = await wrapped.aevaluate_run(run, _make_example())

    # Same feedback key as a healthy run, so the 0 lands in the same column.
    assert isinstance(result, EvaluationResult)
    assert result.key == "has_report"
    assert result.score == 0
    assert result.extra is not None
    assert result.extra["failed_run"] is True


def test_wrapped_evaluator_keeps_name_and_run_example_signature() -> None:
    wrapped = wrap_evaluator_for_failed_runs(_has_report)

    assert wrapped.__name__ == "_has_report"
    assert list(inspect.signature(wrapped).parameters) == ["run", "example"]


def _assertion_scores(
    outputs: dict[str, Any], reference_outputs: dict[str, Any]
) -> list[dict[str, Any]]:
    """One score per assertion; the keys differ per example."""
    return [
        {"key": item["key"], "score": int(item["key"] in outputs.get("final_report", ""))}
        for item in reference_outputs["assertions"]
    ]


def _assertion_keys(example: schemas.Example | None) -> list[str]:
    assertions = ((example.outputs if example else None) or {}).get("assertions", [])
    return [item["key"] for item in assertions]


async def test_failed_run_gets_zero_under_each_example_assertion_key() -> None:
    wrapped = run_evaluator(
        wrap_evaluator_for_failed_runs(_assertion_scores, feedback_keys=_assertion_keys)
    )
    example = _make_example(
        outputs={"assertions": [{"key": "must_cite_source"}, {"key": "must_name_deadline"}]}
    )

    result = await wrapped.aevaluate_run(_make_run(outputs=None, error="RuntimeError"), example)

    assert isinstance(result, dict)
    assert [(r.key, r.score) for r in result["results"]] == [
        ("must_cite_source", 0),
        ("must_name_deadline", 0),
    ]


async def test_per_example_keys_fall_back_to_default_when_example_has_none() -> None:
    wrapped = wrap_evaluator_for_failed_runs(_has_report, feedback_keys=_assertion_keys)

    result = await wrapped(_make_run(outputs=None, error="RuntimeError"), _make_example())

    assert isinstance(result, EvaluationResult)
    assert result.key == "has_report"
    assert result.score == 0


def test_error_rate_summary_evaluator_counts_all_and_environment_failures() -> None:
    runs = [
        _make_run(outputs={"error": None}),
        _make_run(outputs={"error": None}),
        _make_run(outputs={"error": describe_run_error(_http_status_error(429, "limit"))}),
        _make_run(outputs={"error": describe_run_error(ValueError("agent bug"))}),
    ]

    summary = error_rate_summary_evaluator(runs, [])

    by_key = {item.key: item for item in summary["results"]}
    assert by_key["error_rate"].score == 0.5
    assert by_key["environment_error_rate"].score == 0.25
    assert by_key["error_rate"].extra == {
        "total_runs": 4,
        "errored_runs": 2,
        "environment_errored_runs": 1,
        "agent_errored_runs": 1,
    }


# --- declared keys: scores get 0, measurements get no value, run health runs itself -------


async def test_failed_run_gets_zero_on_scores_and_no_value_on_measurements() -> None:
    called = False

    @declare_feedback_keys(scores=("intact",), measurements=("share", "count"))
    def checks(outputs: dict[str, Any]) -> EvaluationResults:
        nonlocal called
        called = True
        return EvaluationResults(results=[])

    wrapped = wrap_evaluator_for_failed_runs(checks)
    failed_run = _make_run(outputs={"error": describe_run_error(httpx.ReadTimeout("slow"))})

    result = await wrapped(failed_run, None)

    assert called is False
    by_key = {r.key: r for r in result["results"]}  # type: ignore[index]
    assert by_key["intact"].score == 0
    assert by_key["share"].score is None
    assert by_key["count"].score is None
    assert by_key["share"].value is None
    assert "Not measured" in (by_key["share"].comment or "")
    assert by_key["share"].extra is not None
    assert by_key["share"].extra["failed_run"] is True


async def test_measurement_only_evaluator_gives_no_zero_on_failed_run() -> None:
    @declare_feedback_keys(measurements=("cost",))
    def cost(outputs: dict[str, Any]) -> EvaluationResult:
        return EvaluationResult(key="cost", score=outputs["cost"])

    failed_run = _make_run(outputs={"error": describe_run_error(httpx.ReadTimeout("slow"))})

    result = await wrap_evaluator_for_failed_runs(cost)(failed_run, None)

    assert isinstance(result, EvaluationResult)
    assert (result.key, result.score) == ("cost", None)


def test_evaluator_that_handles_failed_runs_is_not_wrapped() -> None:
    @declare_feedback_keys(scores=("run_completed",), handles_failed_runs=True)
    def run_health(outputs: dict[str, Any]) -> EvaluationResult:
        return EvaluationResult(key="run_completed", score=0)

    assert wrap_evaluator_for_failed_runs(run_health) is run_health
    assert handles_failed_runs(run_health) is True
    assert declared_keys(run_health) == (("run_completed",), ())


def test_undeclared_evaluator_has_no_declared_keys() -> None:
    def plain(outputs: dict[str, Any]) -> bool:
        return True

    assert declared_keys(plain) == ((), ())
    assert handles_failed_runs(plain) is False

"""export_experiment: one row per run, every feedback kept, gaps reported, stable output.

Baseline: existing behavior of `evals.tools.export_experiment` (see `docs/evals.md`).
"""

from __future__ import annotations

from datetime import UTC, datetime
from typing import TYPE_CHECKING, Any
from uuid import UUID, uuid4

import pytest
from evals.tools import export_experiment as ex
from evals.tools._common import EXIT_INCOMPLETE, EXIT_OK, write_jsonl_if_changed
from langsmith import schemas
from langsmith.types.datasets.experiment_run_query_response import ExperimentRunQueryResponse
from langsmith.types.run import Run

if TYPE_CHECKING:
    from collections.abc import AsyncIterator
    from pathlib import Path

_EXP = {
    "id": "exp-1",
    "name": "e2e-baseline-v1",
    "dataset_id": "ds-1",
    "start_time": None,
    "end_time": None,
    "metadata": {"git": {"commit": "abc"}},
}


def _run(run_id: str, example_id: str, *, start: str = "2026-12-15T10:00:00", **extra: Any) -> dict:
    return {
        "id": run_id,
        "reference_example_id": example_id,
        "status": "SUCCESS",
        "error": None,
        "start_time": start,
        "end_time": start,
        "latency_seconds": 120.0,
        "trace_id": run_id,
        "inputs": {"question": f"q-{example_id}"},
        "outputs": {
            "error": None,
            "final_report": "# R",
            "total_cost_usd": 0.5,
            "usage_by_node": {"write_report": {"cost_usd": 0.5}},
        },
        **extra,
    }


def _feedback(
    run_id: str,
    key: str,
    score: float | bool | None,
    comment: str | None = None,
    *,
    error: bool = False,
) -> dict:
    return {
        "id": f"fb-{run_id}-{key}",
        "run_id": run_id,
        "key": key,
        "score": score,
        "value": None,
        "comment": comment,
        "correction": None,
        "feedback_source": {"type": "model", "metadata": {"__run": {"run_id": f"eval-{key}"}}},
        "extra": {"error": error},
        "created_at": "2026-12-15T11:00:00",
    }


def _fetched(**overrides: Any) -> ex.FetchedExperiment:
    base: dict[str, Any] = {
        "experiment": _EXP,
        "dataset_examples": [
            {"id": "ex-b", "inputs": {"question": "q-ex-b"}, "outputs": {"rubric": "b"}},
            {"id": "ex-a", "inputs": {"question": "q-ex-a"}, "outputs": {"rubric": "a"}},
        ],
        "examples_with_runs": [
            {"id": "ex-b", "runs": [_run("run-b", "ex-b")]},
            {"id": "ex-a", "runs": [_run("run-a", "ex-a")]},
        ],
        "run_feedback": [
            _feedback("run-b", "run_completed", True),
            _feedback("run-a", "run_completed", True, comment="ok"),
            _feedback("run-a", "coverage", 0.5),
            _feedback("run-b", "coverage", 1.0),
        ],
        "summary_feedback": [],
    }
    base.update(overrides)
    return ex.FetchedExperiment(**base)


def _build(fetched: ex.FetchedExperiment) -> tuple[dict, list[dict], Any]:
    return ex.build_export(fetched, exported_at="2026-12-15T12:00:00+00:00", ls_version="0.16.12")


def test_complete_experiment_exports_sorted_rows_with_feedback_and_summary() -> None:
    header, records, check = _build(_fetched())

    assert header["schema_version"] == ex.SCHEMA_VERSION
    assert header["langsmith_version"] == "0.16.12"
    assert header["experiment"]["metadata"] == {"git": {"commit": "abc"}}
    runs = [r for r in records if r["record"] == "run"]
    assert [(r["example_id"], r["rep"]) for r in runs] == [("ex-a", 0), ("ex-b", 0)]
    first = runs[0]
    assert first["reference_outputs"] == {"rubric": "a"}
    assert first["status"] == "success"
    assert [(fb["key"], fb["score"], fb["comment"]) for fb in first["feedback"]] == [
        ("coverage", 0.5, None),
        ("run_completed", True, "ok"),
    ]
    assert first["usage_by_node"] == {"write_report": {"cost_usd": 0.5}}
    assert first["feedback"][0]["evaluator_run_id"] == "eval-coverage"
    assert first["feedback"][0]["evaluator_error"] is False
    summary = records[-1]
    assert summary["record"] == "summary"
    assert summary["feedback_means"] == {
        "coverage": {"n": 2, "mean": 0.75},
        "run_completed": {"n": 2, "mean": 1.0},
    }
    assert summary["agent_cost_usd"] == 1.0
    assert check.counts["expected_runs"] == check.counts["exported_runs"] == 2
    assert check.warnings == []
    assert check.exit_code(allow_partial=False) == EXIT_OK


def test_errors_missing_runs_and_missing_feedback_are_exported_and_reported() -> None:
    crashed = _run("run-a", "ex-a", error="TimeoutError: provider", status="ERROR")
    crashed["outputs"] = None
    fetched = _fetched(
        dataset_examples=[
            {"id": "ex-a", "inputs": {}, "outputs": None},
            {"id": "ex-b", "inputs": {"question": "q-ex-b"}, "outputs": None},
        ],
        examples_with_runs=[{"id": "ex-a", "runs": [crashed]}, {"id": "ex-b", "runs": []}],
        run_feedback=[],
    )
    agent_failed = _fetched(
        run_feedback=[_feedback("run-a", "coverage", 0.0)],
    )
    agent_failed.examples_with_runs[1]["runs"][0]["outputs"]["error"] = {"type": "KeyError"}

    _, records, check = _build(fetched)
    _, records_2, check_2 = _build(agent_failed)

    run = next(r for r in records if r["record"] == "run")
    assert run["error"] == "TimeoutError: provider"
    assert run["outputs"] is None
    assert run["usage_note"] is not None
    missing = [r for r in records if r["record"] == "missing_run"]
    assert missing == [
        {"record": "missing_run", "example_id": "ex-b", "rep": 0, "inputs": {"question": "q-ex-b"}}
    ]
    assert any("ex-b" in w and "expected 1" in w for w in check.warnings)
    assert records[-1]["errored_runs"] == 1
    assert check.exit_code(allow_partial=False) == EXIT_INCOMPLETE
    assert check.exit_code(allow_partial=True) == EXIT_OK

    assert records_2[-1]["errored_runs"] == 1
    assert any("'coverage' missing on 1 run(s): ['run-b']" in w for w in check_2.warnings)


def test_summary_reports_error_rate_and_separates_environment_errors() -> None:
    env_fail = _run("run-env", "ex-a", error="TimeoutError: provider timed out", status="ERROR")
    env_fail["outputs"] = None
    agent_fail = _run("run-agent", "ex-b")
    agent_fail["outputs"]["error"] = {
        "type": "KeyError",
        "message": "missing",
        "category": "internal",
        "is_environment": False,
        "is_transient": False,
    }
    ok_run = _run("run-ok", "ex-c")
    fetched = _fetched(
        dataset_examples=[
            {"id": "ex-a", "inputs": {}, "outputs": None},
            {"id": "ex-b", "inputs": {}, "outputs": None},
            {"id": "ex-c", "inputs": {}, "outputs": None},
        ],
        examples_with_runs=[
            {"id": "ex-a", "runs": [env_fail]},
            {"id": "ex-b", "runs": [agent_fail]},
            {"id": "ex-c", "runs": [ok_run]},
        ],
        run_feedback=[],
    )

    _, records, _ = _build(fetched)

    summary = records[-1]
    assert summary["errored_runs"] == 2
    assert summary["environment_errored_runs"] == 1
    assert summary["agent_errored_runs"] == 1
    assert summary["error_rate"] == 0.666667


def test_repetitions_are_numbered_by_start_time() -> None:
    fetched = _fetched(
        experiment={**_EXP, "metadata": {"num_repetitions": 2}},
        dataset_examples=[{"id": "ex-a", "inputs": {}, "outputs": None}],
        examples_with_runs=[
            {
                "id": "ex-a",
                "runs": [
                    _run("run-late", "ex-a", start="2026-12-15T10:05:00"),
                    _run("run-early", "ex-a", start="2026-12-15T10:00:00"),
                ],
            }
        ],
        run_feedback=[],
    )

    header, records, check = _build(fetched)

    assert [(r["run_id"], r["rep"]) for r in records if r["record"] == "run"] == [
        ("run-early", 0),
        ("run-late", 1),
    ]
    assert header["expected_repetitions"] == 2
    assert check.warnings == []


def test_unknown_repetitions_with_several_runs_is_flagged() -> None:
    fetched = _fetched(
        dataset_examples=[{"id": "ex-a", "inputs": {}, "outputs": None}],
        examples_with_runs=[
            {"id": "ex-a", "runs": [_run("r1", "ex-a"), _run("r2", "ex-a", start="2026-12-15T11")]}
        ],
        run_feedback=[],
    )

    _, _, check = _build(fetched)

    assert any("num_repetitions is not in the experiment metadata" in w for w in check.warnings)


def test_same_data_twice_leaves_file_byte_identical(tmp_path: Path) -> None:
    path = tmp_path / "exp.jsonl"
    header, records, _ = _build(_fetched())

    assert write_jsonl_if_changed(path, header=header, records=records) is True
    first = path.read_bytes()
    later = {**header, "exported_at": "2026-12-16T09:00:00+00:00"}
    assert write_jsonl_if_changed(path, header=later, records=records) is False
    assert path.read_bytes() == first

    changed = [*records[:-1], {**records[-1], "runs": 99}]
    assert write_jsonl_if_changed(path, header=later, records=changed) is True
    assert path.read_bytes() != first


class _FakeExperimentRuns:
    def __init__(self, items: list[ExperimentRunQueryResponse]) -> None:
        self.items = items
        self.calls: list[tuple[str, dict[str, Any]]] = []

    async def _iterate(self) -> AsyncIterator[ExperimentRunQueryResponse]:
        for item in self.items:
            yield item

    def query(self, dataset_id: str, **kwargs: Any) -> AsyncIterator[ExperimentRunQueryResponse]:
        self.calls.append((dataset_id, kwargs))
        return self._iterate()


class _FakeClient:
    def __init__(self, *, dataset_id: UUID | None) -> None:
        self.project_id = uuid4()
        self.dataset_id = dataset_id
        example_id = uuid4()
        run_id = uuid4()
        self.run_id = run_id
        self.example = schemas.Example(id=example_id, inputs={"question": "q"}, outputs={"r": 1})
        self.datasets = type("Datasets", (), {})()
        self.datasets.experiment_runs = _FakeExperimentRuns(
            [
                ExperimentRunQueryResponse(
                    id=str(example_id),
                    runs=[
                        Run(
                            id=str(run_id),
                            reference_example_id=str(example_id),
                            status="SUCCESS",
                            outputs={"error": None, "total_cost_usd": 0.1},
                        )
                    ],
                )
            ]
        )
        self.example_calls: list[dict[str, Any]] = []
        self.feedback_calls: list[dict[str, Any]] = []

    def read_project(self, *, project_name: str) -> schemas.TracerSession:
        return schemas.TracerSession(
            id=self.project_id,
            name=project_name,
            tenant_id=uuid4(),
            reference_dataset_id=self.dataset_id,
            start_time=datetime(2026, 12, 15, tzinfo=UTC),
            extra={"metadata": {"dataset_version": "2026-12-15T09:00:00", "num_repetitions": 1}},
        )

    def list_examples(self, **kwargs: Any) -> list[schemas.Example]:
        self.example_calls.append(kwargs)
        return [self.example]

    def list_feedback(self, **kwargs: Any) -> list[schemas.Feedback]:
        self.feedback_calls.append(kwargs)
        if kwargs.get("level") == "session":
            return []
        now = datetime(2026, 12, 15, 11, tzinfo=UTC)
        return [
            schemas.Feedback(
                id=uuid4(),
                created_at=now,
                modified_at=now,
                run_id=self.run_id,
                trace_id=self.run_id,
                key="run_completed",
                score=1,
            )
        ]


async def test_fetch_reads_dataset_version_runs_and_both_feedback_levels(tmp_path: Path) -> None:
    client = _FakeClient(dataset_id=uuid4())

    path, check, written = await ex.run_export(client, "exp", exports_dir=tmp_path)  # type: ignore[arg-type]

    assert written is True
    assert path == tmp_path / "exp.jsonl"
    assert check.warnings == []
    assert client.example_calls[0]["as_of"] == "2026-12-15T09:00:00"
    dataset_id, kwargs = client.datasets.experiment_runs.calls[0]
    assert dataset_id == str(client.dataset_id)
    assert kwargs["experiment_ids"] == [str(client.project_id)]
    assert "OUTPUTS" in kwargs["selects"]
    assert [call["level"] for call in client.feedback_calls] == ["run", "session"]
    assert all(call["session"] == [str(client.project_id)] for call in client.feedback_calls)


async def test_dry_run_writes_nothing(tmp_path: Path) -> None:
    client = _FakeClient(dataset_id=uuid4())

    path, _, written = await ex.run_export(client, "exp", dry_run=True, exports_dir=tmp_path)  # type: ignore[arg-type]

    assert written is False
    assert not path.exists()


async def test_tracing_project_is_refused() -> None:
    client = _FakeClient(dataset_id=None)

    with pytest.raises(ValueError, match="not a dataset experiment"):
        await ex.fetch_experiment(client, "agent-traces")  # type: ignore[arg-type]


def test_evaluator_errors_are_kept_counted_and_reported() -> None:
    fetched = _fetched(
        run_feedback=[
            _feedback("run-a", "coverage", 1.0),
            _feedback("run-b", "coverage", None, comment="KeyError('x')", error=True),
        ]
    )

    _, records, check = _build(fetched)

    run_b = next(r for r in records if r.get("run_id") == "run-b")
    assert run_b["feedback"][0]["comment"] == "KeyError('x')"
    assert run_b["feedback"][0]["evaluator_error"] is True
    assert records[-1]["evaluator_errors"] == 1
    assert records[-1]["feedback_means"]["coverage"] == {"n": 1, "mean": 1.0}
    assert any("1 evaluator error(s)" in w and "run-b" in w for w in check.warnings)
    assert check.exit_code(allow_partial=False) == EXIT_INCOMPLETE


@pytest.mark.parametrize(
    ("record", "expected"),
    [
        pytest.param({"total_cost_usd": 0.5}, 0.5, id="made-without-policy"),
        pytest.param({"total_cost_usd": 0.5, "retry_cost_usd": 0.0}, 0.5, id="no-retry"),
        pytest.param({"total_cost_usd": 0.5, "retry_cost_usd": 0.2}, 0.7, id="retried"),
        pytest.param({"total_cost_usd": 0.5, "retry_cost_usd": None}, None, id="retry-unknown"),
        pytest.param({"total_cost_usd": None, "retry_cost_usd": 0.2}, None, id="final-unknown"),
    ],
)
def test_run_cost_includes_retried_attempts(record: dict[str, Any], expected: float | None) -> None:
    assert ex.run_cost_usd(record) == expected


def test_export_keeps_retry_cost_per_run() -> None:
    run = _run("r1", "e1")
    run["outputs"]["retry_cost_usd"] = 0.25
    _, records, _ = _build(
        _fetched(
            dataset_examples=[{"id": "e1", "inputs": {}}],
            examples_with_runs=[{"id": "e1", "runs": [run]}],
            run_feedback=[],
        )
    )

    run_record = next(r for r in records if r["record"] == "run")
    summary = next(r for r in records if r["record"] == "summary")
    assert run_record["retry_cost_usd"] == 0.25
    assert summary["agent_cost_usd"] == 0.75


def test_judge_verdicts_keep_their_cost_and_are_totalled_apart_from_agent_cost() -> None:
    judged = _feedback("run-a", "groundedness", 1)
    judged["extra"] = {"judge_prompt": "groundedness@v1:abc", "judge_cost_usd": 0.0015}
    judged_b = _feedback("run-b", "groundedness", 0)
    judged_b["extra"] = {"judge_prompt": "groundedness@v1:abc", "judge_cost_usd": 0.0005}
    fetched = _fetched(
        run_feedback=[*_fetched().run_feedback, judged, judged_b],
    )

    _, records, _ = _build(fetched)

    summary = next(r for r in records if r["record"] == "summary")
    run_a = next(r for r in records if r["record"] == "run" and r["run_id"] == "run-a")
    groundedness = next(fb for fb in run_a["feedback"] if fb["key"] == "groundedness")
    code_check = next(fb for fb in run_a["feedback"] if fb["key"] == "coverage")
    assert groundedness["judge_prompt"] == "groundedness@v1:abc"
    assert groundedness["judge_cost_usd"] == 0.0015
    assert code_check["judge_prompt"] is None
    assert summary["judge_verdicts"] == 2
    assert summary["judge_cost_usd"] == 0.002
    assert summary["agent_cost_usd"] == 1.0  # 2 runs x $0.5, judge cost not mixed in


def test_judge_cost_total_is_unknown_when_any_verdict_has_none() -> None:
    assert ex.judge_cost_usd([]) == 0.0
    assert ex.judge_cost_usd([{"judge_cost_usd": 0.001}, {"judge_cost_usd": None}]) is None


def test_simulated_user_cost_is_totalled_only_over_runs_that_record_it() -> None:
    assert ex.sim_user_cost_summary([{"has_sim_user_cost": False}]) == {}
    assert ex.sim_user_cost_summary(
        [
            {"has_sim_user_cost": True, "sim_user_cost_usd": 0.0002},
            {"has_sim_user_cost": True, "sim_user_cost_usd": 0.0},
            {"has_sim_user_cost": False, "sim_user_cost_usd": None},
        ]
    ) == {"sim_user_cost_usd": 0.0002}
    assert ex.sim_user_cost_summary([{"has_sim_user_cost": True, "sim_user_cost_usd": None}]) == {
        "sim_user_cost_usd": None
    }

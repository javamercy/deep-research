"""Runner: gates block before any write, exact experiment names, metadata on the experiment.

Baseline: APPROACH §7 (runner, naming, metadata) and §5 Gate 1.
"""

from __future__ import annotations

import subprocess
from datetime import date
from typing import TYPE_CHECKING, Any
from uuid import UUID

import pytest
from evals import run as runner
from evals.datasets import DatasetExample, derive_example_uuid
from evals.e2e.suite import E2ETaskInputs, build_e2e_spec
from evals.lint import DatasetRules
from evals.providers import eval_openrouter_provider, route_eval_model
from evals.spec import EvalSpec
from langsmith import schemas

from delve_anything.configuration import Configuration

if TYPE_CHECKING:
    from pathlib import Path

DATASET_ID = UUID("00000000-0000-4000-8000-000000000002")


def _example(eid: str, question: str) -> DatasetExample:
    return DatasetExample(
        id=eid, inputs={"task_id": eid, "question": question, "as_of": "2026-12-15"}
    )


LOCAL = [
    _example("alpha", "How did EU rules on general purpose AI change in 2025?"),
    _example("beta", "Compare grid battery chemistries by cost and lifetime."),
]


class _Client:
    def __init__(self, *, remote: list[DatasetExample] | None, projects: list[str] = ()) -> None:
        self.remote = remote
        self.projects = list(projects)
        self.created: list[dict[str, Any]] = []
        self.example_queries: list[dict[str, Any]] = []

    def has_dataset(self, *, dataset_name: str) -> bool:
        return self.remote is not None

    def read_dataset(self, *, dataset_name: str) -> schemas.Dataset:
        return schemas.Dataset(id=DATASET_ID, name=dataset_name, created_at="2026-12-15T00:00:00Z")

    def list_examples(self, **kwargs: Any) -> list[schemas.Example]:
        self.example_queries.append(kwargs)
        rows = [
            schemas.Example(
                id=derive_example_uuid(DATASET_ID, e.id),
                dataset_id=DATASET_ID,
                inputs=e.inputs,
                metadata={"dataset_split": ["base"]},
            )
            for e in self.remote or []
        ]
        if kwargs.get("example_ids"):
            rows = [row for row in rows if row.id in set(kwargs["example_ids"])]
        return rows

    def list_projects(self, *, name_contains: str) -> list[schemas.TracerSession]:
        return [
            schemas.TracerSession(
                id=UUID(int=i + 1),
                name=name,
                tenant_id=UUID(int=99),
                reference_dataset_id=DATASET_ID,
            )
            for i, name in enumerate(self.projects)
            if name_contains in name
        ]

    def create_project(self, name: str, **kwargs: Any) -> schemas.TracerSession:
        self.created.append({"name": name, **kwargs})
        return schemas.TracerSession(
            id=UUID(int=500), name=name, tenant_id=UUID(int=99), reference_dataset_id=DATASET_ID
        )


@pytest.fixture
def repo(tmp_path: Path) -> Path:
    path = tmp_path / "repo"
    path.mkdir()
    for args in (
        ["init", "-q"],
        ["config", "user.email", "t@example.com"],
        ["config", "user.name", "t"],
        ["commit", "-q", "--allow-empty", "-m", "i"],
    ):
        subprocess.run(["git", *args], cwd=path, check=True, capture_output=True)
    return path


def _spec(tmp_path: Path, rows: list[DatasetExample], targets: list[str]) -> EvalSpec:
    path = tmp_path / "tasks.jsonl"
    path.write_text("".join(row.model_dump_json() + "\n" for row in rows), encoding="utf-8")

    def build_target(name: str) -> Any:
        targets.append(name)

        async def target(inputs: dict[str, Any]) -> dict[str, Any]:
            return inputs

        return target

    return EvalSpec(
        name="e2e",
        description="test suite",
        dataset_name="e2e-tasks",
        dataset_path=path,
        rules=DatasetRules(input_model=E2ETaskInputs, text_fields=("question",)),
        build_target=build_target,
        repetitions=2,
        search_cache_version="v1",
    )


@pytest.fixture
def evaluate_calls(monkeypatch: pytest.MonkeyPatch) -> list[dict[str, Any]]:
    calls: list[dict[str, Any]] = []

    async def fake_aevaluate(target: Any, **kwargs: Any) -> None:
        calls.append({"target": target, **kwargs})

    monkeypatch.setattr(runner, "aevaluate", fake_aevaluate)
    return calls


async def test_run_creates_the_exact_next_name_with_metadata(
    tmp_path: Path, repo: Path, evaluate_calls: list[dict[str, Any]]
) -> None:
    targets: list[str] = []
    client = _Client(
        remote=LOCAL,
        projects=["e2e-baseline-v1", "e2e-baseline-v3-copy", "e2e-baseline-v2", "e2e-fix-v7"],
    )

    code = await runner.run_suite(
        client, _spec(tmp_path, LOCAL, targets), kind="baseline", repo=repo
    )  # type: ignore[arg-type]

    assert code == 0
    created = client.created[0]
    assert created["name"] == "e2e-baseline-v3"
    assert created["reference_dataset_id"] == DATASET_ID
    assert (created["num_examples"], created["num_repetitions"]) == (2, 2)
    meta = created["metadata"]
    assert (meta["suite"], meta["kind"], meta["version"]) == ("e2e", "baseline", 3)
    assert meta["num_repetitions"] == 2
    assert meta["search_cache_version"] == "v1"
    assert meta["git"]["dirty"] is False
    assert targets == ["e2e-baseline-v3"]
    call = evaluate_calls[0]
    assert call["experiment"].name == "e2e-baseline-v3"
    assert "experiment_prefix" not in call
    assert len(call["data"]) == 2
    assert call["num_repetitions"] == 2


async def test_dry_run_creates_nothing(
    tmp_path: Path,
    repo: Path,
    evaluate_calls: list[dict[str, Any]],
    capsys: pytest.CaptureFixture[str],
) -> None:
    client = _Client(remote=LOCAL)

    code = await runner.run_suite(  # type: ignore[arg-type]
        client, _spec(tmp_path, LOCAL, []), kind="fix", dry_run=True, repo=repo
    )

    out = capsys.readouterr().out
    assert code == 0
    assert "experiment: e2e-fix-v1 | examples: 2 | reps: 2 | runs: 4" in out
    assert '"prompts_hash"' in out
    assert client.created == []
    assert evaluate_calls == []


@pytest.mark.parametrize(
    ("configuration", "warned"),
    [
        (route_eval_model(Configuration()), False),
        (Configuration(default_model="openai:gpt-6-luna"), True),
    ],
)
async def test_dry_run_warns_only_when_openrouter_routing_is_unconstrained(
    tmp_path: Path,
    repo: Path,
    evaluate_calls: list[dict[str, Any]],
    capsys: pytest.CaptureFixture[str],
    configuration: Configuration,
    warned: bool,
) -> None:
    spec = _spec(tmp_path, LOCAL, []).model_copy(update={"configuration": configuration})

    await runner.run_suite(  # type: ignore[arg-type]
        _Client(remote=LOCAL), spec, kind="fix", dry_run=True, repo=repo
    )

    assert ("OpenRouter routing is not constrained" in capsys.readouterr().out) is warned


@pytest.mark.parametrize(
    ("remote", "rows", "kwargs", "message"),
    [
        (LOCAL, [*LOCAL, _example("bad", "  ")], {}, "dataset lint found"),
        (None, LOCAL, {}, "is not in LangSmith"),
        (LOCAL[:1], LOCAL, {}, "differs from"),
        (LOCAL, LOCAL, {"example_ids": ["alpha", "zeta"]}, "found 1 of 2"),
        (LOCAL, LOCAL, {"splits": ["dev"]}, "not in ['base']"),
        (LOCAL, LOCAL, {"kind": "adhoc"}, "kind 'adhoc'"),
    ],
)
async def test_gates_block_before_anything_is_created(
    tmp_path: Path,
    repo: Path,
    evaluate_calls: list[dict[str, Any]],
    capsys: pytest.CaptureFixture[str],
    remote: list[DatasetExample] | None,
    rows: list[DatasetExample],
    kwargs: dict[str, Any],
    message: str,
) -> None:
    client = _Client(remote=remote)
    kind = kwargs.pop("kind", "baseline")

    code = await runner.run_suite(  # type: ignore[arg-type]
        client, _spec(tmp_path, rows, []), kind=kind, repo=repo, **kwargs
    )

    assert code == runner.EXIT_BLOCKED
    assert message in capsys.readouterr().out
    assert client.created == []
    assert evaluate_calls == []


async def test_sync_check_uses_the_tagged_version(
    tmp_path: Path, repo: Path, evaluate_calls: list[dict[str, Any]]
) -> None:
    client = _Client(remote=LOCAL)
    spec = _spec(tmp_path, LOCAL, []).model_copy(update={"dataset_tag": "v0"})

    await runner.run_suite(client, spec, kind="baseline", dry_run=True, repo=repo)  # type: ignore[arg-type]

    assert all(query["as_of"] == "v0" for query in client.example_queries)


def test_e2e_suite_is_registered_and_wired() -> None:
    spec = build_e2e_spec()

    assert runner.SUITES["e2e"]().name == "e2e"
    assert spec.rules.splits == ("base",)
    assert spec.configuration is not None
    assert (
        spec.configuration.writer_llm_config.model == "openrouter:deepseek/deepseek-v4.1-flash-1214"
    )
    assert (
        spec.configuration.writer_llm_config.provider_kwargs["openrouter_provider"]
        == eval_openrouter_provider()
    )
    assert spec.search_cache_version == "v1"
    assert spec.simulated_user is not None
    assert spec.simulated_user["openrouter_provider"]["order"] == ["pearl-research/fp8"]
    assert spec.max_budget_usd is not None and spec.max_budget_usd > 0
    assert spec.fallback_cost_per_run_usd is not None and spec.fallback_cost_per_run_usd > 0
    assert E2ETaskInputs.model_validate(
        {"task_id": "t", "question": "q", "as_of": "2026-12-15"}
    ).as_of == date(2026, 12, 15)


async def test_budget_hard_stop_blocks_before_experiment_creation(
    tmp_path: Path,
    repo: Path,
    evaluate_calls: list[dict[str, Any]],
    capsys: pytest.CaptureFixture[str],
) -> None:
    client = _Client(remote=LOCAL)
    spec = _spec(tmp_path, LOCAL, []).model_copy(
        update={"fallback_cost_per_run_usd": 0.50, "max_budget_usd": 1.00}
    )

    code = await runner.run_suite(  # type: ignore[arg-type]
        client, spec, kind="baseline", repo=repo, exports_dir=tmp_path / "exports"
    )

    out = capsys.readouterr().out
    assert code == runner.EXIT_BLOCKED
    assert "exceeds budget" in out
    assert client.created == []
    assert evaluate_calls == []


async def test_budget_blocks_when_cost_is_unknown_and_limit_is_set(
    tmp_path: Path,
    repo: Path,
    evaluate_calls: list[dict[str, Any]],
    capsys: pytest.CaptureFixture[str],
) -> None:
    client = _Client(remote=LOCAL)

    code = await runner.run_suite(  # type: ignore[arg-type]
        client,
        _spec(tmp_path, LOCAL, []),
        kind="baseline",
        max_budget_usd=2.0,
        repo=repo,
        exports_dir=tmp_path / "exports",
    )

    out = capsys.readouterr().out
    assert code == runner.EXIT_BLOCKED
    assert "without a cost estimate" in out
    assert client.created == []
    assert evaluate_calls == []


async def test_runner_attaches_error_rate_summary_and_wraps_evaluators_for_failed_runs(
    tmp_path: Path,
    repo: Path,
    evaluate_calls: list[dict[str, Any]],
) -> None:
    from datetime import UTC, datetime

    from evals.failures import error_rate_summary_evaluator
    from langsmith.evaluation import EvaluationResult

    def check_ok(outputs: dict[str, Any]) -> EvaluationResult:
        return EvaluationResult(key="check_ok", score=1)

    spec = _spec(tmp_path, LOCAL, []).model_copy(update={"evaluators": (check_ok,)})
    client = _Client(remote=LOCAL)

    code = await runner.run_suite(  # type: ignore[arg-type]
        client, spec, kind="baseline", repo=repo, exports_dir=tmp_path / "exports"
    )

    assert code == 0
    call = evaluate_calls[0]
    assert error_rate_summary_evaluator in call["summary_evaluators"]
    failed_run = schemas.Run(
        id=DATASET_ID,
        name="target",
        run_type="chain",
        start_time=datetime.now(UTC),
        inputs={},
        outputs={"error": {"type": "TimeoutError", "message": "slow"}},
    )
    score = await call["evaluators"][0](failed_run, None)
    assert score.score == 0
    assert score.extra["failed_run"] is True
    assert score.extra["is_environment_error"] is True


async def test_runner_estimates_from_matching_exports_and_reserves_mean_cost(
    tmp_path: Path,
    repo: Path,
    evaluate_calls: list[dict[str, Any]],
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    from evals.budget import BudgetGuard
    from evals.metadata import configuration_hash
    from evals.tools._common import write_jsonl_if_changed
    from evals.tools.export_experiment import FetchedExperiment, build_export

    from delve_anything.configuration import Configuration

    configuration = Configuration(as_of=date(2026, 12, 15))
    exports_dir = tmp_path / "exports"

    def write_export(name: str, cost: float, config_hash: str | None) -> None:
        run = {
            "id": f"run-{name}",
            "reference_example_id": f"ex-{name}",
            "status": "SUCCESS",
            "start_time": "2026-12-15T10:00:00",
            "outputs": {"error": None, "total_cost_usd": cost},
        }
        fetched = FetchedExperiment(
            experiment={
                "id": name,
                "name": name,
                "dataset_id": "ds",
                "start_time": "2026-12-15T09:00:00+00:00",
                "end_time": None,
                "metadata": {"suite": "e2e", "configuration_hash": config_hash},
            },
            dataset_examples=[{"id": run["reference_example_id"], "inputs": {}}],
            examples_with_runs=[{"id": run["reference_example_id"], "runs": [run]}],
        )
        header, records, _ = build_export(fetched, exported_at="t", ls_version="0.16.12")
        write_jsonl_if_changed(exports_dir / f"{name}.jsonl", header=header, records=records)

    write_export("e2e-baseline-v1", 0.30, configuration_hash(configuration))
    write_export("e2e-smoke-v1", 0.05, "other-config")

    guards: list[dict[str, Any]] = []

    def capture_guard(**kwargs: Any) -> BudgetGuard:
        guards.append(kwargs)
        return BudgetGuard(**kwargs)

    monkeypatch.setattr(runner, "BudgetGuard", capture_guard)
    spec = _spec(tmp_path, LOCAL, []).model_copy(
        update={"configuration": configuration, "max_budget_usd": 6.0}
    )

    code = await runner.run_suite(  # type: ignore[arg-type]
        _Client(remote=LOCAL), spec, kind="baseline", repo=repo, exports_dir=exports_dir
    )

    out = capsys.readouterr().out
    assert code == 0
    assert "from 1 exported run(s) with this configuration" in out
    assert guards == [{"max_budget_usd": 6.0, "reserve_per_run_usd": 0.3}]


async def test_runner_records_judge_and_simulated_user_in_experiment_metadata(
    tmp_path: Path, repo: Path, evaluate_calls: list[dict[str, Any]]
) -> None:
    spec = _spec(tmp_path, LOCAL, []).model_copy(
        update={
            "judge": {"model": "openrouter:anthropic/claude-haiku-5.5"},
            "simulated_user": {"model": "openrouter:tencent/hy4-flash"},
        }
    )
    client = _Client(remote=LOCAL)

    code = await runner.run_suite(client, spec, kind="baseline", repo=repo)  # type: ignore[arg-type]

    assert code == 0
    meta = client.created[0]["metadata"]
    assert meta["judge"] == {"model": "openrouter:anthropic/claude-haiku-5.5"}
    assert meta["simulated_user"] == {"model": "openrouter:tencent/hy4-flash"}

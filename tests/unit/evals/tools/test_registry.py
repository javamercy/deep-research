"""registry: one EXPERIMENTS.md row per exported experiment, idempotent append, error rate shown.

Baseline: existing behavior of `evals.tools.registry` (experiment registry, error rate, environment errors).
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from evals.tools import registry
from evals.tools._common import EXIT_INCOMPLETE, EXIT_OK, Completeness, write_jsonl_if_changed
from evals.tools.export_experiment import FetchedExperiment, build_export
from evals.tools.spend import ExportData, read_export

if TYPE_CHECKING:
    from pathlib import Path

    import pytest


def _run(
    run_id: str,
    *,
    cost: float | None = 0.25,
    agent_error: dict[str, Any] | None = None,
    error: str | None = None,
) -> dict[str, Any]:
    return {
        "id": run_id,
        "reference_example_id": f"ex-{run_id}",
        "status": "ERROR" if error else "SUCCESS",
        "error": error,
        "start_time": "2026-12-15T10:00:00",
        "outputs": {
            "error": agent_error,
            "total_cost_usd": cost,
            "usage_by_node": {"write_report": {"cost_usd": cost}},
        },
    }


def _feedback(run_id: str, key: str, score: float) -> dict[str, Any]:
    return {
        "id": f"fb-{run_id}-{key}",
        "run_id": run_id,
        "key": key,
        "score": score,
        "value": None,
        "comment": None,
        "correction": None,
        "feedback_source": {"type": "model", "metadata": {}},
        "extra": {"error": False},
        "created_at": "2026-12-15T10:05:00",
    }


def _export(
    tmp_path: Path,
    name: str,
    runs: list[dict[str, Any]],
    *,
    feedback: list[dict[str, Any]] = (),
    dirty: bool = False,
    pipeline: dict[str, bool] | None = None,
) -> ExportData:
    fetched = FetchedExperiment(
        experiment={
            "id": f"exp-{name}",
            "name": name,
            "dataset_id": "ds-1",
            "start_time": "2026-12-15T09:00:00+00:00",
            "end_time": None,
            "metadata": {
                "suite": "e2e",
                "kind": "baseline",
                "git": {"sha": "02185f8abcdef1234", "branch": "main", "dirty": dirty},
                "pipeline": pipeline,
            },
        },
        dataset_examples=[{"id": run["reference_example_id"], "inputs": {}} for run in runs],
        examples_with_runs=[{"id": run["reference_example_id"], "runs": [run]} for run in runs],
        run_feedback=list(feedback),
    )
    header, records, _ = build_export(fetched, exported_at="t", ls_version="0.16.12")
    path = tmp_path / f"{name}.jsonl"
    write_jsonl_if_changed(path, header=header, records=records)
    return read_export(path)


def test_registry_row_formats_sha_error_rate_metrics_and_cost(tmp_path: Path) -> None:
    export = _export(
        tmp_path,
        "e2e-baseline-v1",
        [
            _run("a", cost=0.30),
            _run(
                "b",
                cost=0.10,
                agent_error={
                    "type": "ReadTimeout",
                    "message": "slow",
                    "category": "timeout",
                    "is_environment": True,
                    "is_transient": True,
                },
            ),
        ],
        feedback=[
            _feedback("a", "grounded", 1.0),
            _feedback("b", "grounded", 0.0),
            _feedback("a", "citation", 1.0),
            _feedback("b", "citation", 0.0),
        ],
        dirty=True,
    )
    check = Completeness()

    row = registry.registry_row(export, check, verdict="baseline set")

    assert row["date"] == "2026-12-15"
    assert row["experiment"] == "e2e-baseline-v1"
    assert row["kind"] == "baseline"
    assert row["node"] == "e2e"
    assert row["sha"] == "02185f8*"
    assert row["error_rate"] == "1/2 (50%, 1 env)"
    assert row["key_metrics"] == "citation=0.50, grounded=0.50"
    assert row["cost"] == "$0.4000"
    assert row["verdict"] == "baseline set"
    assert check.warnings == []
    assert registry.markdown_row(row) == (
        "| 2026-12-15 | e2e-baseline-v1 | baseline | e2e | `02185f8*` "
        "| 1/2 (50%, 1 env) | citation=0.50, grounded=0.50 | $0.4000 | baseline set |"
    )


def test_registry_row_warns_on_missing_cost_and_handles_collection_run_without_metrics(
    tmp_path: Path,
) -> None:
    export = _export(tmp_path, "e2e-baseline-v1", [_run("a", cost=None)])
    check = Completeness()

    row = registry.registry_row(export, check)

    assert row["key_metrics"] == "—"
    assert row["cost"] == "unknown"
    assert row["verdict"] == "pending"
    assert len(check.warnings) == 1
    assert check.exit_code(allow_partial=False) == EXIT_INCOMPLETE


def test_append_to_registry_is_idempotent(tmp_path: Path) -> None:
    reg_file = tmp_path / "EXPERIMENTS.md"
    reg_file.write_text(
        "| Date | Experiment | Kind | Node | SHA | Error rate | Key metrics | Cost | Verdict |\n"
        "| --- | --- | --- | --- | --- | --- | --- | --- | --- |\n",
        encoding="utf-8",
    )
    row = registry.registry_row(
        _export(tmp_path, "e2e-baseline-v1", [_run("a", cost=0.20)]), Completeness()
    )

    assert registry.append_to_registry(reg_file, [row]) == ["e2e-baseline-v1"]
    once = reg_file.read_text(encoding="utf-8")
    assert registry.append_to_registry(reg_file, [row]) == []
    assert reg_file.read_text(encoding="utf-8") == once
    assert once.count("e2e-baseline-v1") == 1


def test_cli_prints_row_and_fails_loudly_without_export(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    assert registry.main(["missing-exp"], exports_dir=tmp_path) == EXIT_INCOMPLETE
    assert "export_experiment" in capsys.readouterr().out

    _export(tmp_path, "e2e-baseline-v1", [_run("a", cost=0.20)])
    code = registry.main(
        ["e2e-baseline-v1", "--verdict", "accepted"],
        exports_dir=tmp_path,
        registry_path=tmp_path / "EXPERIMENTS.md",
    )

    out = capsys.readouterr().out
    assert code == EXIT_OK
    assert (
        "| e2e-baseline-v1 | baseline | e2e | `02185f8` | 0/1 (0%) | — | $0.2000 | accepted |"
        in out
    )


def test_registry_row_names_switched_off_stages(tmp_path: Path) -> None:
    export = _export(
        tmp_path,
        "e2e-fix-v1",
        [_run("a")],
        pipeline={"research_review": False, "report_review": False},
    )

    row = registry.registry_row(export, Completeness())

    assert row["node"] == "e2e (off: report_review, research_review)"

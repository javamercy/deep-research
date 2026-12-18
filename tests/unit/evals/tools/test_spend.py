"""spend: agent cost from exports, judge and simulated user kept apart, gaps never filled in.

Baseline: existing behavior of `evals.tools.spend` (separated costs and completeness).
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from evals.tools import spend
from evals.tools._common import EXIT_INCOMPLETE, EXIT_OK, Completeness, write_jsonl_if_changed
from evals.tools.export_experiment import FetchedExperiment, build_export

if TYPE_CHECKING:
    from pathlib import Path

    import pytest


def _run(run_id: str, *, cost: float | None, misses: int | None = 2, **extra: Any) -> dict:
    outputs: dict[str, Any] = {
        "error": None,
        "total_cost_usd": cost,
        "usage_by_node": {
            "compress_research": {"cost_usd": None if cost is None else cost * 0.75},
            "write_report": {"cost_usd": None if cost is None else cost * 0.25},
        },
        "search_cache": None if misses is None else {"version": "v1", "hits": 1, "misses": misses},
    }
    return {
        "id": run_id,
        "reference_example_id": f"ex-{run_id}",
        "status": "SUCCESS",
        "start_time": "2026-12-15T10:00:00",
        "outputs": outputs,
        **extra,
    }


def _export(
    tmp_path: Path, name: str, runs: list[dict], *, run_feedback: list[dict] | None = None
) -> spend.ExportData:
    fetched = FetchedExperiment(
        experiment={
            "id": "exp",
            "name": name,
            "dataset_id": "ds",
            "start_time": "2026-12-15T09:00:00+00:00",
            "end_time": None,
            "metadata": {"kind": "baseline"},
        },
        dataset_examples=[{"id": run["reference_example_id"], "inputs": {}} for run in runs],
        examples_with_runs=[{"id": run["reference_example_id"], "runs": [run]} for run in runs],
        run_feedback=run_feedback or [],
    )
    header, records, _ = build_export(fetched, exported_at="t", ls_version="0.16.12")
    path = tmp_path / f"{name}.jsonl"
    write_jsonl_if_changed(path, header=header, records=records)
    return spend.read_export(path)


def test_row_sums_agent_cost_and_live_searches_and_keeps_judge_apart(tmp_path: Path) -> None:
    export = _export(tmp_path, "e2e-baseline-v1", [_run("a", cost=0.4), _run("b", cost=0.2)])
    check = Completeness()

    row = spend.spend_row(export, check)

    assert row["agent_usd"] == 0.6
    assert row["tavily_calls"] == 4
    assert row["judge_usd"] == 0.0  # no judge verdicts in this experiment
    assert row["sim_user_usd"] == spend.NOT_TRACKED
    assert row["kind"] == "baseline"
    assert row["date"] == "2026-12-15"
    assert check.warnings == []
    assert spend.markdown_row(row) == (
        "| 2026-12-15 | e2e-baseline-v1 | baseline | 0.6000 | 0.0000 | not tracked | 4 "
        "| 2 run(s), 0 errored. From evals/exports. |"
    )


def test_row_counts_cost_of_retried_attempts(tmp_path: Path) -> None:
    retried = _run("a", cost=0.4)
    retried["outputs"]["retry_cost_usd"] = 0.15
    export = _export(tmp_path, "e2e-baseline-v1", [retried, _run("b", cost=0.2)])
    check = Completeness()

    row = spend.spend_row(export, check)

    assert row["agent_usd"] == 0.75
    assert export.summary["agent_cost_usd"] == 0.75
    assert check.warnings == []


def test_unknown_retry_cost_makes_agent_cost_unknown(tmp_path: Path) -> None:
    retried = _run("a", cost=0.4)
    retried["outputs"]["retry_cost_usd"] = None
    export = _export(tmp_path, "exp", [retried])
    check = Completeness()

    row = spend.spend_row(export, check)

    assert row["agent_usd"] is None
    assert export.summary["agent_cost_usd"] is None
    assert any("no agent cost" in w for w in check.warnings)


def test_unknown_cost_or_cache_counts_stay_unknown_and_are_reported(tmp_path: Path) -> None:
    export = _export(tmp_path, "exp", [_run("a", cost=0.4), _run("b", cost=None, misses=None)])
    check = Completeness()

    row = spend.spend_row(export, check)

    assert row["agent_usd"] is None
    assert row["tavily_calls"] is None
    assert "| unknown |" in spend.markdown_row(row)
    assert len(check.warnings) == 2
    assert check.exit_code(allow_partial=False) == EXIT_INCOMPLETE


def test_cost_by_node_sums_runs_and_marks_unknown_nodes(tmp_path: Path) -> None:
    known = _export(tmp_path, "k", [_run("a", cost=0.4), _run("b", cost=0.8)])
    partial = _export(tmp_path, "p", [_run("a", cost=0.4), _run("b", cost=None)])

    assert spend.cost_by_node(known.runs) == {"compress_research": 0.9, "write_report": 0.3}
    assert spend.cost_by_node(partial.runs) == {"compress_research": None, "write_report": None}


def test_estimate_uses_completed_runs_only(tmp_path: Path) -> None:
    export = _export(
        tmp_path,
        "exp",
        [
            _run("a", cost=0.2),
            _run("b", cost=0.4),
            _run("c", cost=5.0, error="TimeoutError"),
        ],
    )

    result = spend.estimate([export], tasks=10, reps=2)

    assert result == {
        "runs_used": 2,
        "mean_per_run_usd": 0.3,
        "estimate_usd": 6.0,
        "low_usd": 4.0,
        "high_usd": 8.0,
    }


def test_ledger_append_skips_experiments_already_listed(tmp_path: Path) -> None:
    ledger = tmp_path / "SPEND.md"
    ledger.write_text(
        "| Date | Run | Kind | Agent $ | Judge $ | Sim user $ | Tavily calls | Note |\n"
        "| --- | --- | --- | --- | --- | --- | --- | --- |\n"
        "| 2026-12-15 | e2e-target-smoke | smoke | 0.0388 | 0 | 0 | 6 | old |\n",
        encoding="utf-8",
    )
    row = spend.spend_row(_export(tmp_path, "exp-new", [_run("a", cost=0.1)]), Completeness())

    assert spend.append_to_ledger(ledger, [row]) == ["exp-new"]
    once = ledger.read_text(encoding="utf-8")
    assert spend.append_to_ledger(ledger, [row]) == []
    assert ledger.read_text(encoding="utf-8") == once
    assert once.count("exp-new") == 1
    assert "e2e-target-smoke" in once


def test_cli_fails_loudly_without_an_export(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    code = spend.main(["never-exported"], exports_dir=tmp_path)

    assert code == EXIT_INCOMPLETE
    assert "export_experiment" in capsys.readouterr().out


def test_cli_prints_row_and_estimate(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    _export(tmp_path, "exp", [_run("a", cost=0.2)])

    code = spend.main(["exp", "--estimate-tasks", "10"], exports_dir=tmp_path)

    out = capsys.readouterr().out
    assert code == EXIT_OK
    assert "| exp | baseline | 0.2000 |" in out
    assert '"estimate_usd": 2.0' in out


def _judge_feedback(run_id: str, cost: float | None) -> dict[str, Any]:
    return {
        "id": f"fb-{run_id}",
        "run_id": run_id,
        "key": "groundedness",
        "score": 1,
        "extra": {"judge_prompt": "groundedness@v1:abc", "judge_cost_usd": cost},
        "created_at": "2026-12-15T11:00:00",
    }


def test_row_sums_judge_cost_apart_from_agent_cost(tmp_path: Path) -> None:
    export = _export(
        tmp_path,
        "e2e-baseline-v1",
        [_run("a", cost=0.4), _run("b", cost=0.2)],
        run_feedback=[_judge_feedback("a", 0.0012), _judge_feedback("b", 0.0008)],
    )
    check = Completeness()

    row = spend.spend_row(export, check)

    assert row["agent_usd"] == 0.6
    assert row["judge_usd"] == 0.002
    assert export.summary["judge_verdicts"] == 2
    assert "| 0.6000 | 0.0020 |" in spend.markdown_row(row)
    assert check.warnings == []


def test_unknown_judge_cost_is_unknown_and_reported(tmp_path: Path) -> None:
    export = _export(
        tmp_path,
        "exp",
        [_run("a", cost=0.4)],
        run_feedback=[_judge_feedback("a", None)],
    )
    check = Completeness()

    row = spend.spend_row(export, check)

    assert row["judge_usd"] is None
    assert "| 0.4000 | unknown |" in spend.markdown_row(row)
    assert any("judge $ unknown" in w for w in check.warnings)


def test_old_export_without_judge_cost_says_not_tracked(tmp_path: Path) -> None:
    export = _export(tmp_path, "exp", [_run("a", cost=0.4)])
    del export.summary["judge_cost_usd"]

    row = spend.spend_row(export, Completeness())

    assert row["judge_usd"] == spend.NOT_TRACKED


def test_row_shows_simulated_user_cost_apart(tmp_path: Path) -> None:
    clarify = _run("a", cost=0.4)
    clarify["outputs"]["sim_user_cost_usd"] = 0.0003
    plain = _run("b", cost=0.2)
    plain["outputs"]["sim_user_cost_usd"] = 0.0
    export = _export(tmp_path, "e2e-baseline-v1", [clarify, plain])

    row = spend.spend_row(export, Completeness())

    assert row["agent_usd"] == 0.6
    assert row["sim_user_usd"] == 0.0003
    assert "| 0.6000 | 0.0000 | 0.0003 |" in spend.markdown_row(row)


def test_unknown_simulated_user_cost_is_unknown_and_reported(tmp_path: Path) -> None:
    clarify = _run("a", cost=0.4)
    clarify["outputs"]["sim_user_cost_usd"] = None
    export = _export(tmp_path, "exp", [clarify])
    check = Completeness()

    row = spend.spend_row(export, check)

    assert row["sim_user_usd"] is None
    assert any("sim user $ unknown" in w for w in check.warnings)


def test_runs_without_simulated_user_cost_say_not_tracked(tmp_path: Path) -> None:
    export = _export(tmp_path, "exp", [_run("a", cost=0.4)])

    assert spend.spend_row(export, Completeness())["sim_user_usd"] == spend.NOT_TRACKED

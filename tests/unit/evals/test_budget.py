"""Pre-run cost estimation and hard budget stop.

Spec: docs/evals/APPROACH.md §2, §7 (cost estimate before every run, hard stop at budget).
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import pytest
from evals.budget import (
    BudgetGuard,
    CostEstimate,
    check_budget,
    estimate_suite_cost,
    format_cost_estimate,
)
from evals.tools._common import write_jsonl_if_changed
from evals.tools.export_experiment import FetchedExperiment, build_export

if TYPE_CHECKING:
    from pathlib import Path


CONFIG_HASH = "cfg-current"


def _write_export(
    tmp_path: Path,
    name: str,
    runs: list[dict[str, Any]],
    *,
    configuration_hash: str | None = CONFIG_HASH,
) -> Path:
    fetched = FetchedExperiment(
        experiment={
            "id": f"exp-{name}",
            "name": name,
            "dataset_id": "ds-1",
            "start_time": "2026-12-15T10:00:00+00:00",
            "end_time": None,
            "metadata": {
                "kind": "baseline",
                "suite": name.split("-")[0],
                "configuration_hash": configuration_hash,
            },
        },
        dataset_examples=[{"id": run["reference_example_id"], "inputs": {}} for run in runs],
        examples_with_runs=[{"id": run["reference_example_id"], "runs": [run]} for run in runs],
    )
    header, records, _ = build_export(
        fetched, exported_at="2026-12-15T12:00:00+00:00", ls_version="0.16.12"
    )
    path = tmp_path / f"{name}.jsonl"
    write_jsonl_if_changed(path, header=header, records=records)
    return path


def _run(run_id: str, *, cost: float | None, error: str | None = None) -> dict[str, Any]:
    return {
        "id": run_id,
        "reference_example_id": f"ex-{run_id}",
        "status": "ERROR" if error else "SUCCESS",
        "error": error,
        "start_time": "2026-12-15T10:00:00",
        "outputs": {
            "error": None,
            "total_cost_usd": cost,
            "usage_by_node": {"write_report": {"cost_usd": cost}},
        },
    }


def test_estimate_uses_matching_suite_exports_and_ignores_errored_and_other_suites(
    tmp_path: Path,
) -> None:
    _write_export(
        tmp_path,
        "e2e-baseline-v1",
        [_run("a", cost=0.20), _run("b", cost=0.40), _run("c", cost=5.00, error="TimeoutError")],
    )
    _write_export(tmp_path, "scoping-baseline-v1", [_run("d", cost=9.99)])

    estimate = estimate_suite_cost(
        suite="e2e",
        configuration_hash=CONFIG_HASH,
        num_runs=10,
        exports_dir=tmp_path,
        fallback_per_run_usd=0.50,
    )

    assert estimate == CostEstimate(
        runs=10,
        source="exports",
        runs_used=2,
        mean_per_run_usd=0.3,
        estimate_usd=3.0,
        low_usd=2.0,
        high_usd=4.0,
    )


def test_estimate_falls_back_to_suite_default_when_no_exports_exist(tmp_path: Path) -> None:
    estimate = estimate_suite_cost(
        suite="e2e",
        configuration_hash=CONFIG_HASH,
        num_runs=10,
        exports_dir=tmp_path,
        fallback_per_run_usd=0.45,
    )

    assert estimate.source == "suite_fallback"
    assert estimate.runs_used == 0
    assert estimate.mean_per_run_usd == 0.45
    assert estimate.estimate_usd == 4.5
    assert estimate.low_usd is None
    assert estimate.high_usd is None


def test_estimate_override_takes_precedence_over_exports(tmp_path: Path) -> None:
    _write_export(tmp_path, "e2e-baseline-v1", [_run("a", cost=0.20)])

    estimate = estimate_suite_cost(
        suite="e2e",
        configuration_hash=CONFIG_HASH,
        num_runs=4,
        exports_dir=tmp_path,
        override_per_run_usd=0.75,
        fallback_per_run_usd=0.50,
    )

    assert estimate.source == "override"
    assert estimate.mean_per_run_usd == 0.75
    assert estimate.estimate_usd == 3.0


def test_estimate_is_unknown_when_no_source_is_available(tmp_path: Path) -> None:
    estimate = estimate_suite_cost(
        suite="e2e", num_runs=5, configuration_hash=CONFIG_HASH, exports_dir=tmp_path
    )

    assert estimate.source == "unknown"
    assert estimate.estimate_usd is None
    assert "unknown" in format_cost_estimate(estimate, max_budget_usd=None)


def test_check_budget_blocks_when_over_limit_or_unknown_with_limit() -> None:
    known = CostEstimate(
        runs=10,
        source="exports",
        runs_used=2,
        mean_per_run_usd=0.30,
        estimate_usd=3.0,
        low_usd=2.0,
        high_usd=4.0,
    )
    unknown = CostEstimate(
        runs=10,
        source="unknown",
        runs_used=0,
        mean_per_run_usd=None,
        estimate_usd=None,
        low_usd=None,
        high_usd=None,
    )

    assert check_budget(known, max_budget_usd=None) is None
    assert check_budget(known, max_budget_usd=3.0) is None
    assert check_budget(known, max_budget_usd=2.5) is not None
    assert check_budget(unknown, max_budget_usd=None) is None
    assert check_budget(unknown, max_budget_usd=5.0) is not None


def test_budget_guard_tracks_spend_and_trips_at_limit() -> None:
    guard = BudgetGuard(max_budget_usd=1.0)

    assert guard.is_exceeded is False
    assert guard.remaining_usd == 1.0

    guard.record_spend(0.45)
    assert guard.is_exceeded is False
    assert guard.remaining_usd == pytest.approx(0.55)

    guard.record_spend(None)
    assert guard.spent_usd == pytest.approx(0.45)

    guard.record_spend(0.55)
    assert guard.is_exceeded is True
    assert guard.remaining_usd == 0.0


def test_estimate_skips_exports_with_another_configuration_or_none(tmp_path: Path) -> None:
    # A smoke run with other limits, and an export made before the hash existed.
    _write_export(tmp_path, "e2e-smoke-v1", [_run("a", cost=0.07)], configuration_hash="cfg-smoke")
    _write_export(tmp_path, "e2e-baseline-v1", [_run("b", cost=0.09)], configuration_hash=None)
    _write_export(tmp_path, "e2e-baseline-v2", [_run("c", cost=0.40)])

    estimate = estimate_suite_cost(
        suite="e2e",
        num_runs=2,
        configuration_hash=CONFIG_HASH,
        exports_dir=tmp_path,
        fallback_per_run_usd=0.50,
    )

    assert estimate.source == "exports"
    assert estimate.runs_used == 1
    assert estimate.mean_per_run_usd == 0.4
    assert "with this configuration" in format_cost_estimate(estimate, max_budget_usd=6.0)


def test_estimate_uses_fallback_when_only_other_configurations_exist(tmp_path: Path) -> None:
    _write_export(tmp_path, "e2e-smoke-v1", [_run("a", cost=0.07)], configuration_hash="cfg-smoke")

    estimate = estimate_suite_cost(
        suite="e2e",
        num_runs=10,
        configuration_hash=CONFIG_HASH,
        exports_dir=tmp_path,
        fallback_per_run_usd=0.50,
    )

    assert estimate.source == "suite_fallback"
    assert estimate.estimate_usd == 5.0


def test_budget_guard_reserves_estimated_cost_for_runs_in_flight() -> None:
    guard = BudgetGuard(max_budget_usd=1.0, reserve_per_run_usd=0.40)

    assert guard.try_reserve() is True
    assert guard.try_reserve() is True
    assert guard.reserved_usd == pytest.approx(0.80)
    # A third run would commit $1.20 against a $1.00 cap, so it must not start.
    assert guard.try_reserve() is False
    assert guard.reserved_usd == pytest.approx(0.80)

    guard.settle(0.30)
    assert guard.spent_usd == pytest.approx(0.30)
    assert guard.reserved_usd == pytest.approx(0.40)
    # $0.30 spent + $0.40 in flight + $0.40 new = $1.10 > $1.00.
    assert guard.can_start() is False

    guard.settle(0.10)
    # $0.40 spent + $0.40 new = $0.80 fits.
    assert guard.try_reserve() is True


def test_budget_guard_fits_exactly_the_estimated_runs() -> None:
    guard = BudgetGuard(max_budget_usd=5.0, reserve_per_run_usd=0.50)

    started = sum(guard.try_reserve() for _ in range(11))

    assert started == 10


def test_budget_guard_settle_without_cost_releases_reservation_only() -> None:
    guard = BudgetGuard(max_budget_usd=1.0, reserve_per_run_usd=0.60)
    assert guard.try_reserve() is True

    guard.settle(None)

    assert guard.spent_usd == 0.0
    assert guard.reserved_usd == 0.0
    assert guard.can_start() is True


def test_budget_guard_rejects_negative_reservation() -> None:
    with pytest.raises(ValueError, match="reserve_per_run_usd"):
        BudgetGuard(max_budget_usd=1.0, reserve_per_run_usd=-0.1)

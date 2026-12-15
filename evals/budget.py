"""Pre-run cost estimation and hard budget enforcement (APPROACH §2, §7).

Estimates expected agent spend before an experiment starts (from an explicit
per-run override, historical exports for the same suite, or a suite fallback)
and enforces both a pre-run hard stop and an in-flight spend guard.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Final, Literal

from evals.tools._common import EXPORTS_DIR
from evals.tools.spend import ExportData, estimate, read_export

if TYPE_CHECKING:
    from pathlib import Path

EstimateSource = Literal["override", "exports", "suite_fallback", "unknown"]

_ROUND_PER_RUN_DIGITS: Final[int] = 6
_ROUND_TOTAL_DIGITS: Final[int] = 4


@dataclass(frozen=True, slots=True)
class CostEstimate:
    """Pre-run agent cost estimate for an experiment."""

    runs: int
    source: EstimateSource
    runs_used: int
    mean_per_run_usd: float | None
    estimate_usd: float | None
    low_usd: float | None
    high_usd: float | None


class BudgetGuard:
    """Tracks cumulative actual spend across runs and trips when a cap is reached."""

    def __init__(self, *, max_budget_usd: float) -> None:
        if max_budget_usd <= 0:
            msg = f"max_budget_usd must be positive, got {max_budget_usd!r}."
            raise ValueError(msg)
        self._max_budget_usd = float(max_budget_usd)
        self._spent_usd = 0.0

    @property
    def max_budget_usd(self) -> float:
        """Hard budget cap in USD."""
        return self._max_budget_usd

    @property
    def spent_usd(self) -> float:
        """Cumulative recorded spend in USD."""
        return round(self._spent_usd, _ROUND_PER_RUN_DIGITS)

    @property
    def remaining_usd(self) -> float:
        """Remaining budget in USD, clamped at zero."""
        return round(max(0.0, self._max_budget_usd - self._spent_usd), _ROUND_PER_RUN_DIGITS)

    @property
    def is_exceeded(self) -> bool:
        """Whether recorded spend has reached or exceeded the budget cap."""
        return self._spent_usd >= self._max_budget_usd

    def record_spend(self, cost_usd: float | None) -> float:
        """Add `cost_usd` (if known and positive) and return cumulative spend."""
        if cost_usd is not None and cost_usd > 0:
            self._spent_usd += float(cost_usd)
        return self.spent_usd


def _load_suite_exports(suite: str, exports_dir: Path) -> list[ExportData]:
    if not exports_dir.exists():
        return []
    prefix = f"{suite}-"
    exports: list[ExportData] = []
    for path in sorted(exports_dir.glob("*.jsonl")):
        if not path.name.startswith(prefix):
            continue
        try:
            exports.append(read_export(path))
        except (OSError, ValueError, StopIteration, KeyError):
            continue
    return exports


def estimate_suite_cost(
    *,
    suite: str,
    num_runs: int,
    exports_dir: Path = EXPORTS_DIR,
    override_per_run_usd: float | None = None,
    fallback_per_run_usd: float | None = None,
) -> CostEstimate:
    """Estimate total agent cost for `num_runs` of `suite`.

    Resolution order:
    1. `override_per_run_usd` if explicitly provided;
    2. completed runs from `<suite>-*.jsonl` exports in `exports_dir`;
    3. `fallback_per_run_usd` configured on the suite;
    4. unknown (`estimate_usd=None`).
    """
    if override_per_run_usd is not None:
        per_run = round(float(override_per_run_usd), _ROUND_PER_RUN_DIGITS)
        return CostEstimate(
            runs=num_runs,
            source="override",
            runs_used=0,
            mean_per_run_usd=per_run,
            estimate_usd=round(per_run * num_runs, _ROUND_TOTAL_DIGITS),
            low_usd=None,
            high_usd=None,
        )

    exports = _load_suite_exports(suite, exports_dir)
    if exports:
        from_exports = estimate(exports, tasks=num_runs, reps=1)
        if from_exports["runs_used"] > 0:
            return CostEstimate(
                runs=num_runs,
                source="exports",
                runs_used=int(from_exports["runs_used"]),
                mean_per_run_usd=from_exports["mean_per_run_usd"],
                estimate_usd=from_exports["estimate_usd"],
                low_usd=from_exports["low_usd"],
                high_usd=from_exports["high_usd"],
            )

    if fallback_per_run_usd is not None:
        per_run = round(float(fallback_per_run_usd), _ROUND_PER_RUN_DIGITS)
        return CostEstimate(
            runs=num_runs,
            source="suite_fallback",
            runs_used=0,
            mean_per_run_usd=per_run,
            estimate_usd=round(per_run * num_runs, _ROUND_TOTAL_DIGITS),
            low_usd=None,
            high_usd=None,
        )

    return CostEstimate(
        runs=num_runs,
        source="unknown",
        runs_used=0,
        mean_per_run_usd=None,
        estimate_usd=None,
        low_usd=None,
        high_usd=None,
    )


def check_budget(estimate: CostEstimate, *, max_budget_usd: float | None) -> str | None:
    """Return a blocking reason if `estimate` cannot pass `max_budget_usd`, else `None`."""
    if max_budget_usd is None:
        return None
    if estimate.estimate_usd is None:
        return (
            f"cannot verify budget ${max_budget_usd:.4f} without a cost estimate "
            f"(no past exports for this suite). Pass --est-per-run <USD> or --no-budget-limit."
        )
    if estimate.estimate_usd > max_budget_usd:
        return (
            f"estimated cost ${estimate.estimate_usd:.4f} exceeds budget ${max_budget_usd:.4f}. "
            f"Raise --max-budget or reduce examples/reps."
        )
    return None


def format_cost_estimate(estimate: CostEstimate, *, max_budget_usd: float | None) -> str:
    """Render one human-readable cost estimate and budget line for the runner."""
    budget_part = (
        f" | budget cap: ${max_budget_usd:.4f}"
        if max_budget_usd is not None
        else " | budget cap: none"
    )
    if estimate.estimate_usd is None or estimate.mean_per_run_usd is None:
        return f"cost estimate: unknown (no past exports or suite fallback){budget_part}"
    if estimate.source == "exports":
        range_part = (
            f", range ${estimate.low_usd:.4f}-${estimate.high_usd:.4f}"
            if estimate.low_usd is not None and estimate.high_usd is not None
            else ""
        )
        detail = f"from {estimate.runs_used} exported run(s){range_part}"
    elif estimate.source == "override":
        detail = "from --est-per-run"
    else:
        detail = "from suite fallback (no exports yet)"
    return (
        f"cost estimate: ${estimate.estimate_usd:.4f} "
        f"({estimate.runs} runs x ${estimate.mean_per_run_usd:.4f}/run, {detail}){budget_part}"
    )

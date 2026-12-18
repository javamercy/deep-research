"""Spend per experiment, from its export: agent, judge and simulated-user cost kept apart.

Usage:
    uv run python -m evals.tools.spend <experiment>... [--write] [--dry-run] [--allow-partial]
    uv run python -m evals.tools.spend <experiment>... --estimate-tasks 10 --reps 1

Reads `evals/exports/<experiment>.jsonl` (run `evals.tools.export_experiment`
first), so every number traces back to the same exported LangSmith runs.

- Agent $: sum of each run's `total_cost_usd` (OpenRouter-reported, per node in
  the E2E target's outputs) plus `retry_cost_usd` (attempts the failed-run
  policy retried). Unknown when any run has no cost; never guessed.
- Judge $: sum of `judge_cost_usd` over the experiment's judge verdicts
  (`evals.judges`, retries included; re-scoring adds to it). "not tracked" for
  exports made before judge cost was recorded. Never mixed into agent cost.
- Sim user $: sum of each run's `sim_user_cost_usd` (`evals.simulated_user`;
  0 for tasks without a persona). "not tracked" for exports made before it
  was recorded. Never mixed into agent cost.
- Tavily calls: search-cache misses (live fetches); cache hits cost nothing.

Prints one spend-ledger row per experiment and the cost per node.
`--write` appends new rows to the spend ledger, skipping experiments already
listed. `--estimate-tasks` prints a pre-run estimate from these experiments'
mean cost per completed run.

Works offline on exports with no LangSmith API calls.
"""

from __future__ import annotations

import json
import statistics
import sys
from collections import defaultdict
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Final

from evals.tools._common import EXIT_INCOMPLETE, REPO_ROOT, Completeness, base_parser
from evals.tools.export_experiment import export_path, run_cost_usd

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence
    from pathlib import Path

SPEND_LEDGER: Final[Path] = REPO_ROOT / "evals" / "SPEND.md"
NOT_TRACKED: Final[str] = "not tracked"


@dataclass(frozen=True, slots=True)
class ExportData:
    """The parts of one export that spend reads."""

    # Any: export records are JSON dicts.
    header: dict[str, Any]
    runs: list[dict[str, Any]]
    summary: dict[str, Any]


def read_export(path: Path) -> ExportData:
    """Load an export written by `export_experiment`.

    Raises:
        FileNotFoundError: The experiment has not been exported yet.
    """
    if not path.exists():
        msg = f"No export at {path}. Run: uv run python -m evals.tools.export_experiment <name>"
        raise FileNotFoundError(msg)
    records = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]
    header = records[0]
    runs = [r for r in records if r["record"] == "run"]
    summary = next(r for r in records if r["record"] == "summary")
    return ExportData(header=header, runs=runs, summary=summary)


# Any: run outputs are JSON dicts.
def _tavily_calls(runs: Sequence[Mapping[str, Any]]) -> int | None:
    misses = []
    for run in runs:
        cache = (run.get("outputs") or {}).get("search_cache") if run.get("outputs") else None
        if not isinstance(cache, dict) or cache.get("misses") is None:
            return None
        misses.append(int(cache["misses"]))
    return sum(misses)


def _judge_usd(export: ExportData, check: Completeness) -> float | str | None:
    """Judge cost from the export summary; `NOT_TRACKED` for exports made before it existed."""
    if "judge_cost_usd" not in export.summary:
        return NOT_TRACKED
    cost = export.summary["judge_cost_usd"]
    if cost is None:
        name = export.header["experiment"]["name"]
        check.warn(f"{name}: some judge verdicts have no cost; judge $ unknown.")
        return None
    return float(cost)


def _sim_user_usd(export: ExportData, check: Completeness) -> float | str | None:
    """Simulated-user cost from the export summary; `NOT_TRACKED` when no run recorded it."""
    if "sim_user_cost_usd" not in export.summary:
        return NOT_TRACKED
    cost = export.summary["sim_user_cost_usd"]
    if cost is None:
        name = export.header["experiment"]["name"]
        check.warn(f"{name}: some simulated-user turns have no cost; sim user $ unknown.")
        return None
    return float(cost)


def spend_row(export: ExportData, check: Completeness) -> dict[str, Any]:
    """One ledger row for an experiment; gaps go to `check`, never filled in."""
    experiment = export.header["experiment"]
    name = experiment["name"]
    costs = [run_cost_usd(run) for run in export.runs]
    unknown = sum(cost is None for cost in costs)
    if unknown:
        check.warn(f"{name}: {unknown} of {len(costs)} run(s) have no agent cost.")
    agent = round(sum(float(c) for c in costs if c is not None), 6) if not unknown else None
    tavily = _tavily_calls(export.runs)
    if tavily is None:
        check.warn(f"{name}: search-cache counts missing on some runs; Tavily calls unknown.")
    start = experiment.get("start_time") or ""
    return {
        "date": start[:10],
        "run": name,
        "kind": (experiment.get("metadata") or {}).get("kind", "experiment"),
        "agent_usd": agent,
        "judge_usd": _judge_usd(export, check),
        "sim_user_usd": _sim_user_usd(export, check),
        "tavily_calls": tavily,
        "runs": len(export.runs),
        "errored_runs": export.summary.get("errored_runs", 0),
    }


def markdown_row(row: Mapping[str, Any]) -> str:
    """Format one spend row as a Markdown table row for the spend ledger."""
    agent = "unknown" if row["agent_usd"] is None else f"{row['agent_usd']:.4f}"
    judge = row["judge_usd"]
    judge = "unknown" if judge is None else judge if isinstance(judge, str) else f"{judge:.4f}"
    sim = row["sim_user_usd"]
    sim = "unknown" if sim is None else sim if isinstance(sim, str) else f"{sim:.4f}"
    tavily = "unknown" if row["tavily_calls"] is None else str(row["tavily_calls"])
    note = f"{row['runs']} run(s), {row['errored_runs']} errored. From evals/exports."
    cells = [
        row["date"],
        row["run"],
        row["kind"],
        agent,
        judge,
        sim,
        tavily,
        note,
    ]
    return "| " + " | ".join(str(cell) for cell in cells) + " |"


# Any: export records are JSON dicts.
def cost_by_node(runs: Sequence[Mapping[str, Any]]) -> dict[str, float | None]:
    """Agent cost per node, summed over runs; `None` for a node with any unknown cost."""
    totals: dict[str, float | None] = defaultdict(float)
    for run in runs:
        for node, usage in (run.get("usage_by_node") or {}).items():
            cost = usage.get("cost_usd") if isinstance(usage, dict) else None
            current = totals[node]
            totals[node] = None if cost is None or current is None else current + float(cost)
    return {
        node: None if value is None else round(value, 6)
        for node, value in sorted(totals.items(), key=lambda item: -(item[1] or 0))
    }


def estimate(exports: Sequence[ExportData], *, tasks: int, reps: int) -> dict[str, Any]:
    """Pre-run agent cost estimate from past completed runs with a known cost."""
    per_run = [
        float(run["total_cost_usd"])
        for export in exports
        for run in export.runs
        if run.get("total_cost_usd") is not None
        and not (run.get("error") or run.get("agent_error"))
    ]
    if not per_run:
        return {"runs_used": 0, "estimate_usd": None}
    runs = tasks * reps
    return {
        "runs_used": len(per_run),
        "mean_per_run_usd": round(statistics.fmean(per_run), 6),
        "estimate_usd": round(statistics.fmean(per_run) * runs, 4),
        "low_usd": round(min(per_run) * runs, 4),
        "high_usd": round(max(per_run) * runs, 4),
    }


def append_to_ledger(ledger: Path, rows: Sequence[Mapping[str, Any]]) -> list[str]:
    """Add rows for experiments not yet in the ledger. Returns the names added."""
    text = ledger.read_text(encoding="utf-8")
    listed = {line.split("|")[2].strip() for line in text.splitlines() if line.count("|") > 3}
    new = [row for row in rows if row["run"] not in listed]
    if new:
        ledger.write_text(
            text.rstrip("\n") + "\n" + "\n".join(markdown_row(row) for row in new) + "\n",
            encoding="utf-8",
        )
    return [row["run"] for row in new]


def main(argv: Sequence[str] | None = None, *, exports_dir: Path | None = None) -> int:
    """CLI entry point."""
    parser = base_parser("Report spend per experiment from exports as spend-ledger rows.")
    parser.add_argument("experiments", nargs="+", help="Experiment names (already exported).")
    parser.add_argument("--write", action="store_true", help="Append new rows to the spend ledger.")
    parser.add_argument("--estimate-tasks", type=int, help="Estimate agent cost for N tasks.")
    parser.add_argument("--reps", type=int, default=1, help="Repetitions for the estimate.")
    args = parser.parse_args(argv)

    check = Completeness()
    exports: list[ExportData] = []
    for name in args.experiments:
        path = export_path(name) if exports_dir is None else export_path(name, exports_dir)
        try:
            exports.append(read_export(path))
        except FileNotFoundError as exc:
            print(f"ERROR: {exc}")
            return EXIT_INCOMPLETE

    rows = [spend_row(export, check) for export in exports]
    for export, row in zip(exports, rows, strict=True):
        print(markdown_row(row))
        print(f"  cost by node: {json.dumps(cost_by_node(export.runs))}")
    if args.estimate_tasks:
        print("estimate:", json.dumps(estimate(exports, tasks=args.estimate_tasks, reps=args.reps)))
    check.counts = {"experiments": len(exports), "runs": sum(len(e.runs) for e in exports)}
    print(check.report())

    if args.write and not args.dry_run:
        added = append_to_ledger(SPEND_LEDGER, rows)
        print(f"Added to {SPEND_LEDGER.name}: {added or 'nothing (already listed)'}")
    elif args.write:
        print(f"Dry run: would add rows to {SPEND_LEDGER}")
    return check.exit_code(allow_partial=args.allow_partial)


if __name__ == "__main__":
    sys.exit(main())

"""Experiment registry rows from exports, written to `docs/evals/e2e/EXPERIMENTS.md` (APPROACH §7).

Usage:
    uv run python -m evals.tools.registry <experiment>... [--verdict TEXT] [--write] [--dry-run]

Reads `evals/exports/<experiment>.jsonl` (run `evals.tools.export_experiment`
first), so every registry entry traces back to the exact exported runs. No
LangSmith API calls are made.
"""

from __future__ import annotations

import sys
from collections.abc import Mapping
from typing import TYPE_CHECKING, Any, Final

from evals.failures import extract_run_error
from evals.metadata import disabled_stages
from evals.tools._common import EXIT_INCOMPLETE, REPO_ROOT, Completeness, base_parser
from evals.tools.export_experiment import export_path
from evals.tools.spend import ExportData, read_export

if TYPE_CHECKING:
    from collections.abc import Sequence
    from pathlib import Path

EXPERIMENTS_REGISTRY: Final[Path] = REPO_ROOT / "docs" / "evals" / "e2e" / "EXPERIMENTS.md"
_SHORT_SHA_LENGTH: Final[int] = 7
_EMPTY_CELL: Final[str] = "—"
_DEFAULT_VERDICT: Final[str] = "pending"


def _format_sha(metadata: Mapping[str, Any], name: str, check: Completeness) -> str:
    git = metadata.get("git")
    if not isinstance(git, Mapping):
        check.warn(f"{name}: git metadata missing.")
        return "unknown"
    raw_sha = git.get("sha") or git.get("commit")
    if not isinstance(raw_sha, str) or not raw_sha.strip():
        check.warn(f"{name}: git SHA missing.")
        return "unknown"
    short = raw_sha.strip()[:_SHORT_SHA_LENGTH]
    return f"{short}*" if git.get("dirty") else short


def _format_error_rate(export: ExportData) -> str:
    total = int(export.summary.get("runs", len(export.runs)))
    errored = int(export.summary.get("errored_runs", 0))
    env_errored = export.summary.get("environment_errored_runs")
    if env_errored is None:
        env_errored = sum(
            1
            for run in export.runs
            if (err := extract_run_error(run_error=run.get("error"), outputs=run.get("outputs")))
            is not None
            and err["is_environment"]
        )
    pct = round((errored / total) * 100) if total else 0
    if env_errored:
        return f"{errored}/{total} ({pct}%, {int(env_errored)} env)"
    return f"{errored}/{total} ({pct}%)"


def _format_key_metrics(export: ExportData) -> str:
    means = export.summary.get("feedback_means") or {}
    parts = [
        f"{key}={float(stats['mean']):.2f}"
        for key, stats in sorted(means.items())
        if isinstance(stats, Mapping) and stats.get("mean") is not None
    ]
    return ", ".join(parts) if parts else _EMPTY_CELL


def registry_row(
    export: ExportData,
    check: Completeness,
    *,
    verdict: str = _DEFAULT_VERDICT,
) -> dict[str, str]:
    """Build one `EXPERIMENTS.md` row from an export; gaps are recorded in `check`."""
    experiment = export.header["experiment"]
    name = str(experiment["name"])
    metadata: Mapping[str, Any] = experiment.get("metadata") or {}
    start = str(experiment.get("start_time") or "")
    agent_cost = export.summary.get("agent_cost_usd")
    if agent_cost is None:
        check.warn(f"{name}: agent cost is unknown.")
        cost_text = "unknown"
    else:
        cost_text = f"${float(agent_cost):.4f}"
    node = str(metadata.get("node") or metadata.get("suite") or "unknown")
    if off := disabled_stages(metadata):
        node = f"{node} (off: {', '.join(off)})"
    evaluator_errors = int(export.summary.get("evaluator_errors", 0))
    if evaluator_errors:
        check.warn(f"{name}: {evaluator_errors} evaluator error(s) in export.")

    return {
        "date": start[:10] if start else "unknown",
        "experiment": name,
        "kind": str(metadata.get("kind", "experiment")),
        "node": node,
        "sha": _format_sha(metadata, name, check),
        "error_rate": _format_error_rate(export),
        "key_metrics": _format_key_metrics(export),
        "cost": cost_text,
        "verdict": verdict,
    }


def markdown_row(row: Mapping[str, str]) -> str:
    """Format one registry row as a Markdown table row."""
    sha = row["sha"] if row["sha"] == "unknown" else f"`{row['sha']}`"
    cells = [
        row["date"],
        row["experiment"],
        row["kind"],
        row["node"],
        sha,
        row["error_rate"],
        row["key_metrics"],
        row["cost"],
        row["verdict"],
    ]
    return "| " + " | ".join(cells) + " |"


def append_to_registry(registry_path: Path, rows: Sequence[Mapping[str, str]]) -> list[str]:
    """Append rows for experiments not already listed in `registry_path`."""
    text = registry_path.read_text(encoding="utf-8")
    listed = {line.split("|")[2].strip() for line in text.splitlines() if line.count("|") > 3}
    new = [row for row in rows if row["experiment"] not in listed]
    if new:
        registry_path.write_text(
            text.rstrip("\n") + "\n" + "\n".join(markdown_row(row) for row in new) + "\n",
            encoding="utf-8",
        )
    return [row["experiment"] for row in new]


def main(
    argv: Sequence[str] | None = None,
    *,
    exports_dir: Path | None = None,
    registry_path: Path = EXPERIMENTS_REGISTRY,
) -> int:
    """CLI entry point."""
    parser = base_parser("Format or append EXPERIMENTS.md registry rows from exports.")
    parser.add_argument("experiments", nargs="+", help="Experiment names (already exported).")
    parser.add_argument(
        "--verdict",
        default=_DEFAULT_VERDICT,
        help=f"Verdict text for the row (default: {_DEFAULT_VERDICT!r}).",
    )
    parser.add_argument("--write", action="store_true", help="Append new rows to EXPERIMENTS.md.")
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

    rows = [registry_row(export, check, verdict=args.verdict) for export in exports]
    for row in rows:
        print(markdown_row(row))
    check.counts = {"experiments": len(exports), "runs": sum(len(e.runs) for e in exports)}
    print(check.report())

    if args.write and not args.dry_run:
        added = append_to_registry(registry_path, rows)
        print(f"Added to {registry_path.name}: {added or 'nothing (already listed)'}")
    elif args.write:
        print(f"Dry run: would add rows to {registry_path}")
    return check.exit_code(allow_partial=args.allow_partial)


if __name__ == "__main__":
    sys.exit(main())

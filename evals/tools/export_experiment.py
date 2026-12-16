"""Export one LangSmith experiment to JSONL: one row per run, every feedback, nothing dropped.

Usage: `uv run python -m evals.tools.export_experiment <experiment-name> [--dry-run] [--allow-partial]`

Output: `evals/exports/<experiment>.jsonl` (git-ignored), sorted by example ID then rep:
- `header`: schema version, export time, `langsmith` version, experiment ID, name,
  dataset, metadata (git SHA, prompt hashes, models, ...), counts and warnings;
- `run`: example ID, rep, run ID, status, error, inputs, reference outputs,
  outputs, every feedback (score, value, comment, source, evaluator error and
  the evaluator's own run ID), agent error, and
  tokens / cost / latency split by node (from the E2E target's outputs);
- `missing_run`: an example that has fewer runs than expected;
- `summary`: counts, mean score per feedback key, agent cost, latency, and the
  summary evaluators' results — the source for a row in `e2e/EXPERIMENTS.md`.

Exporting the same data twice leaves the file byte-identical (only `exported_at`
would differ, so the old file is kept). Exits 2 when runs, outputs or feedback are
missing, or an evaluator failed (`feedback.extra.error`), unless `--allow-partial`.

Written against `langsmith` 0.16.12. Docs relied on:
- https://docs.langchain.com/langsmith/smithdb-sdk-migration-experiments
  (`client.datasets.experiment_runs.query`, replaces `get_experiment_results`)
- LangSmith API `GET /api/v1/feedback` (`session`, `level=run|session`), reached
  through `Client.list_feedback(**kwargs)`, which passes extra query parameters on.
Agent cost comes from the outputs' per-node OpenRouter cost, not from LangSmith's
run totals, which no longer include child runs (smithdb-sdk-migration-query-runs).
"""

from __future__ import annotations

import asyncio
import statistics
import sys
from collections import defaultdict
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Final

from evals.failures import extract_run_error
from evals.tools._common import (
    EXPORTS_DIR,
    Completeness,
    base_parser,
    langsmith_version,
    load_env,
    now_iso,
    write_jsonl_if_changed,
)

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence
    from pathlib import Path

    from langsmith import Client
    from langsmith.types.run_select_field import RunSelectField

SCHEMA_VERSION: Final[str] = "experiment-export/v1"
PAGE_SIZE: Final[int] = 100
RUN_SELECTS: Final[list[RunSelectField]] = [
    "ID",
    "NAME",
    "STATUS",
    "ERROR",
    "INPUTS",
    "OUTPUTS",
    "REFERENCE_EXAMPLE_ID",
    "START_TIME",
    "END_TIME",
    "LATENCY_SECONDS",
    "TRACE_ID",
]


# Any: LangSmith payloads are untyped JSON.
def _as_dict(obj: Any) -> dict[str, Any]:
    if obj is None:
        return {}
    if hasattr(obj, "model_dump"):
        return obj.model_dump(mode="json")
    return dict(obj)


@dataclass(slots=True)
class FetchedExperiment:
    """Everything read from LangSmith for one experiment, as plain JSON dicts."""

    # Any: LangSmith payloads are untyped JSON.
    experiment: dict[str, Any]
    dataset_examples: list[dict[str, Any]]
    examples_with_runs: list[dict[str, Any]]
    run_feedback: list[dict[str, Any]] = field(default_factory=list)
    summary_feedback: list[dict[str, Any]] = field(default_factory=list)


async def fetch_experiment(client: Client, name: str) -> FetchedExperiment:
    """Read one experiment, its dataset examples, runs and feedback from LangSmith.

    Raises:
        langsmith.utils.LangSmithNotFoundError: No experiment with this name.
        ValueError: The project is a tracing project, not a dataset experiment.
    """
    project = client.read_project(project_name=name)
    if project.reference_dataset_id is None:
        msg = f"{name!r} is a tracing project, not a dataset experiment."
        raise ValueError(msg)
    metadata: dict[str, Any] = dict((project.extra or {}).get("metadata") or {})
    experiment = {
        "id": str(project.id),
        "name": project.name,
        "dataset_id": str(project.reference_dataset_id),
        "start_time": project.start_time.isoformat() if project.start_time else None,
        "end_time": project.end_time.isoformat() if project.end_time else None,
        "metadata": metadata,
    }

    splits = metadata.get("dataset_splits")
    dataset_examples = [
        _as_dict(example)
        for example in client.list_examples(
            dataset_id=project.reference_dataset_id,
            as_of=metadata.get("dataset_version"),
            splits=splits if isinstance(splits, list) and splits else None,
        )
    ]

    examples_with_runs: list[dict[str, Any]] = []
    paginator = client.datasets.experiment_runs.query(
        str(project.reference_dataset_id),
        experiment_ids=[str(project.id)],
        page_size=PAGE_SIZE,
        selects=RUN_SELECTS,
    )
    async for item in paginator:
        examples_with_runs.append(_as_dict(item))

    run_feedback = [
        _as_dict(item) for item in client.list_feedback(session=[str(project.id)], level="run")
    ]
    summary_feedback = [
        _as_dict(item) for item in client.list_feedback(session=[str(project.id)], level="session")
    ]
    return FetchedExperiment(
        experiment=experiment,
        dataset_examples=dataset_examples,
        examples_with_runs=examples_with_runs,
        run_feedback=run_feedback,
        summary_feedback=summary_feedback,
    )


# Any: LangSmith payloads are untyped JSON.
def _feedback_record(item: Mapping[str, Any]) -> dict[str, Any]:
    source = item.get("feedback_source") or {}
    source_meta = (source.get("metadata") or {}) if isinstance(source, dict) else {}
    evaluator_run = source_meta.get("__run") or {}
    extra = item.get("extra") or {}
    return {
        "id": str(item.get("id")),
        "key": item.get("key"),
        "score": item.get("score"),
        "value": item.get("value"),
        "comment": item.get("comment"),
        "correction": item.get("correction"),
        "source_type": source.get("type") if isinstance(source, dict) else None,
        "evaluator_error": bool(extra.get("error")) if isinstance(extra, dict) else False,
        "evaluator_run_id": evaluator_run.get("run_id")
        if isinstance(evaluator_run, dict)
        else None,
        # Set by `evals.judges.JudgeResult.to_evaluation_result`; `None` for code evaluators.
        "judge_prompt": extra.get("judge_prompt") if isinstance(extra, dict) else None,
        "judge_cost_usd": extra.get("judge_cost_usd") if isinstance(extra, dict) else None,
        "created_at": str(item.get("created_at")),
    }


def _sorted_feedback(items: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    records = [_feedback_record(item) for item in items]
    return sorted(records, key=lambda r: (str(r["key"]), r["created_at"], r["id"]))


def _mean(values: Sequence[float]) -> float | None:
    return round(statistics.fmean(values), 6) if values else None


# Any: export records are JSON dicts.
def sim_user_cost_summary(run_records: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """`{"sim_user_cost_usd": total}` over runs that record it; `{}` when none do.

    The total is `None` when any recording run has an unknown cost.
    """
    recorded = [r for r in run_records if r.get("has_sim_user_cost")]
    if not recorded:
        return {}
    costs = [r.get("sim_user_cost_usd") for r in recorded]
    if any(cost is None for cost in costs):
        return {"sim_user_cost_usd": None}
    return {"sim_user_cost_usd": round(sum(float(c) for c in costs if c is not None), 8)}


# Any: export records are JSON dicts.
def judge_cost_usd(judge_feedback: Sequence[Mapping[str, Any]]) -> float | None:
    """Summed judge cost of these verdicts: `0.0` for none, `None` when any is unknown."""
    costs = [fb.get("judge_cost_usd") for fb in judge_feedback]
    if any(cost is None for cost in costs):
        return None
    return round(sum(float(cost) for cost in costs if cost is not None), 8)


# Any: export records are JSON dicts.
def run_cost_usd(record: Mapping[str, Any]) -> float | None:
    """Agent cost of one run record, retried attempts included; `None` when unknown."""
    final = record.get("total_cost_usd")
    retried = record.get("retry_cost_usd", 0.0)
    if final is None or retried is None:
        return None
    return round(float(final) + float(retried), 6)


def build_export(
    fetched: FetchedExperiment, *, exported_at: str, ls_version: str
) -> tuple[dict[str, Any], list[dict[str, Any]], Completeness]:
    """Turn fetched data into the header, the ordered records, and the completeness report."""
    check = Completeness()
    metadata = fetched.experiment["metadata"]
    raw_reps = metadata.get("num_repetitions")
    expected_reps = raw_reps if isinstance(raw_reps, int) and raw_reps > 0 else 1

    reference_by_example = {str(ex["id"]): ex for ex in fetched.dataset_examples}
    runs_by_example: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for item in fetched.examples_with_runs:
        for run in item.get("runs") or []:
            example_id = str(run.get("reference_example_id") or item.get("id"))
            runs_by_example[example_id].append(run)

    feedback_by_run: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for item in fetched.run_feedback:
        feedback_by_run[str(item.get("run_id"))].append(item)

    max_runs = max((len(runs) for runs in runs_by_example.values()), default=0)
    if not isinstance(raw_reps, int) and max_runs > 1:
        check.warn(
            f"num_repetitions is not in the experiment metadata, but an example has "
            f"{max_runs} runs; checked against 1 run per example."
        )

    records: list[dict[str, Any]] = []
    all_keys: set[str] = set()
    for example_id in sorted(set(reference_by_example) | set(runs_by_example)):
        example = reference_by_example.get(example_id)
        runs = sorted(
            runs_by_example.get(example_id, []),
            key=lambda r: (str(r.get("start_time")), str(r.get("id"))),
        )
        if example is None:
            check.warn(f"example {example_id} has runs but is not in the dataset version used.")
        for rep, run in enumerate(runs):
            outputs = run.get("outputs")
            if outputs is None and run.get("error") is None:
                check.warn(f"run {run.get('id')} (example {example_id}) has no outputs.")
            outputs_dict = outputs if isinstance(outputs, dict) else {}
            feedback = _sorted_feedback(feedback_by_run.get(str(run.get("id")), []))
            all_keys.update(str(fb["key"]) for fb in feedback)
            usage = outputs_dict.get("usage_by_node")
            records.append(
                {
                    "record": "run",
                    "example_id": example_id,
                    "rep": rep,
                    "run_id": str(run.get("id")),
                    "trace_id": run.get("trace_id"),
                    # The experiment-runs endpoint says "SUCCESS", `runs.retrieve` says
                    # "success": store one form.
                    "status": str(run["status"]).lower() if run.get("status") else None,
                    "error": run.get("error"),
                    "agent_error": outputs_dict.get("error"),
                    "start_time": run.get("start_time"),
                    "end_time": run.get("end_time"),
                    "latency_s": run.get("latency_seconds"),
                    "inputs": run.get("inputs"),
                    "reference_outputs": (example or {}).get("outputs"),
                    "outputs": outputs,
                    "feedback": feedback,
                    "usage_by_node": usage,
                    "usage_note": None
                    if usage is not None
                    else "no per-node usage in outputs (not an E2E target run)",
                    "total_cost_usd": outputs_dict.get("total_cost_usd"),
                    # Cost of attempts the failed-run policy retried; `None` = unknown.
                    # Runs made without the policy have no key and no retries.
                    "retry_cost_usd": outputs_dict.get("retry_cost_usd", 0.0),
                    # Simulated-user cost, kept apart from agent cost. Absent for
                    # runs made before it was recorded; `None` = unknown.
                    "has_sim_user_cost": "sim_user_cost_usd" in outputs_dict,
                    "sim_user_cost_usd": outputs_dict.get("sim_user_cost_usd"),
                }
            )
        for rep in range(len(runs), expected_reps if example is not None else 0):
            check.warn(f"example {example_id}: expected {expected_reps} run(s), found {len(runs)}.")
            records.append(
                {
                    "record": "missing_run",
                    "example_id": example_id,
                    "rep": rep,
                    "inputs": (example or {}).get("inputs"),
                }
            )

    run_records = [r for r in records if r["record"] == "run"]
    for key in sorted(all_keys):
        missing = [
            r["run_id"] for r in run_records if not any(fb["key"] == key for fb in r["feedback"])
        ]
        if missing:
            check.warn(f"feedback key {key!r} missing on {len(missing)} run(s): {missing}")

    evaluator_errors = [
        (r["run_id"], fb["key"])
        for r in run_records
        for fb in r["feedback"]
        if fb["evaluator_error"]
    ]
    if evaluator_errors:
        check.warn(
            f"{len(evaluator_errors)} evaluator error(s), so these scores are missing: "
            f"{evaluator_errors}"
        )

    run_errors = [
        err
        for r in run_records
        if (err := extract_run_error(run_error=r["error"], outputs=r["outputs"])) is not None
    ]
    env_errored_count = sum(1 for err in run_errors if err["is_environment"])
    agent_errored_count = len(run_errors) - env_errored_count
    error_rate = round(len(run_errors) / len(run_records), 6) if run_records else 0.0
    summary_records = _sorted_feedback(fetched.summary_feedback)
    judge_feedback = [
        fb
        for fb in [*(fb for r in run_records for fb in r["feedback"]), *summary_records]
        if fb["judge_prompt"] is not None
    ]
    costs = [run_cost_usd(r) for r in run_records]
    known_costs = [float(c) for c in costs if c is not None]
    latencies = [float(r["latency_s"]) for r in run_records if r["latency_s"] is not None]
    scores: dict[str, list[float]] = defaultdict(list)
    for r in run_records:
        for fb in r["feedback"]:
            if isinstance(fb["score"], (int, float)) and not isinstance(fb["score"], bool):
                scores[fb["key"]].append(float(fb["score"]))
            elif isinstance(fb["score"], bool):
                scores[fb["key"]].append(1.0 if fb["score"] else 0.0)

    check.counts = {
        "examples": len(reference_by_example),
        "expected_runs": len(reference_by_example) * expected_reps,
        "exported_runs": len(run_records),
        "errored_runs": len(run_errors),
        "environment_errored_runs": env_errored_count,
        "feedback": sum(len(r["feedback"]) for r in run_records),
        "evaluator_errors": len(evaluator_errors),
        "summary_feedback": len(fetched.summary_feedback),
    }
    records.append(
        {
            "record": "summary",
            "runs": len(run_records),
            "errored_runs": len(run_errors),
            "environment_errored_runs": env_errored_count,
            "agent_errored_runs": agent_errored_count,
            "error_rate": error_rate,
            "evaluator_errors": len(evaluator_errors),
            "feedback_means": {
                key: {"n": len(values), "mean": _mean(values)}
                for key, values in sorted(scores.items())
            },
            "agent_cost_usd": round(sum(known_costs), 6)
            if run_records and len(known_costs) == len(costs)
            else None,
            "runs_without_cost": len(costs) - len(known_costs),
            "judge_verdicts": len(judge_feedback),
            "judge_cost_usd": judge_cost_usd(judge_feedback),
            **sim_user_cost_summary(run_records),
            "latency_s": {
                "mean": _mean(latencies),
                "max": max(latencies) if latencies else None,
            },
            "summary_feedback": summary_records,
        }
    )
    header = {
        "record": "header",
        "schema_version": SCHEMA_VERSION,
        "exported_at": exported_at,
        "langsmith_version": ls_version,
        "experiment": fetched.experiment,
        "expected_repetitions": expected_reps,
        "counts": check.counts,
        "warnings": check.warnings,
    }
    return header, records, check


def export_path(name: str, exports_dir: Path = EXPORTS_DIR) -> Path:
    """Where the export of experiment `name` is written."""
    return exports_dir / f"{name.replace('/', '_')}.jsonl"


async def run_export(
    client: Client,
    name: str,
    *,
    dry_run: bool = False,
    exports_dir: Path = EXPORTS_DIR,
) -> tuple[Path, Completeness, bool]:
    """Fetch, build and (unless `dry_run`) write the export. Returns path, check, written."""
    fetched = await fetch_experiment(client, name)
    header, records, check = build_export(
        fetched, exported_at=now_iso(), ls_version=langsmith_version()
    )
    path = export_path(name, exports_dir)
    written = False
    if not dry_run:
        written = write_jsonl_if_changed(path, header=header, records=records)
    return path, check, written


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entry point."""
    parser = base_parser("Export one LangSmith experiment to JSONL (one row per run).")
    parser.add_argument("experiment", help="Experiment name, as shown in LangSmith.")
    args = parser.parse_args(argv)
    load_env()

    from langsmith import Client

    path, check, written = asyncio.run(run_export(Client(), args.experiment, dry_run=args.dry_run))
    print(check.report())
    if args.dry_run:
        print(f"Dry run: would write {path}")
    else:
        print(f"{'Wrote' if written else 'Unchanged'}: {path}")
    return check.exit_code(allow_partial=args.allow_partial)


if __name__ == "__main__":
    sys.exit(main())

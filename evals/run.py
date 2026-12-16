"""Run one suite as a LangSmith experiment (APPROACH §7).

Usage:
    uv run python -m evals.run <suite> --kind baseline [--split dev] [--ids a b]
        [--reps N] [--concurrency N] [--max-budget USD] [--est-per-run USD]
        [--no-budget-limit] [--dry-run]

Before anything runs, four gates must pass:
1. `dataset lint` on the suite's local file (Gate 1);
2. the LangSmith dataset version used (the suite's tag, or latest) matches the
   local file exactly, so what was linted is what runs
   (fix with `evals.tools.dataset_sync`);
3. the selected examples exist;
4. pre-run cost estimate (from past exports with the same agent configuration)
   is within the budget hard stop (when a budget cap is
   configured on the suite or via `--max-budget`).

During the run, the failed-run policy (APPROACH §7) applies automatically:
- at most 1 retry per run, only for transient provider errors, logged;
- an in-flight budget guard reserves the estimated cost of each run before it
  starts and skips runs that would not fit (spend can still pass the cap when
  runs cost more than the estimate);
- row evaluators score failed runs 0 and tag them with error type and whether
  the failure was environmental;
- `error_rate_summary_evaluator` reports error rate and environment error rate.

The experiment is named exactly `<suite>-<kind>-v<N>`, N = 1 + the highest
existing version of that name in the workspace. It is created by the runner, so
LangSmith adds no random suffix, and an existing name fails instead of being
reused. Metadata from `evals.metadata` goes on the experiment. `--dry-run`
prints the name, example count, cost estimate and metadata and calls no model.

Docs relied on (`langsmith` 0.16.12): `aevaluate(experiment=<TracerSession>)`
extends a given experiment (SDK docstring; a string prefix always gets a random
suffix); `Client.create_project(reference_dataset_id=, metadata=,
num_examples=, num_repetitions=)`; metadata keys `models` / `prompts` fill the
Experiments view columns (docs: langsmith/analyze-an-experiment).
"""

from __future__ import annotations

import argparse
import asyncio
import json
import re
import sys
from typing import TYPE_CHECKING, Final

from langsmith.evaluation import aevaluate

from evals.budget import BudgetGuard, check_budget, estimate_suite_cost, format_cost_estimate
from evals.datasets import derive_example_uuid, load_examples_from_jsonl, plan_dataset_sync
from evals.failures import (
    error_rate_summary_evaluator,
    wrap_evaluator_for_failed_runs,
    wrap_target_with_failure_policy,
)
from evals.lint import lint_file
from evals.metadata import build_metadata, configuration_hash
from evals.suites import SUITES
from evals.tools._common import EXPORTS_DIR, REPO_ROOT, load_env
from evals.tools.dataset_sync import describe_plan

if TYPE_CHECKING:
    from collections.abc import Sequence
    from pathlib import Path

    from langsmith import Client

    from evals.spec import EvalSpec
    from evals.types import SummaryEvaluatorFunc

KINDS: Final[tuple[str, ...]] = ("baseline", "ruler", "fix", "confirm", "test")
EXIT_BLOCKED: Final[int] = 1


def next_experiment_name(client: Client, suite: str, kind: str) -> tuple[str, int]:
    """`<suite>-<kind>-v<N>` with N one above the highest existing in the workspace."""
    stem = f"{suite}-{kind}-v"
    pattern = re.compile(rf"^{re.escape(stem)}(\d+)$")
    versions = [
        int(match.group(1))
        for project in client.list_projects(name_contains=stem)
        if (match := pattern.match(project.name or ""))
    ]
    number = max(versions, default=0) + 1
    return f"{stem}{number}", number


async def run_suite(
    client: Client,
    spec: EvalSpec,
    *,
    kind: str,
    splits: Sequence[str] | None = None,
    example_ids: Sequence[str] | None = None,
    repetitions: int | None = None,
    concurrency: int | None = None,
    max_budget_usd: float | None = None,
    estimated_cost_per_run_usd: float | None = None,
    disable_budget_limit: bool = False,
    dry_run: bool = False,
    repo: Path = REPO_ROOT,
    exports_dir: Path = EXPORTS_DIR,
) -> int:
    """Check the gates, then start (or with `dry_run`, describe) one experiment."""
    if kind not in KINDS:
        print(f"BLOCKED: kind {kind!r} not in {list(KINDS)}")
        return EXIT_BLOCKED
    if splits and (unknown := sorted(set(splits) - set(spec.rules.splits))):
        print(f"BLOCKED: split(s) {unknown} not in {list(spec.rules.splits)}")
        return EXIT_BLOCKED

    report = lint_file(spec.dataset_path, spec.rules)
    print(report.render())
    if report.errors:
        print(f"BLOCKED: dataset lint found {len(report.errors)} error(s) in {spec.dataset_path}")
        return EXIT_BLOCKED

    if not client.has_dataset(dataset_name=spec.dataset_name):
        print(f"BLOCKED: dataset {spec.dataset_name!r} is not in LangSmith. Push it first:")
        print(_sync_hint(spec))
        return EXIT_BLOCKED
    dataset = client.read_dataset(dataset_name=spec.dataset_name)
    used_version = list(client.list_examples(dataset_id=dataset.id, as_of=spec.dataset_tag))
    plan = plan_dataset_sync(
        dataset_id=dataset.id,
        existing=used_version,
        examples=load_examples_from_jsonl(spec.dataset_path),
    )
    if not plan.in_sync:
        version = f"tag {spec.dataset_tag!r}" if spec.dataset_tag else "the latest version"
        print(describe_plan(plan, spec.dataset_name))
        print(f"BLOCKED: {version} in LangSmith differs from {spec.dataset_path}. Sync it:")
        print(_sync_hint(spec))
        return EXIT_BLOCKED

    examples = list(
        client.list_examples(
            dataset_id=dataset.id,
            as_of=spec.dataset_tag,
            splits=list(splits) if splits else None,
            example_ids=[derive_example_uuid(dataset.id, eid) for eid in example_ids]
            if example_ids
            else None,
        )
    )
    if example_ids and len(examples) != len(set(example_ids)):
        print(f"BLOCKED: found {len(examples)} of {len(set(example_ids))} requested example(s)")
        return EXIT_BLOCKED
    if not examples:
        print("BLOCKED: no examples selected")
        return EXIT_BLOCKED

    reps = repetitions or spec.repetitions
    num_runs = len(examples) * reps
    effective_budget = (
        None
        if disable_budget_limit
        else (max_budget_usd if max_budget_usd is not None else spec.max_budget_usd)
    )
    if effective_budget is not None and effective_budget <= 0:
        print(f"BLOCKED: max budget must be positive, got {effective_budget!r}")
        return EXIT_BLOCKED

    cost_estimate = estimate_suite_cost(
        suite=spec.name,
        num_runs=num_runs,
        configuration_hash=configuration_hash(spec.configuration),
        exports_dir=exports_dir,
        override_per_run_usd=estimated_cost_per_run_usd,
        fallback_per_run_usd=spec.fallback_cost_per_run_usd,
    )
    print(format_cost_estimate(cost_estimate, max_budget_usd=effective_budget))
    if budget_block := check_budget(cost_estimate, max_budget_usd=effective_budget):
        print(f"BLOCKED: {budget_block}")
        return EXIT_BLOCKED

    name, number = next_experiment_name(client, spec.name, kind)
    metadata = build_metadata(
        repo=repo,
        suite=spec.name,
        kind=kind,
        version_number=number,
        configuration=spec.configuration,
        dataset_name=spec.dataset_name,
        dataset_version=spec.dataset_tag,
        dataset_splits=splits,
        num_repetitions=reps,
        search_cache_version=spec.search_cache_version,
        judge=spec.judge,
        simulated_user=spec.simulated_user,
    )
    print(
        f"experiment: {name} | examples: {len(examples)} | reps: {reps} | "
        f"runs: {num_runs} | evaluators: {len(spec.evaluators)}"
    )
    if metadata["git"]["dirty"]:
        print("WARNING: the checkout has uncommitted changes; the git SHA does not cover them.")
    if not metadata["provider_routing_constrained"] and spec.configuration is not None:
        print(
            "WARNING: OpenRouter routing is not constrained (one endpoint, or quantization "
            "+ price cap); runs may hit different model builds or prices."
        )
    if dry_run:
        print(json.dumps(metadata, indent=1, sort_keys=True))
        print("Dry run: no experiment created, no model called.")
        return 0

    project = client.create_project(
        name,
        description=spec.description,
        metadata=metadata,
        reference_dataset_id=dataset.id,
        num_examples=len(examples),
        num_repetitions=reps,
    )
    budget_guard = (
        BudgetGuard(
            max_budget_usd=effective_budget,
            reserve_per_run_usd=cost_estimate.mean_per_run_usd or 0.0,
        )
        if effective_budget is not None
        else None
    )
    target = wrap_target_with_failure_policy(spec.build_target(name), budget_guard=budget_guard)
    evaluators = [wrap_evaluator_for_failed_runs(ev) for ev in spec.evaluators]
    summary_evaluators: list[SummaryEvaluatorFunc] = list(spec.summary_evaluators)
    if error_rate_summary_evaluator not in summary_evaluators:
        summary_evaluators.append(error_rate_summary_evaluator)

    await aevaluate(
        target,
        data=examples,
        evaluators=evaluators,
        summary_evaluators=summary_evaluators,
        experiment=project,
        num_repetitions=reps,
        max_concurrency=concurrency or spec.concurrency,
        client=client,
    )
    if budget_guard is not None:
        stopped = " (hard stop reached)" if budget_guard.is_exceeded else ""
        print(
            f"Recorded agent spend: ${budget_guard.spent_usd:.4f} / "
            f"${budget_guard.max_budget_usd:.4f}{stopped}"
        )
    print(f"Done: {name}. Next:")
    print(f"  uv run python -m evals.tools.export_experiment {name}")
    print(f"  uv run python -m evals.tools.spend {name} --write")
    print(f"  uv run python -m evals.tools.registry {name} --write")
    return 0


def _sync_hint(spec: EvalSpec) -> str:
    tag = f" --tag {spec.dataset_tag}" if spec.dataset_tag else ""
    return (
        f"  uv run python -m evals.tools.dataset_sync {spec.dataset_path} "
        f"--dataset {spec.dataset_name}{tag}"
    )


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entry point."""
    parser = argparse.ArgumentParser(description="Run one eval suite as a LangSmith experiment.")
    parser.add_argument("suite", choices=sorted(SUITES), help="Suite to run.")
    parser.add_argument("--kind", required=True, choices=KINDS, help="Experiment kind.")
    parser.add_argument("--split", nargs="+", help="Only these splits.")
    parser.add_argument("--ids", nargs="+", help="Only these local example IDs.")
    parser.add_argument("--reps", type=int, help="Repetitions (default: the suite's).")
    parser.add_argument("--concurrency", type=int, help="Concurrency (default: the suite's).")
    parser.add_argument(
        "--max-budget",
        type=float,
        help="Hard budget cap in USD (overrides the suite default).",
    )
    parser.add_argument(
        "--est-per-run",
        type=float,
        help="Explicit estimated agent cost per run in USD (overrides exports/fallback).",
    )
    parser.add_argument(
        "--no-budget-limit",
        action="store_true",
        help="Disable the budget hard stop for this run.",
    )
    parser.add_argument("--dry-run", action="store_true", help="Check and describe; run nothing.")
    args = parser.parse_args(argv)
    load_env()

    from langsmith import Client

    return asyncio.run(
        run_suite(
            Client(),
            SUITES[args.suite](),
            kind=args.kind,
            splits=args.split,
            example_ids=args.ids,
            repetitions=args.reps,
            concurrency=args.concurrency,
            max_budget_usd=args.max_budget,
            estimated_cost_per_run_usd=args.est_per_run,
            disable_budget_limit=args.no_budget_limit,
            dry_run=args.dry_run,
        )
    )


if __name__ == "__main__":
    sys.exit(main())

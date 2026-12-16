"""Suite specification (APPROACH §7): everything the runner needs to start one experiment."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from typing import Any

from pydantic import BaseModel, ConfigDict, Field

from delve_anything.configuration import Configuration
from evals.lint import DatasetRules
from evals.types import EvaluatorFunc, SummaryEvaluatorFunc, TargetFunc


class EvalSpec(BaseModel):
    """One suite: dataset and its lint rules, target, evaluators and run defaults.

    Attributes:
        name: Suite name, the registry key and the first part of experiment names
            (`<name>-<kind>-v<N>`).
        description: Attached to every experiment of this suite.
        dataset_name: LangSmith dataset name.
        dataset_path: Local JSONL file the dataset is synced from; linted before
            every run.
        dataset_tag: Dataset version tag to run on, or `None` for the latest.
        rules: Lint rules (input contract, allowed splits, duplicate fields, ...).
        build_target: Builds the target for one experiment, given its name (the
            E2E target saves run files under that name).
        evaluators: Row-level evaluators.
        summary_evaluators: Experiment-level evaluators.
        repetitions: Default repetitions per example.
        concurrency: Default `max_concurrency` for `aevaluate`.
        configuration: Agent configuration recorded in metadata (models,
            providers per node), or `None` for suites that don't run the agent.
        search_cache_version: Search cache version the target reads, or `None`.
        judge: Judge model and prompt version, or `None` while there is no judge.
        simulated_user: Simulated-user model, provider and prompt hash, or `None`
            for suites without one.
        max_budget_usd: Default hard budget cap in USD for one run of this suite,
            or `None` when uncapped unless `--max-budget` is passed.
        fallback_cost_per_run_usd: Conservative per-run cost estimate in USD used
            only when no historical exports exist for this suite yet.
    """

    model_config = ConfigDict(frozen=True, arbitrary_types_allowed=True)

    name: str
    description: str
    dataset_name: str
    dataset_path: Path
    dataset_tag: str | None = None
    rules: DatasetRules
    build_target: Callable[[str], TargetFunc]
    evaluators: tuple[EvaluatorFunc, ...] = ()
    summary_evaluators: tuple[SummaryEvaluatorFunc, ...] = ()
    repetitions: int = Field(default=1, ge=1)
    concurrency: int = Field(default=2, ge=1)
    configuration: Configuration | None = None
    search_cache_version: str | None = None
    # Any: judge description is free-form JSON recorded in metadata.
    judge: dict[str, Any] | None = None
    # Any: simulated-user description is free-form JSON recorded in metadata.
    simulated_user: dict[str, Any] | None = None
    max_budget_usd: float | None = Field(default=None, gt=0)
    fallback_cost_per_run_usd: float | None = Field(default=None, ge=0)

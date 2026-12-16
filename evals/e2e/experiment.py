"""Run once, score many: bridge between LangSmith experiments and local run files.

The agent runs once per dataset example. The full `E2ERun` record (several MB)
is saved as a local run file; LangSmith gets only compact outputs plus the run
file's path. Evaluators read the compact outputs directly and call `load_run`
when they need intermediate artefacts (brief, plan, research notes, ...).

An evaluator change never re-runs the agent: `rescore_experiment` adds new
scores to an existing experiment from its stored outputs (APPROACH §2).

Dataset example inputs: `{"task_id": str, "question": str, "as_of": "YYYY-MM-DD"}`,
plus an optional `persona` for clarify tasks (`evals.simulated_user.Persona`).
The persona drives the simulated user and is never shown to the agent.
"""

from __future__ import annotations

import json
from datetime import date
from typing import TYPE_CHECKING, Any, Final

from langsmith.evaluation import aevaluate

from evals.e2e.target import RUNS_DIR, run_e2e_task, save_run
from evals.failures import wrap_evaluator_for_failed_runs
from evals.simulated_user import Persona, SimulatedUser

if TYPE_CHECKING:
    from collections.abc import Awaitable, Callable, Mapping, Sequence
    from pathlib import Path

    from langsmith import Client
    from langsmith.evaluation._arunner import AsyncExperimentResults

    from delve_anything.configuration import Configuration
    from evals.e2e.search_cache import SearchCache

OUTPUTS_SCHEMA: Final[str] = "e2e-outputs/v1"
RUN_FILE_KEY: Final[str] = "run_file"
DEFAULT_SCORING_CONCURRENCY: Final[int] = 4


class RunFileMissingError(FileNotFoundError):
    """The local run file behind an experiment run is not on this machine."""


# Any: run records and outputs are JSON-compatible dicts.
def compact_outputs(run: Mapping[str, Any], *, run_file: str) -> dict[str, Any]:
    """The small part of a run record that goes to LangSmith as the run's outputs.

    Args:
        run: A full run record (`E2ERun.to_dict()` or a loaded run file).
        run_file: Path of the full run file, relative to `RUNS_DIR`.
    """
    usage: Mapping[str, Mapping[str, Any]] = run.get("usage_by_node") or {}
    costs = [node.get("cost_usd") for node in usage.values()]
    known_costs = [float(cost) for cost in costs if cost is not None]
    cache = run.get("search_cache") or {}
    return {
        "schema": OUTPUTS_SCHEMA,
        RUN_FILE_KEY: run_file,
        "error": run.get("error"),
        "final_report": (run.get("artefacts") or {}).get("final_report"),
        "citation_map": run.get("citation_map"),
        "citation_map_verified": run.get("citation_map_verified"),
        "sources": [
            {"id": source.get("id"), "url": source.get("url"), "title": source.get("title")}
            for source in run.get("sources") or []
        ],
        "as_of": run.get("as_of"),
        "clarification_turns": run.get("clarification_turns") or [],
        "simulated_user": run.get("simulated_user"),
        # Kept apart from agent cost (APPROACH §7); `None` = unknown.
        "sim_user_cost_usd": (run.get("simulated_user") or {}).get("cost_usd", 0.0),
        "elapsed_s": run.get("elapsed_s"),
        "total_cost_usd": (
            round(sum(known_costs), 6) if costs and len(known_costs) == len(costs) else None
        ),
        "usage_by_node": dict(usage),
        "search_cache": {key: cache.get(key) for key in ("version", "hits", "misses")}
        if cache
        else None,
    }


# Any: LangSmith run outputs and the loaded run record are untyped JSON dicts.
def load_run(outputs: Mapping[str, Any], *, runs_dir: Path = RUNS_DIR) -> dict[str, Any]:
    """Open the full run record behind an experiment run's compact `outputs`.

    Raises:
        RunFileMissingError: `outputs` has no run file, or the file is not here.
    """
    relative = outputs.get(RUN_FILE_KEY)
    if not relative:
        msg = f"Experiment outputs have no {RUN_FILE_KEY!r}; they were not made by make_e2e_target."
        raise RunFileMissingError(msg)
    path = runs_dir / relative
    if not path.exists():
        msg = f"Run file {relative!r} is not in {runs_dir}; it is stored only where the run ran."
        raise RunFileMissingError(msg)
    return json.loads(path.read_text(encoding="utf-8"))


def make_e2e_target(
    *,
    configuration: Configuration,
    search_cache: SearchCache | None,
    run_dir_name: str,
    runs_dir: Path = RUNS_DIR,
) -> Callable[[dict[str, Any]], Awaitable[dict[str, Any]]]:
    """Build the `aevaluate` target that runs the agent once per dataset example.

    Each call runs `run_e2e_task` with the example's `as_of` and a simulated user
    built from the example's `persona` (or the fixed no-details reply), saves the full run
    file to `runs_dir / run_dir_name / <task_id>__<thread_id>.json`, and returns
    `compact_outputs` for LangSmith.

    Args:
        configuration: Agent configuration shared by all examples; `as_of` is set
            per example from its inputs.
        search_cache: Passed to `run_e2e_task` (`None` = deliberately live).
        run_dir_name: Local folder for this experiment's run files. Record it in
            the experiment metadata.
        runs_dir: Root of all run files.
    """

    # Any: LangSmith example inputs and run outputs are untyped JSON dicts.
    async def e2e_target(inputs: dict[str, Any]) -> dict[str, Any]:
        task_id = str(inputs["task_id"])
        pinned = configuration.model_copy(update={"as_of": date.fromisoformat(inputs["as_of"])})
        question = str(inputs["question"])
        persona = inputs.get("persona")
        user = SimulatedUser(
            question=question,
            persona=Persona.model_validate(persona) if persona is not None else None,
        )
        run = await run_e2e_task(
            question,
            configuration=pinned,
            search_cache=search_cache,
            answer_clarification=user,
            max_clarification_turns=user.max_turns,
        )
        run.simulated_user = user.summary()
        relative = f"{run_dir_name}/{task_id}__{run.thread_id}.json"
        save_run(run, runs_dir / relative)
        return compact_outputs(run.to_dict(), run_file=relative)

    return e2e_target


async def rescore_experiment(
    experiment: str,
    *,
    evaluators: Sequence[Callable[..., Any]],
    metadata: Mapping[str, Any] | None = None,
    max_concurrency: int = DEFAULT_SCORING_CONCURRENCY,
    client: Client | None = None,
) -> AsyncExperimentResults:
    """Add `evaluators`' scores to an existing experiment without re-running the agent.

    Evaluators see each run's compact outputs (only root runs are loaded) and
    call `load_run(outputs)` for intermediate artefacts. They get the same
    failed-run guard as `evals.run` (0 on scores, no value on measurements).
    """
    return await aevaluate(
        experiment,
        evaluators=[wrap_evaluator_for_failed_runs(evaluator) for evaluator in evaluators],
        metadata=dict(metadata) if metadata else None,
        max_concurrency=max_concurrency,
        client=client,
    )

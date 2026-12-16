"""The `e2e` suite: the 10-task working set run through the whole agent (APPROACH §3, §7).

Evaluators: the five code evaluators in `evals.e2e.evaluators` (APPROACH §6).
Judges come after the trace analysis. Stored runs can be scored again with
`rescore_experiment` (run once, score many).
"""

from __future__ import annotations

from datetime import date
from pathlib import Path
from typing import Final

from delve_anything.configuration import Configuration
from delve_anything.schemas.base import BaseAppModel
from evals.e2e.evaluators import build_e2e_evaluators
from evals.e2e.experiment import make_e2e_target
from evals.e2e.search_cache import SearchCache
from evals.lint import DatasetRules
from evals.providers import route_eval_model
from evals.simulated_user import Persona, simulated_user_metadata
from evals.spec import EvalSpec

E2E_DATASET_NAME: Final[str] = "e2e-tasks"
E2E_DATASET_PATH: Final[Path] = Path(__file__).parent / "tasks.jsonl"
# Agent cost per task, used by the pre-run estimate only until an `e2e-*` export
# exists. Not measured at full limits yet (the reduced-limit 1214 smoke run cost
# $0.072); replace with the real figure after the collection run.
E2E_FALLBACK_COST_PER_RUN_USD: Final[float] = 0.50
# Default hard stop for one experiment; `--max-budget` overrides it per run.
E2E_DEFAULT_MAX_BUDGET_USD: Final[float] = 6.00


class E2ETaskInputs(BaseAppModel):
    """Inputs of one E2E task; the contract `make_e2e_target` reads.

    `persona` is only for clarify tasks: it drives the simulated user and is
    never shown to the agent.
    """

    task_id: str
    question: str
    as_of: date
    persona: Persona | None = None


def build_e2e_spec() -> EvalSpec:
    """The E2E suite: agent on the eval model and OpenRouter routing, search cache v1."""
    configuration = route_eval_model(Configuration())
    search_cache = SearchCache()
    return EvalSpec(
        name="e2e",
        description="Whole-workflow run on the E2E working set (run once, score many).",
        dataset_name=E2E_DATASET_NAME,
        dataset_path=E2E_DATASET_PATH,
        rules=DatasetRules(
            input_model=E2ETaskInputs,
            text_fields=("question",),
            # The 10-task mix has 1-example slices by design (simple, format, clarify).
            min_slice_size=1,
        ),
        evaluators=build_e2e_evaluators(),
        build_target=lambda experiment_name: make_e2e_target(
            configuration=configuration,
            search_cache=search_cache,
            run_dir_name=experiment_name,
        ),
        repetitions=1,
        concurrency=2,
        configuration=configuration,
        search_cache_version=search_cache.version,
        max_budget_usd=E2E_DEFAULT_MAX_BUDGET_USD,
        fallback_cost_per_run_usd=E2E_FALLBACK_COST_PER_RUN_USD,
        simulated_user=simulated_user_metadata(),
    )

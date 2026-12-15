"""The `e2e` suite: the 10-task working set run through the whole agent (APPROACH §3, §7).

No evaluators yet: the E2E evaluator set is decided with the owner later
(ROADMAP "Decide together"). Until then a run only collects outputs, which can
be scored afterwards with `rescore_experiment` (run once, score many).
"""

from __future__ import annotations

from datetime import date
from pathlib import Path
from typing import Final

from delve_anything.configuration import Configuration
from delve_anything.schemas.base import BaseAppModel
from evals.e2e.experiment import make_e2e_target
from evals.e2e.search_cache import SearchCache
from evals.lint import DatasetRules
from evals.providers import pin_provider
from evals.spec import EvalSpec

E2E_DATASET_NAME: Final[str] = "e2e-tasks"
E2E_DATASET_PATH: Final[Path] = Path(__file__).parent / "tasks.jsonl"


class E2ETaskInputs(BaseAppModel):
    """Inputs of one E2E task; the contract `make_e2e_target` reads."""

    task_id: str
    question: str
    as_of: date


def build_e2e_spec() -> EvalSpec:
    """The E2E suite: agent pinned to the eval model and provider, search cache v1."""
    configuration = pin_provider(Configuration())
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
        build_target=lambda experiment_name: make_e2e_target(
            configuration=configuration,
            search_cache=search_cache,
            run_dir_name=experiment_name,
        ),
        repetitions=1,
        concurrency=2,
        configuration=configuration,
        search_cache_version=search_cache.version,
    )

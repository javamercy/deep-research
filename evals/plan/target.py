"""Target for the `plan` suite: run the real `create_plan` node on frozen inputs.

Example inputs are exactly what `create_plan` reads from scoping state
(`research_brief`, `landscape_context`) plus the `as_of` date its prompt shows.
The node is called directly with the eval configuration as its runtime context,
so no other scoping node runs.

Outputs:
- `research_plan`: the plan as a JSON dict (`ResearchPlan.model_dump`).
- `total_cost_usd`: OpenRouter-reported agent cost of the call, retries
  included (`None` when any attempt reported no cost).
- `usage`: calls and tokens; `elapsed_s`: wall time.
- `error`: set when the node ended with `run_status="failed"`, so the failed-run
  policy scores the run 0 instead of grading a missing plan.

`create_plan` passes its `config` to the model call, so the usage callback in
the config sees every model attempt.
"""

from __future__ import annotations

import time
from datetime import date
from typing import TYPE_CHECKING, Any, Final

from langgraph.runtime import Runtime
from langgraph.types import Command

from delve_anything.schemas.research_plan import ResearchPlan
from delve_anything.workflows.scoping import create_plan
from evals.configuration import create_eval_config
from evals.failures import describe_failed_run_status
from evals.llm_usage import UsageCallback

if TYPE_CHECKING:
    from collections.abc import Awaitable, Callable, Mapping

    from delve_anything.configuration import Configuration

_DURATION_DECIMALS: Final[int] = 2


class PlanTargetError(RuntimeError):
    """`create_plan` returned something other than a plan or a clean failure."""


# Any: example inputs and target outputs are JSON dicts.
def _update_of(result: object) -> Mapping[str, Any]:
    if isinstance(result, Command) and isinstance(result.update, dict):
        return result.update
    msg = f"create_plan returned {type(result).__name__}, not a Command with an update dict."
    raise PlanTargetError(msg)


def _plan_dict(plan: object) -> dict[str, Any]:
    if isinstance(plan, ResearchPlan):
        return plan.model_dump(mode="json")
    if isinstance(plan, dict):
        return ResearchPlan.model_validate(plan).model_dump(mode="json")
    msg = f"create_plan returned research_plan of type {type(plan).__name__}."
    raise PlanTargetError(msg)


def make_plan_target(
    configuration: Configuration,
) -> Callable[[dict[str, Any]], Awaitable[dict[str, Any]]]:
    """Build the target: one `create_plan` call per example, dated by its `as_of`.

    Args:
        configuration: Agent configuration (models, routing); `as_of` is set per
            example from its inputs.
    """

    async def target(inputs: dict[str, Any]) -> dict[str, Any]:
        pinned = configuration.model_copy(update={"as_of": date.fromisoformat(inputs["as_of"])})
        state = {
            "research_brief": inputs["research_brief"],
            "landscape_context": inputs.get("landscape_context") or "",
        }
        callback = UsageCallback()
        config = create_eval_config()
        config["callbacks"] = [callback]
        start = time.perf_counter()
        # Pyrefly: `create_plan` is typed for `ScopingState`; the two keys it reads are given.
        result = await create_plan(state, config, Runtime(context=pinned))  # pyrefly: ignore [bad-argument-type]
        elapsed = round(time.perf_counter() - start, _DURATION_DECIMALS)
        update = _update_of(result)
        outputs: dict[str, Any] = {
            "total_cost_usd": callback.usage.total_cost_usd,
            "usage": callback.usage.to_dict(),
            "elapsed_s": elapsed,
        }
        if update.get("run_status") == "failed":
            outputs["error"] = describe_failed_run_status(update.get("recovery_events") or [])
            outputs["research_plan"] = None
            return outputs
        outputs["research_plan"] = _plan_dict(update.get("research_plan"))
        return outputs

    return target

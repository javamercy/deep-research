"""Shared runtime configuration, model defaults, and LangGraph eval helpers."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any
from uuid import uuid4

from langchain_core.runnables import RunnableConfig
from langgraph.runtime import Runtime
from langsmith import get_current_run_tree
from pydantic import Field

from delve_anything.configuration import Configuration, LLMModelConfig
from delve_anything.schemas.base import BaseAppModel
from evals.judges import judge_llm_config
from evals.simulated_user import simulated_user_llm_config

if TYPE_CHECKING:
    from langgraph.store.base import BaseStore


class EvalConfiguration(BaseAppModel):
    """Runtime configuration for evaluation judges, simulated users, and runner defaults.

    Attributes:
        scoping_judge_llm_config: Model settings for scoping LLM-as-a-judge
            evaluators.
        simulated_user_llm_config: Model settings for simulated user replies
            during interactive evaluations.
        judge_max_retries: Maximum total attempts per structured judge call.
        max_clarification_turns: Maximum clarification interrupts answered in
            end-to-end scoping evaluations before stopping.
        experiment_repetitions: Default `num_repetitions` passed to LangSmith
            `aevaluate`.
        concurrent_evaluations: Default `max_concurrency` passed to LangSmith
            `aevaluate`.
        max_concurrent_llm_calls: Maximum simultaneous in-flight LLM calls per
            evaluation run for judges and simulated users.
    """

    # The one eval judge (`evals.judges`): Claude Haiku 5.5, pinned to Anthropic.
    scoping_judge_llm_config: LLMModelConfig = Field(default_factory=judge_llm_config)
    # The one simulated user (`evals.simulated_user`): Hy4 Flash, pinned to Pearl Research fp8.
    simulated_user_llm_config: LLMModelConfig = Field(default_factory=simulated_user_llm_config)
    judge_max_retries: int = Field(default=3, ge=1)
    max_clarification_turns: int = Field(default=2, ge=1)
    experiment_repetitions: int = Field(default=3, ge=1)
    concurrent_evaluations: int = Field(default=6, ge=1)
    max_concurrent_llm_calls: int = Field(default=15, ge=1)


# Any: LangGraph `RunnableConfig.configurable` accepts arbitrary per-run values.
def create_eval_config(**values: Any) -> RunnableConfig:
    """Build a `RunnableConfig` with a fresh `thread_id` and LangSmith trace metadata.

    When called inside an active LangSmith run tree, attaches `thread_id` to
    the run's metadata so downstream evaluators and trace exports can correlate
    the LangGraph session.

    Args:
        **values: Extra entries merged into `config["configurable"]`.
    """
    thread_id = str(uuid4())
    if run_tree := get_current_run_tree():
        run_tree.add_metadata({"thread_id": thread_id})

    return RunnableConfig(configurable={"thread_id": thread_id, **values})


# Any: forwarded verbatim to `Configuration(**values)`, whose fields span multiple types.
def create_eval_runtime(*, store: BaseStore | None = None, **values: Any) -> Runtime[Configuration]:
    """Build a LangGraph `Runtime[Configuration]` for direct node evaluations.

    Args:
        store: Optional LangGraph store injected into the node runtime.
        **values: Field overrides forwarded to `Configuration`.
    """
    return Runtime(context=Configuration(**values), store=store)

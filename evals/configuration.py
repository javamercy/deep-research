"""Shared runtime configuration, model defaults, and LangGraph eval helpers."""

from __future__ import annotations

import copy
from functools import partial
from typing import TYPE_CHECKING, Any, Final
from uuid import uuid4

from langchain_core.runnables import RunnableConfig
from langgraph.runtime import Runtime
from langsmith import get_current_run_tree
from pydantic import Field

from delve_anything.configuration import Configuration, LLMModelConfig
from delve_anything.schemas.base import BaseAppModel

if TYPE_CHECKING:
    from collections.abc import Mapping

    from langgraph.store.base import BaseStore

_DEFAULT_SCOPING_JUDGE_MODEL: Final[str] = "openrouter:z-ai/glm-5.3-flash:floor"
_DEFAULT_SIMULATED_USER_MODEL: Final[str] = "openrouter:tencent/hy4-flash:floor"
# Any: heterogeneous provider kwargs forwarded verbatim to `init_chat_model`.
_DEFAULT_OPENROUTER_PROVIDER_KWARGS: Final[Mapping[str, Any]] = {
    "openrouter_provider": {
        "ignore": ["open-inference", "morph", "wafer"],
        "require_parameters": True,
        "allow_fallbacks": True,
    },
    "streaming": True,
}
# Any: heterogeneous structured-output kwargs forwarded to `with_structured_output`.
_DEFAULT_STRUCTURED_OUTPUT_KWARGS: Final[Mapping[str, Any]] = {
    "method": "json_schema",
    "strict": True,
}


def _build_default_llm_config(
    *,
    model: str,
    max_output_tokens: int,
    reasoning_effort: str | None = None,
    temperature: float | None = None,
    is_structured: bool = True,
) -> LLMModelConfig:
    """Build an isolated default `LLMModelConfig` for an evaluation role."""
    return LLMModelConfig(
        model=model,
        reasoning_effort=reasoning_effort,
        temperature=temperature,
        max_output_tokens=max_output_tokens,
        provider_kwargs=copy.deepcopy(dict(_DEFAULT_OPENROUTER_PROVIDER_KWARGS)),
        structured_output_kwargs=(dict(_DEFAULT_STRUCTURED_OUTPUT_KWARGS) if is_structured else {}),
    )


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

    scoping_judge_llm_config: LLMModelConfig = Field(
        default_factory=partial(
            _build_default_llm_config,
            model=_DEFAULT_SCOPING_JUDGE_MODEL,
            reasoning_effort="high",
            max_output_tokens=32_000,
        )
    )
    simulated_user_llm_config: LLMModelConfig = Field(
        default_factory=partial(
            _build_default_llm_config,
            model=_DEFAULT_SIMULATED_USER_MODEL,
            temperature=0.0,
            max_output_tokens=8_192,
        )
    )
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

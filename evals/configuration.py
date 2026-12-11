"""Shared runtime configuration and model defaults for evaluation targets."""

from collections.abc import Mapping
from typing import Any
from uuid import uuid4

from langchain_core.runnables import RunnableConfig
from langgraph.runtime import Runtime
from langgraph.store.base import BaseStore
from langsmith import get_current_run_tree
from pydantic import Field

from deep_research.configuration import Configuration, LLMModelConfig
from deep_research.schemas import FrozenBaseModel

_DEFAULT_OPENROUTER_PROVIDER_KWARGS: Mapping[str, Any] = {
    "openrouter_provider": {
        "ignore": ["open-inference", "morph", "wafer"],
        "require_parameters": True,
        "allow_fallbacks": True,
    },
    "streaming": True,
}
_DEFAULT_OPENROUTER_STRUCTURED_OUTPUT_KWARGS: Mapping[str, Any] = {
    "method": "json_schema",
    "strict": True,
}


class EvalConfiguration(FrozenBaseModel):
    """Runtime configuration for evaluation judges, simulated users, and runner defaults."""

    scoping_judge_llm_config: LLMModelConfig = LLMModelConfig(
        model="openrouter:z-ai/glm-5.3-flash:floor",
        reasoning_effort="high",
        max_output_tokens=32_000,
        provider_kwargs=dict(_DEFAULT_OPENROUTER_PROVIDER_KWARGS),
        structured_output_kwargs=dict(_DEFAULT_OPENROUTER_STRUCTURED_OUTPUT_KWARGS),
    )
    simulated_user_llm_config: LLMModelConfig = LLMModelConfig(
        model="openrouter:tencent/hy4-flash:floor",
        temperature=0.0,
        max_output_tokens=8_192,
        provider_kwargs=dict(_DEFAULT_OPENROUTER_PROVIDER_KWARGS),
        structured_output_kwargs=dict(_DEFAULT_OPENROUTER_STRUCTURED_OUTPUT_KWARGS),
    )
    judge_max_retries: int = Field(default=3, ge=1)
    max_clarification_turns: int = Field(default=2, ge=1)
    experiment_repetitions: int = Field(default=3, ge=1)
    concurrent_evaluations: int = Field(default=6, ge=1)
    max_concurrent_llm_calls: int = Field(default=15, ge=1)


def create_eval_config(**values: Any) -> RunnableConfig:
    """Build a `RunnableConfig` with a fresh `thread_id` and LangSmith trace metadata."""
    thread_id = str(uuid4())
    if run_tree := get_current_run_tree():
        run_tree.add_metadata({"thread_id": thread_id})

    return RunnableConfig(configurable={"thread_id": thread_id, **values})


def create_eval_runtime(*, store: BaseStore | None = None, **values: Any) -> Runtime[Configuration]:
    """Build a LangGraph `Runtime[Configuration]` for direct node evaluations."""
    return Runtime(context=Configuration(**values), store=store)

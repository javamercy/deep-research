"""Shared runtime configuration and model defaults for evaluation targets."""

from typing import Any
from uuid import uuid4

from langchain_core.runnables import RunnableConfig
from langgraph.runtime import Runtime
from langgraph.store.base import BaseStore
from langsmith import get_current_run_tree

from deep_research.configuration import Configuration, LLMModelConfig

_DEFAULT_OPENROUTER_PROVIDER_KWARGS: dict[str, Any] = {
    "openrouter_provider": {
        "ignore": ["open-inference", "morph", "wafer"],
        "require_parameters": True,
        "allow_fallbacks": True,
    },
    "streaming": True,
}
_DEFAULT_STRUCTURED_OUTPUT_KWARGS: dict[str, Any] = {
    "method": "json_schema",
    "strict": True,
}

SIMULATED_USER_LLM_CONFIG = LLMModelConfig(
    model="openrouter:tencent/hy4-flash:floor",
    temperature=0.0,
    max_output_tokens=8_192,
    provider_kwargs=dict(_DEFAULT_OPENROUTER_PROVIDER_KWARGS),
    structured_output_kwargs=dict(_DEFAULT_STRUCTURED_OUTPUT_KWARGS),
)


def create_eval_config(**values: Any) -> RunnableConfig:
    """Build a `RunnableConfig` with a fresh `thread_id` and LangSmith trace metadata."""
    thread_id = str(uuid4())

    if run_tree := get_current_run_tree():
        run_tree.add_metadata({"thread_id": thread_id})

    return RunnableConfig(configurable={"thread_id": thread_id, **values})


def create_eval_runtime(*, store: BaseStore | None = None, **values: Any) -> Runtime[Configuration]:
    """Build a LangGraph `Runtime[Configuration]` for direct node evaluations."""
    return Runtime(context=Configuration(**values), store=store)

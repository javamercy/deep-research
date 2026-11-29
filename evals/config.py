from typing import Any
from uuid import uuid4

from langchain_core.runnables import RunnableConfig
from langgraph.runtime import Runtime
from langgraph.store.base import BaseStore
from langsmith import get_current_run_tree

from deep_research.configuration import Configuration, LLMModel, LLMModelConfig

SIMULATED_USER_LLM_CONFIG = LLMModelConfig(
    model=LLMModel.HY4_FLASH,
    temperature=0.0,
    max_output_tokens=8_192,
)


def create_eval_config(**values: Any) -> RunnableConfig:
    thread_id = str(uuid4())

    if run_tree := get_current_run_tree():
        run_tree.add_metadata({"thread_id": thread_id})

    return RunnableConfig(configurable={"thread_id": thread_id, **values})


def create_eval_runtime(*, store: BaseStore | None = None, **values: Any) -> Runtime[Configuration]:
    return Runtime(context=Configuration(**values), store=store)

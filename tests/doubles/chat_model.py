"""Scripted stand-in for provider chat models, injected at `init_chat_model`."""

from collections.abc import Awaitable, Callable, Sequence
from typing import Any

import pytest
from langchain_core.callbacks import AsyncCallbackManagerForLLMRun, CallbackManagerForLLMRun
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from pydantic import BaseModel, Field, SkipValidation


def build_tool_response(*outputs: BaseModel) -> AIMessage:
    """Build the `AIMessage` a provider returns when it calls one tool per item in `outputs`."""
    return AIMessage(
        content="",
        tool_calls=[
            {
                "name": type(output).__name__,
                "args": output.model_dump(mode="json"),
                "id": f"call_{position}",
            }
            for position, output in enumerate(outputs, start=1)
        ],
    )


type ScriptedResponse = AIMessage | BaseException | Callable[[], Awaitable[AIMessage]]


class ScriptedChatModel(BaseChatModel):
    """Chat model that plays `responses` in order and records every prompt it receives.

    Exceptions in `responses` are raised in place of a reply, and async callables
    are awaited to produce a reply (useful for deterministic mid-call cancellation
    or concurrency tests). A call beyond the script fails the test: LangChain's own
    fakes cycle instead, which hides unexpected extra calls.
    """

    model_id: str
    # Pydantic would otherwise try to coerce exceptions or callables into `AIMessage`.
    responses: SkipValidation[list[ScriptedResponse]]
    received_prompts: list[list[BaseMessage]] = Field(default_factory=list)

    @property
    def _llm_type(self) -> str:
        return "scripted-chat-model"

    # Any: signature fixed by `BaseChatModel.bind_tools`.
    def bind_tools(self, tools: Sequence[Any], **kwargs: Any) -> "ScriptedChatModel":
        """Accept any tools, since scripted replies already contain the tool calls."""
        return self

    def _generate(
        self,
        messages: list[BaseMessage],
        stop: list[str] | None = None,
        run_manager: CallbackManagerForLLMRun | None = None,
        **kwargs: Any,  # Any: signature fixed by `BaseChatModel._generate`.
    ) -> ChatResult:
        call_index = len(self.received_prompts)
        self.received_prompts.append(list(messages))
        if call_index >= len(self.responses):
            pytest.fail(f"Unscripted call {call_index + 1} to model {self.model_id!r}.")

        response = self.responses[call_index]
        if isinstance(response, BaseException):
            raise response
        if callable(response):
            raise TypeError(
                "Async callable scripted responses require async invocation (`ainvoke`)."
            )
        return ChatResult(generations=[ChatGeneration(message=response)])

    async def _agenerate(
        self,
        messages: list[BaseMessage],
        stop: list[str] | None = None,
        run_manager: AsyncCallbackManagerForLLMRun | None = None,
        **kwargs: Any,  # Any: signature fixed by `BaseChatModel._agenerate`.
    ) -> ChatResult:
        call_index = len(self.received_prompts)
        self.received_prompts.append(list(messages))
        if call_index >= len(self.responses):
            pytest.fail(f"Unscripted call {call_index + 1} to model {self.model_id!r}.")

        response = self.responses[call_index]
        if isinstance(response, BaseException):
            raise response
        if callable(response):
            message = await response()
            return ChatResult(generations=[ChatGeneration(message=message)])
        return ChatResult(generations=[ChatGeneration(message=response)])


class ScriptedChatModels:
    """Registry of scripted models that replaces `init_chat_model`.

    Models are keyed by model ID, so parallel graph branches using different
    roles stay deterministic whatever order they run in.
    """

    def __init__(self) -> None:
        self._model_by_id: dict[str, ScriptedChatModel] = {}
        self._unknown_model_ids: list[str] = []

    def script(self, model_id: str, *responses: ScriptedResponse) -> ScriptedChatModel:
        """Register the replies for `model_id` and return its model for inspection."""
        model = ScriptedChatModel(model_id=model_id, responses=list(responses))
        self._model_by_id[model_id] = model
        return model

    # Any: mirrors the provider kwargs accepted by `init_chat_model`.
    def create(self, model_id: str, **kwargs: Any) -> ScriptedChatModel:
        """Return the model scripted for `model_id`, failing the test when there is none."""
        if model_id not in self._model_by_id:
            self._unknown_model_ids.append(model_id)
            pytest.fail(f"Model {model_id!r} was requested but never scripted.")
        return self._model_by_id[model_id]

    def all_received_prompts(self) -> list[list[BaseMessage]]:
        """Return every prompt any scripted model received, across all roles."""
        return [prompt for model in self._model_by_id.values() for prompt in model.received_prompts]

    def find_violations(self) -> list[str]:
        """Describe every unscripted use, including those production code swallowed."""
        overrun_models = [
            f"{model.model_id!r} was called {len(model.received_prompts)} time(s), "
            f"scripted for {len(model.responses)}"
            for model in self._model_by_id.values()
            if len(model.received_prompts) > len(model.responses)
        ]
        return [f"{model_id!r} was never scripted" for model_id in self._unknown_model_ids] + (
            overrun_models
        )

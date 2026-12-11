"""Provider-agnostic chat and structured-output model factories."""

from __future__ import annotations

import asyncio
import json
from collections import OrderedDict
from typing import TYPE_CHECKING, Any, Final, Literal, cast
from weakref import WeakKeyDictionary

from langchain.chat_models import init_chat_model
from langchain_core.runnables import Runnable, RunnableLambda

from deep_research.concurrency import acquire_llm_slot

if TYPE_CHECKING:
    from collections.abc import AsyncIterator, Callable, Sequence

    from langchain_core.language_models import BaseChatModel, LanguageModelInput
    from langchain_core.messages import AIMessage
    from langchain_core.runnables import RunnableConfig
    from langchain_core.tools import BaseTool
    from pydantic import BaseModel

    from deep_research.configuration import LLMModelConfig

_MAX_MODEL_CACHE_SIZE: Final[int] = 32
_MILLISECONDS_PER_SECOND: Final[int] = 1000
# Outer `.with_retry` owns backoff sleeps outside the concurrency bulkhead, so SDK retries stay off.
_SDK_RETRIES_DISABLED: Final[int] = 0
# `ChatGoogleGenerativeAI` counts total attempts, so `1` disables SDK retries.
_GOOGLE_GENAI_SINGLE_ATTEMPT: Final[int] = 1

_LOOP_MODEL_CACHES: WeakKeyDictionary[
    asyncio.AbstractEventLoop,
    OrderedDict[tuple[str, str, str], BaseChatModel],
] = WeakKeyDictionary()


class _ConcurrencyLimitedRunnable[InputT, OutputT](Runnable[InputT, OutputT]):
    """Runnable wrapper that acquires an LLM bulkhead slot per async attempt."""

    def __init__(
        self,
        bound: Runnable[InputT, OutputT],
        *,
        session_id: str | None = None,
        max_concurrent_llm_calls: int | None = None,
        max_concurrent_summarizations: int | None = None,
        is_summarization: bool = False,
    ) -> None:
        super().__init__()
        self._bound = bound
        self._session_id = session_id
        self._max_concurrent_llm_calls = max_concurrent_llm_calls
        self._max_concurrent_summarizations = max_concurrent_summarizations
        self._is_summarization = is_summarization

    def invoke(
        self,
        input: InputT,
        config: RunnableConfig | None = None,
        **kwargs: Any,  # Any: matches LangChain `Runnable.invoke` keyword forwarding.
    ) -> OutputT:
        """Delegate synchronous calls directly to the bound runnable."""
        return self._bound.invoke(input, config=config, **kwargs)

    async def ainvoke(
        self,
        input: InputT,
        config: RunnableConfig | None = None,
        **kwargs: Any,  # Any: matches LangChain `Runnable.ainvoke` keyword forwarding.
    ) -> OutputT:
        """Acquire an LLM concurrency slot for the duration of one async call."""
        async with acquire_llm_slot(
            session_id=self._session_id,
            max_concurrent_llm_calls=self._max_concurrent_llm_calls,
            max_concurrent_summarizations=self._max_concurrent_summarizations,
            is_summarization=self._is_summarization,
        ):
            return await self._bound.ainvoke(input, config=config, **kwargs)

    async def astream(
        self,
        input: InputT,
        config: RunnableConfig | None = None,
        **kwargs: Any,  # Any: matches LangChain `Runnable.astream` keyword forwarding.
    ) -> AsyncIterator[OutputT]:
        """Acquire an LLM concurrency slot across an async streaming response."""
        async with acquire_llm_slot(
            session_id=self._session_id,
            max_concurrent_llm_calls=self._max_concurrent_llm_calls,
            max_concurrent_summarizations=self._max_concurrent_summarizations,
            is_summarization=self._is_summarization,
        ):
            async for chunk in self._bound.astream(input, config=config, **kwargs):
                yield chunk


def _build_standard_kwargs(
    llm_config: LLMModelConfig,
) -> dict[str, Any]:  # Any: heterogeneous kwargs forwarded to `init_chat_model`.
    """Build standard LangChain `init_chat_model` kwargs with SDK retries disabled."""
    kwargs: dict[str, Any] = {}  # Any: provider kwargs vary in value type across SDKs.
    if llm_config.temperature is not None:
        kwargs["temperature"] = llm_config.temperature
    if llm_config.max_output_tokens is not None:
        kwargs["max_tokens"] = llm_config.max_output_tokens
    if llm_config.reasoning_effort is not None:
        kwargs["reasoning_effort"] = llm_config.reasoning_effort
    if llm_config.timeout_seconds is not None:
        kwargs["timeout"] = llm_config.timeout_seconds
    if llm_config.max_retries is not None:
        kwargs["max_retries"] = _SDK_RETRIES_DISABLED
    return {**kwargs, **llm_config.provider_kwargs}


def _build_google_genai_kwargs(
    llm_config: LLMModelConfig,
) -> dict[str, Any]:  # Any: heterogeneous kwargs forwarded to `init_chat_model`.
    """Build `ChatGoogleGenerativeAI` kwargs with SDK retries disabled (`max_retries=1`)."""
    kwargs = _build_standard_kwargs(llm_config)
    if llm_config.max_retries is not None and "max_retries" not in llm_config.provider_kwargs:
        kwargs["max_retries"] = _GOOGLE_GENAI_SINGLE_ATTEMPT
    return kwargs


def _build_openrouter_kwargs(
    llm_config: LLMModelConfig,
    *,
    session_id: str | None,
) -> dict[str, Any]:  # Any: heterogeneous kwargs forwarded to `init_chat_model`.
    """Build `ChatOpenRouter` kwargs (ms timeout, `reasoning` dict, session ID, SDK retries disabled)."""
    kwargs: dict[str, Any] = {}  # Any: OpenRouter kwargs mix primitives and nested dicts.
    if llm_config.temperature is not None:
        kwargs["temperature"] = llm_config.temperature
    if llm_config.max_output_tokens is not None:
        kwargs["max_completion_tokens"] = llm_config.max_output_tokens
    if llm_config.reasoning_effort is not None:
        kwargs["reasoning"] = {"effort": llm_config.reasoning_effort}
    if llm_config.timeout_seconds is not None:
        kwargs["request_timeout"] = int(llm_config.timeout_seconds * _MILLISECONDS_PER_SECOND)
    if llm_config.max_retries is not None:
        kwargs["max_retries"] = _SDK_RETRIES_DISABLED
    if session_id is not None:
        kwargs["session_id"] = session_id
    return {**kwargs, **llm_config.provider_kwargs}


def _build_ollama_kwargs(
    llm_config: LLMModelConfig,
) -> dict[str, Any]:  # Any: heterogeneous kwargs forwarded to `init_chat_model`.
    """Build `ChatOllama` kwargs (`num_predict` and `client_kwargs` timeout)."""
    kwargs: dict[str, Any] = {}  # Any: Ollama kwargs mix primitives and nested `client_kwargs`.
    if llm_config.temperature is not None:
        kwargs["temperature"] = llm_config.temperature
    if llm_config.max_output_tokens is not None:
        kwargs["num_predict"] = llm_config.max_output_tokens

    provider_kwargs = dict(llm_config.provider_kwargs)
    if llm_config.timeout_seconds is not None:
        client_kwargs = {
            "timeout": llm_config.timeout_seconds,
            **provider_kwargs.pop("client_kwargs", {}),
        }
        kwargs["client_kwargs"] = client_kwargs

    return {**kwargs, **provider_kwargs}


def _build_provider_kwargs(
    provider: str,
    llm_config: LLMModelConfig,
    *,
    session_id: str | None,
) -> dict[str, Any]:  # Any: heterogeneous kwargs forwarded to `init_chat_model`.
    """Dispatch provider-specific `init_chat_model` keyword argument construction."""
    match provider:
        case "google_genai":
            return _build_google_genai_kwargs(llm_config)
        case "openrouter":
            return _build_openrouter_kwargs(llm_config, session_id=session_id)
        case "ollama":
            return _build_ollama_kwargs(llm_config)
        case _:
            return _build_standard_kwargs(llm_config)


def _create_chat_model(
    llm_config: LLMModelConfig,
    *,
    session_id: str | None = None,
) -> BaseChatModel:
    """Instantiate or reuse a loop-scoped `BaseChatModel` (disabling SDK retries when configured).

    When called inside a running asyncio event loop with JSON-serializable
    kwargs, reuses a bounded LRU-cached `BaseChatModel` (up to
    `_MAX_MODEL_CACHE_SIZE` entries per loop) to share HTTP connection pools
    across parallel calls.
    """
    provider, model_id = parse_model_spec(llm_config.model)
    kwargs = _build_provider_kwargs(provider, llm_config, session_id=session_id)

    try:
        loop = asyncio.get_running_loop()
        cache_key = (
            provider,
            model_id,
            json.dumps(kwargs, sort_keys=True, separators=(",", ":")),
        )
    except (RuntimeError, TypeError):
        return init_chat_model(model_id, model_provider=provider, **kwargs)

    cache = _LOOP_MODEL_CACHES.setdefault(loop, OrderedDict())
    cached_model = cache.get(cache_key)
    if cached_model is not None:
        cache.move_to_end(cache_key)
        return cached_model

    model = init_chat_model(model_id, model_provider=provider, **kwargs)
    cache[cache_key] = model
    if len(cache) > _MAX_MODEL_CACHE_SIZE:
        cache.popitem(last=False)
    return model


def _wrap_runnable_with_concurrency_and_retry[InputT, OutputT](
    runnable: Runnable[InputT, OutputT],
    *,
    session_id: str | None,
    max_concurrent_llm_calls: int | None,
    max_concurrent_summarizations: int | None,
    is_summarization: bool,
    attempts: int | None,
) -> Runnable[InputT, OutputT]:
    """Wrap `runnable` with per-attempt concurrency limiting inside outer retries."""
    limited_runnable: Runnable[InputT, OutputT] = _ConcurrencyLimitedRunnable(
        runnable,
        session_id=session_id,
        max_concurrent_llm_calls=max_concurrent_llm_calls,
        max_concurrent_summarizations=max_concurrent_summarizations,
        is_summarization=is_summarization,
    )
    if attempts is not None and attempts > 1:
        return limited_runnable.with_retry(stop_after_attempt=attempts)
    return limited_runnable


def _validate_plain_text_response(message: AIMessage) -> AIMessage:
    """Ensure `message` contains non-empty plain text with no emitted tool calls."""
    if message.tool_calls or message.invalid_tool_calls:
        names = [tool_call["name"] for tool_call in message.tool_calls] + [
            tool_call.get("name") or "unknown" for tool_call in message.invalid_tool_calls
        ]
        raise ValueError(f"Expected plain text response without tool calls, got {names}.")

    if not message.text.strip():
        raise ValueError("Expected non-empty plain text response.")

    return message


def _parse_tool_output[OutputT: BaseModel](
    message: AIMessage,
    output_schema: type[OutputT],
) -> OutputT:
    """Validate and parse a single expected tool call from `message` into `output_schema`."""
    expected_name = output_schema.__name__

    if message.invalid_tool_calls:
        matching_invalid = next(
            (
                tool_call
                for tool_call in message.invalid_tool_calls
                if tool_call.get("name") == expected_name
            ),
            None,
        )
        if matching_invalid is not None:
            raise ValueError(
                f"Invalid tool call for {expected_name!r}: {matching_invalid.get('error')}"
            )
        invalid_details = [
            f"{tool_call.get('name')}: {tool_call.get('error')}"
            for tool_call in message.invalid_tool_calls
        ]
        raise ValueError(
            f"Model emitted invalid tool call(s) instead of {expected_name!r}: {invalid_details}"
        )

    if len(message.tool_calls) != 1 or message.tool_calls[0]["name"] != expected_name:
        called_names = [tool_call["name"] for tool_call in message.tool_calls]
        raise ValueError(
            f"Expected a single {expected_name!r} tool call, got {called_names or 'none'}."
        )

    return output_schema.model_validate(message.tool_calls[0]["args"])


def parse_model_spec(model: str) -> tuple[str, str]:
    """Split a `'provider:model'` string into `(normalized_provider, model_id)`.

    Normalizes the provider prefix to lowercase with underscores (for example,
    `'google-genai'` becomes `'google_genai'`) and preserves any colons inside
    `model_id` (such as OpenRouter `:floor` or Ollama `:8b` suffixes).

    Raises:
        ValueError: If `model` is missing a non-empty `'provider'` prefix or
            model ID.
    """
    raw_provider, separator, raw_model_id = model.strip().partition(":")
    provider = raw_provider.strip().replace("-", "_").lower()
    model_id = raw_model_id.strip()

    if not separator or not model_id or not provider:
        raise ValueError(
            f"Model {model!r} must use 'provider:model' format "
            "(for example, 'openrouter:deepseek/deepseek-v4.1-flash-1017:floor', "
            "'openai:gpt-6-luna', or 'anthropic:claude-sonnet-5.5')."
        )

    return provider, model_id


def init_model(
    llm_config: LLMModelConfig,
    *,
    session_id: str | None = None,
    # Any: matches `BaseChatModel.bind_tools` accepted tool specification types.
    tools: Sequence[dict[str, Any] | type[BaseModel] | Callable[..., Any] | BaseTool] | None = None,
    tool_choice: Literal["auto"] | None = None,
    reject_tool_calls: bool = False,
    max_concurrent_llm_calls: int | None = None,
    max_concurrent_summarizations: int | None = None,
    is_summarization: bool = False,
) -> Runnable[LanguageModelInput, AIMessage]:
    """Create a provider-agnostic chat runnable with bulkhead limiting and retries.

    Parses `llm_config.model` (`'provider:model'`), reuses a loop-scoped cached
    `BaseChatModel` with SDK retries disabled, optionally binds `tools` (and
    `tool_choice`), optionally rejects tool calls or blank text so plain-text
    stages with static bound tools retry cleanly, wraps each async attempt with
    `acquire_llm_slot`, and applies outer LangChain
    `.with_retry(stop_after_attempt=...)` so backoff sleeps occur outside the
    concurrency bulkhead.

    Args:
        llm_config: Per-role model configuration.
        session_id: Optional session identifier forwarded to supporting
            providers and used to scope per-run concurrency caps.
        tools: Optional tools bound to the underlying `BaseChatModel`.
        tool_choice: Optional `tool_choice` forwarded to `bind_tools` when
            `tools` is provided.
        reject_tool_calls: When `True`, validate that the response contains
            non-empty plain text and no tool calls (retrying via `max_retries`
            on violation). Useful when binding static tools solely for KV cache
            prefix stability.
        max_concurrent_llm_calls: Optional per-run cap on concurrent LLM calls.
        max_concurrent_summarizations: Optional per-run cap on concurrent
            summarization LLM calls.
        is_summarization: Whether calls through this runnable count toward the
            summarization concurrency lane.

    Returns:
        Configured chat `Runnable` instance.

    Raises:
        ValueError: If `tool_choice` is specified without `tools`.
    """
    if tools is None and tool_choice is not None:
        raise ValueError("tool_choice requires tools to be provided.")

    chat_model = _create_chat_model(llm_config, session_id=session_id)
    if tools is None:
        model: Runnable[LanguageModelInput, AIMessage] = chat_model
    elif tool_choice is not None:
        model = chat_model.bind_tools(tools, tool_choice=tool_choice)
    else:
        model = chat_model.bind_tools(tools)

    if reject_tool_calls:
        validator: Runnable[AIMessage, AIMessage] = RunnableLambda(
            _validate_plain_text_response,
            name="validate_plain_text_response",
        )
        model = model | validator

    return _wrap_runnable_with_concurrency_and_retry(
        model,
        session_id=session_id,
        max_concurrent_llm_calls=max_concurrent_llm_calls,
        max_concurrent_summarizations=max_concurrent_summarizations,
        is_summarization=is_summarization,
        attempts=llm_config.max_retries,
    )


def init_tool_structured_model[OutputT: BaseModel](
    llm_config: LLMModelConfig,
    *,
    output_schema: type[OutputT],
    tools: Sequence[type[BaseModel]],
    tool_choice: Literal["auto"] = "auto",
    session_id: str | None = None,
    max_retries: int | None = None,
    max_concurrent_llm_calls: int | None = None,
    max_concurrent_summarizations: int | None = None,
    is_summarization: bool = False,
) -> Runnable[LanguageModelInput, OutputT]:
    """Create a structured-output runnable backed by static tool binding for KV caching.

    Binds the full static `tools` sequence with `tool_choice` (defaulting to
    `"auto"`) so multi-stage paired calls share an identical tool prefix across
    OpenAI, Anthropic, Gemini, and DeepSeek, then parses and validates the single
    expected `output_schema` tool call via Pydantic inside outer retries.

    Args:
        llm_config: Per-role model configuration.
        output_schema: Pydantic model class expected from the tool call.
        tools: Static sequence of Pydantic tool schemas bound to the model;
            must include `output_schema`.
        tool_choice: Tool-choice directive passed to `bind_tools` (defaults to
            `"auto"` to preserve KV cache prefix stability across stages).
        session_id: Optional session identifier forwarded when supported and
            used to scope per-run concurrency caps.
        max_retries: Optional override for maximum total attempts in
            `.with_retry`; defaults to `llm_config.max_retries`.
        max_concurrent_llm_calls: Optional per-run cap on concurrent LLM calls.
        max_concurrent_summarizations: Optional per-run cap on concurrent
            summarization LLM calls.
        is_summarization: Whether calls through this runnable count toward the
            summarization concurrency lane.

    Returns:
        Runnable returning validated `output_schema` instances.

    Raises:
        ValueError: If `output_schema` is not present in `tools`.
    """
    if output_schema not in tools:
        raise ValueError(f"output_schema {output_schema.__name__!r} must be included in tools.")

    chat_model = _create_chat_model(llm_config, session_id=session_id)
    bound_model = chat_model.bind_tools(tools, tool_choice=tool_choice)
    parser: Runnable[AIMessage, OutputT] = RunnableLambda(
        lambda message: _parse_tool_output(message, output_schema),
        name=f"parse_{output_schema.__name__}",
    )
    # cast: LangChain's `|` operator widens `bound_model` output type (`BaseMessage`) vs `AIMessage`.
    structured_model = cast("Runnable[LanguageModelInput, OutputT]", bound_model | parser)
    attempts = max_retries if max_retries is not None else llm_config.max_retries
    return _wrap_runnable_with_concurrency_and_retry(
        structured_model,
        session_id=session_id,
        max_concurrent_llm_calls=max_concurrent_llm_calls,
        max_concurrent_summarizations=max_concurrent_summarizations,
        is_summarization=is_summarization,
        attempts=attempts,
    )


def init_structured_model[OutputT: BaseModel](
    llm_config: LLMModelConfig,
    *,
    output_schema: type[OutputT],
    session_id: str | None = None,
    max_retries: int | None = None,
    max_concurrent_llm_calls: int | None = None,
    max_concurrent_summarizations: int | None = None,
    is_summarization: bool = False,
    validator: Callable[[OutputT], OutputT] | None = None,
) -> Runnable[LanguageModelInput, OutputT]:
    """Create a structured-output runnable with bulkhead limiting and retries.

    Reuses a loop-scoped cached `BaseChatModel` with SDK retries disabled,
    forwards `llm_config.structured_output_kwargs` (with `include_raw=False`)
    to `with_structured_output`, optionally runs `validator` inside each attempt
    so stage-level checks trigger retries, wraps each async attempt with
    `acquire_llm_slot`, and applies outer LangChain
    `.with_retry(stop_after_attempt=...)` so backoff sleeps occur outside the
    concurrency bulkhead.

    Args:
        llm_config: Per-role model configuration.
        output_schema: Pydantic model class enforced as the output schema.
        session_id: Optional session identifier forwarded when supported and
            used to scope per-run concurrency caps.
        max_retries: Optional override for maximum total attempts in
            `.with_retry`; defaults to `llm_config.max_retries`.
        max_concurrent_llm_calls: Optional per-run cap on concurrent LLM calls.
        max_concurrent_summarizations: Optional per-run cap on concurrent
            summarization LLM calls.
        is_summarization: Whether calls through this runnable count toward the
            summarization concurrency lane.
        validator: Optional post-parse check invoked on each parsed `OutputT`
            inside outer retries; raising `ValueError` triggers a retry.

    Returns:
        Runnable returning validated `output_schema` instances.
    """
    chat_model = _create_chat_model(llm_config, session_id=session_id)
    attempts = max_retries if max_retries is not None else llm_config.max_retries
    # Any: provider-specific kwargs forwarded dynamically to `with_structured_output`.
    structured_kwargs: dict[str, Any] = {
        **llm_config.structured_output_kwargs,
        "include_raw": False,
    }
    # cast: `with_structured_output` returns `Runnable[..., dict | BaseModel]` with dynamic kwargs.
    structured_model = cast(
        "Runnable[LanguageModelInput, OutputT]",
        chat_model.with_structured_output(output_schema, **structured_kwargs),
    )
    if validator is not None:
        post_validator: Runnable[OutputT, OutputT] = RunnableLambda(
            validator,
            name=f"validate_{output_schema.__name__}",
        )
        structured_model = structured_model | post_validator
    return _wrap_runnable_with_concurrency_and_retry(
        structured_model,
        session_id=session_id,
        max_concurrent_llm_calls=max_concurrent_llm_calls,
        max_concurrent_summarizations=max_concurrent_summarizations,
        is_summarization=is_summarization,
        attempts=attempts,
    )

"""Provider-agnostic chat and structured-output model factories with selective resilience."""

from __future__ import annotations

import asyncio
import json
import logging
import random
from collections import OrderedDict
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Final, Literal, cast
from weakref import WeakKeyDictionary

from langchain.chat_models import init_chat_model
from langchain_core.runnables import Runnable, RunnableLambda

from delve_anything.concurrency import acquire_llm_slot
from delve_anything.recovery import (
    CircuitOpenError,
    ClassifiedError,
    ContractViolationError,
    OutputValidationError,
    check_circuit,
    classify_error,
    emit_recovery_event,
    record_circuit_failure,
    record_circuit_success,
)
from delve_anything.schemas.recovery import RecoveryEvent, RecoveryStage

if TYPE_CHECKING:
    from collections.abc import AsyncIterator, Callable, Sequence

    from langchain_core.language_models import BaseChatModel, LanguageModelInput
    from langchain_core.messages import AIMessage
    from langchain_core.runnables import RunnableConfig
    from langchain_core.tools import BaseTool
    from pydantic import BaseModel

    from delve_anything.configuration import LLMModelConfig

logger: logging.Logger = logging.getLogger(__name__)

_MAX_MODEL_CACHE_SIZE: Final[int] = 32
_MILLISECONDS_PER_SECOND: Final[int] = 1000
# Outer `_ResilientRunnable` owns backoff sleeps outside the concurrency bulkhead, so SDK retries stay off.
_SDK_RETRIES_DISABLED: Final[int] = 0
# `ChatGoogleGenerativeAI` counts total attempts, so `1` disables SDK retries.
_GOOGLE_GENAI_SINGLE_ATTEMPT: Final[int] = 1
# Streaming makes the request timeout limit silence between chunks, not total generation time.
# Ollama is absent because `ChatOllama` always streams; other providers may lack the option.
_STREAMING_OPTION_PROVIDERS: Final[frozenset[str]] = frozenset(
    {"openai", "anthropic", "google_genai", "openrouter"}
)
_DEFAULT_CIRCUIT_BREAKER_THRESHOLD: Final[int] = 3
_DEFAULT_RECOVERY_CONTEXT: Final[tuple[RecoveryStage, str]] = ("research", "llm_call")
_LLM_RETRY_INITIAL_DELAY_SECONDS: Final[float] = 0.5
_LLM_RETRY_MAX_DELAY_SECONDS: Final[float] = 8.0
_LLM_RETRY_JITTER_SECONDS: Final[float] = 0.5
_IMMEDIATE_PROPAGATE_CLASSES: Final[frozenset[str]] = frozenset({"control", "contract", "internal"})

_LOOP_MODEL_CACHES: WeakKeyDictionary[
    asyncio.AbstractEventLoop,
    OrderedDict[tuple[str, str, str], BaseChatModel],
] = WeakKeyDictionary()


@dataclass(frozen=True, slots=True)
class _CandidateRunnable[InputT, OutputT]:
    """Single configured model candidate in a primary-plus-fallbacks chain."""

    provider: str
    model_id: str
    runnable: Runnable[InputT, OutputT]
    attempts: int


def _compute_llm_retry_delay_seconds(
    attempt: int,
    *,
    retry_after_seconds: float | None,
) -> float:
    """Return the retry delay in seconds, honoring `retry_after_seconds` when present."""
    if retry_after_seconds is not None:
        return retry_after_seconds

    base_delay = min(
        _LLM_RETRY_MAX_DELAY_SECONDS,
        _LLM_RETRY_INITIAL_DELAY_SECONDS * (2 ** (attempt - 1)),
    )
    return base_delay + random.uniform(0.0, _LLM_RETRY_JITTER_SECONDS)


def _emit_circuit_opened_event(
    *,
    recovery_context: tuple[RecoveryStage, str],
    dependency_key: str,
    classified: ClassifiedError,
) -> None:
    """Emit a single absorbed `RecoveryEvent` when a provider circuit opens."""
    stage, node = recovery_context
    emit_recovery_event(
        RecoveryEvent(
            stage=stage,
            node=node,
            severity="warning",
            impact="absorbed",
            error_category=classified.category,
            action_taken="circuit_breaker_opened",
            message=f"Opened session circuit breaker for {dependency_key} ({classified.category}).",
        )
    )


def _emit_fallback_used_event(
    *,
    recovery_context: tuple[RecoveryStage, str],
    primary: _CandidateRunnable[Any, Any],  # Any: metadata-only inspection of generic candidate.
    selected: _CandidateRunnable[Any, Any],  # Any: metadata-only inspection of generic candidate.
    primary_failure: ClassifiedError | None,
) -> None:
    """Emit an absorbed `RecoveryEvent` when a fallback model recovers a call."""
    stage, node = recovery_context
    category = primary_failure.category if primary_failure is not None else "provider_5xx"
    emit_recovery_event(
        RecoveryEvent(
            stage=stage,
            node=node,
            severity="warning",
            impact="absorbed",
            error_category=category,
            action_taken="fallback_model_used",
            message=(
                f"Switched from {primary.provider}:{primary.model_id} to fallback "
                f"{selected.provider}:{selected.model_id} after {category} error."
            ),
        )
    )


class _ResilientRunnable[InputT, OutputT](Runnable[InputT, OutputT]):
    """Runnable wrapper owning selective retries, bulkheads, fallbacks, and circuit breakers."""

    def __init__(
        self,
        candidates: tuple[_CandidateRunnable[InputT, OutputT], ...],
        *,
        session_id: str | None = None,
        max_concurrent_llm_calls: int | None = None,
        max_concurrent_summarizations: int | None = None,
        is_summarization: bool = False,
        circuit_breaker_failure_threshold: int = _DEFAULT_CIRCUIT_BREAKER_THRESHOLD,
        recovery_context: tuple[RecoveryStage, str] = _DEFAULT_RECOVERY_CONTEXT,
    ) -> None:
        super().__init__()
        self._candidates = candidates
        self._session_id = session_id
        self._max_concurrent_llm_calls = max_concurrent_llm_calls
        self._max_concurrent_summarizations = max_concurrent_summarizations
        self._is_summarization = is_summarization
        self._circuit_breaker_failure_threshold = circuit_breaker_failure_threshold
        self._recovery_context = recovery_context

    def invoke(
        self,
        input: InputT,
        config: RunnableConfig | None = None,
        **kwargs: Any,  # Any: matches LangChain `Runnable.invoke` keyword forwarding.
    ) -> OutputT:
        """Delegate synchronous calls directly to the primary candidate runnable."""
        return self._candidates[0].runnable.invoke(input, config=config, **kwargs)

    async def ainvoke(
        self,
        input: InputT,
        config: RunnableConfig | None = None,
        **kwargs: Any,  # Any: matches LangChain `Runnable.ainvoke` keyword forwarding.
    ) -> OutputT:
        """Execute candidates with bulkhead slots, selective retries, and session circuit checks."""
        last_error: BaseException | None = None
        primary_failure: ClassifiedError | None = None

        for candidate_index, candidate in enumerate(self._candidates):
            dependency_key = f"llm:{candidate.provider}"
            try:
                check_circuit(self._session_id, dependency_key)
            except CircuitOpenError as exc:
                last_error = exc
                if primary_failure is None:
                    primary_failure = classify_error(exc)
                continue

            total_attempts = max(1, candidate.attempts)
            for attempt in range(1, total_attempts + 1):
                try:
                    async with acquire_llm_slot(
                        session_id=self._session_id,
                        max_concurrent_llm_calls=self._max_concurrent_llm_calls,
                        max_concurrent_summarizations=self._max_concurrent_summarizations,
                        is_summarization=self._is_summarization,
                    ):
                        output = await candidate.runnable.ainvoke(input, config=config, **kwargs)
                except BaseException as exc:
                    classified = classify_error(exc)
                    if classified.error_class in _IMMEDIATE_PROPAGATE_CLASSES:
                        raise

                    last_error = exc
                    if primary_failure is None:
                        primary_failure = classified

                    if classified.is_retryable and attempt < total_attempts:
                        delay = _compute_llm_retry_delay_seconds(
                            attempt,
                            retry_after_seconds=classified.retry_after_seconds,
                        )
                        logger.warning(
                            "Transient %s error for %s:%s (attempt %d/%d); retrying in %.2fs: %s",
                            classified.category,
                            candidate.provider,
                            candidate.model_id,
                            attempt,
                            total_attempts,
                            delay,
                            classified.sanitized_message,
                        )
                        await asyncio.sleep(delay)
                        continue

                    if record_circuit_failure(
                        self._session_id,
                        dependency_key,
                        classified=classified,
                        threshold=self._circuit_breaker_failure_threshold,
                    ):
                        _emit_circuit_opened_event(
                            recovery_context=self._recovery_context,
                            dependency_key=dependency_key,
                            classified=classified,
                        )
                    break

                record_circuit_success(self._session_id, dependency_key)
                if candidate_index > 0:
                    _emit_fallback_used_event(
                        recovery_context=self._recovery_context,
                        primary=self._candidates[0],
                        selected=candidate,
                        primary_failure=primary_failure,
                    )
                return output

        if last_error is not None:
            raise last_error
        raise AssertionError("Unreachable: _ResilientRunnable had no configured candidates.")

    async def astream(
        self,
        input: InputT,
        config: RunnableConfig | None = None,
        **kwargs: Any,  # Any: matches LangChain `Runnable.astream` keyword forwarding.
    ) -> AsyncIterator[OutputT]:
        """Stream chunks across candidates, retrying or failing over only before the first chunk."""
        last_error: BaseException | None = None
        primary_failure: ClassifiedError | None = None

        for candidate_index, candidate in enumerate(self._candidates):
            dependency_key = f"llm:{candidate.provider}"
            try:
                check_circuit(self._session_id, dependency_key)
            except CircuitOpenError as exc:
                last_error = exc
                if primary_failure is None:
                    primary_failure = classify_error(exc)
                continue

            total_attempts = max(1, candidate.attempts)
            for attempt in range(1, total_attempts + 1):
                yielded_any = False
                try:
                    async with acquire_llm_slot(
                        session_id=self._session_id,
                        max_concurrent_llm_calls=self._max_concurrent_llm_calls,
                        max_concurrent_summarizations=self._max_concurrent_summarizations,
                        is_summarization=self._is_summarization,
                    ):
                        async for chunk in candidate.runnable.astream(
                            input,
                            config=config,
                            **kwargs,
                        ):
                            yielded_any = True
                            yield chunk
                except BaseException as exc:
                    classified = classify_error(exc)
                    if yielded_any or classified.error_class in _IMMEDIATE_PROPAGATE_CLASSES:
                        raise

                    last_error = exc
                    if primary_failure is None:
                        primary_failure = classified

                    if classified.is_retryable and attempt < total_attempts:
                        delay = _compute_llm_retry_delay_seconds(
                            attempt,
                            retry_after_seconds=classified.retry_after_seconds,
                        )
                        await asyncio.sleep(delay)
                        continue

                    if record_circuit_failure(
                        self._session_id,
                        dependency_key,
                        classified=classified,
                        threshold=self._circuit_breaker_failure_threshold,
                    ):
                        _emit_circuit_opened_event(
                            recovery_context=self._recovery_context,
                            dependency_key=dependency_key,
                            classified=classified,
                        )
                    break

                record_circuit_success(self._session_id, dependency_key)
                if candidate_index > 0:
                    _emit_fallback_used_event(
                        recovery_context=self._recovery_context,
                        primary=self._candidates[0],
                        selected=candidate,
                        primary_failure=primary_failure,
                    )
                return

        if last_error is not None:
            raise last_error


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
    """Build provider-specific `init_chat_model` kwargs, streaming by default where supported."""
    match provider:
        case "google_genai":
            kwargs = _build_google_genai_kwargs(llm_config)
        case "openrouter":
            kwargs = _build_openrouter_kwargs(llm_config, session_id=session_id)
        case "ollama":
            kwargs = _build_ollama_kwargs(llm_config)
        case _:
            kwargs = _build_standard_kwargs(llm_config)

    if provider in _STREAMING_OPTION_PROVIDERS:
        kwargs.setdefault("streaming", True)
    return kwargs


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


def _build_candidates[InputT, OutputT](
    llm_config: LLMModelConfig,
    *,
    build_single: Callable[[LLMModelConfig], Runnable[InputT, OutputT]],
    max_retries_override: int | None = None,
) -> tuple[_CandidateRunnable[InputT, OutputT], ...]:
    """Build isolated candidate runnables for `llm_config` and its `fallback_models`."""
    candidates: list[_CandidateRunnable[InputT, OutputT]] = []
    for index, entry in enumerate((llm_config, *llm_config.fallback_models)):
        provider, model_id = parse_model_spec(entry.model)
        if index == 0 and max_retries_override is not None:
            attempts = max_retries_override
        elif entry.max_retries is not None:
            attempts = entry.max_retries
        else:
            attempts = max_retries_override if max_retries_override is not None else 1

        candidates.append(
            _CandidateRunnable(
                provider=provider,
                model_id=model_id,
                runnable=build_single(entry),
                attempts=attempts,
            )
        )
    return tuple(candidates)


def _validate_plain_text_response(message: AIMessage) -> AIMessage:
    """Ensure `message` contains non-empty plain text with no emitted tool calls."""
    if message.tool_calls or message.invalid_tool_calls:
        names = [tool_call["name"] for tool_call in message.tool_calls] + [
            tool_call.get("name") or "unknown" for tool_call in message.invalid_tool_calls
        ]
        raise OutputValidationError(
            f"Expected plain text response without tool calls, got {names}."
        )

    if not message.text.strip():
        raise OutputValidationError("Expected non-empty plain text response.")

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
            raise OutputValidationError(
                f"Invalid tool call for {expected_name!r}: {matching_invalid.get('error')}"
            )
        invalid_details = [
            f"{tool_call.get('name')}: {tool_call.get('error')}"
            for tool_call in message.invalid_tool_calls
        ]
        raise OutputValidationError(
            f"Model emitted invalid tool call(s) instead of {expected_name!r}: {invalid_details}"
        )

    if len(message.tool_calls) != 1 or message.tool_calls[0]["name"] != expected_name:
        called_names = [tool_call["name"] for tool_call in message.tool_calls]
        raise OutputValidationError(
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
    circuit_breaker_failure_threshold: int = _DEFAULT_CIRCUIT_BREAKER_THRESHOLD,
    recovery_context: tuple[RecoveryStage, str] = _DEFAULT_RECOVERY_CONTEXT,
) -> Runnable[LanguageModelInput, AIMessage]:
    """Create a provider-agnostic chat runnable with bulkheads, selective retries, and fallbacks.

    Parses `llm_config.model` (`'provider:model'`) and any configured
    `fallback_models`, reuses loop-scoped cached `BaseChatModel` instances with
    SDK retries disabled, optionally binds `tools` (and `tool_choice`),
    optionally rejects tool calls or blank text via `OutputValidationError`,
    and wraps execution with session circuit breakers, per-attempt concurrency
    bulkheads, and classifier-gated retries whose backoff sleeps occur outside
    the bulkhead.

    Raises:
        ContractViolationError: If `tool_choice` is specified without `tools`.
    """
    if tools is None and tool_choice is not None:
        raise ContractViolationError("tool_choice requires tools to be provided.")

    def _build_single(entry: LLMModelConfig) -> Runnable[LanguageModelInput, AIMessage]:
        chat_model = _create_chat_model(entry, session_id=session_id)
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
        return model

    candidates = _build_candidates(llm_config, build_single=_build_single)
    return _ResilientRunnable(
        candidates,
        session_id=session_id,
        max_concurrent_llm_calls=max_concurrent_llm_calls,
        max_concurrent_summarizations=max_concurrent_summarizations,
        is_summarization=is_summarization,
        circuit_breaker_failure_threshold=circuit_breaker_failure_threshold,
        recovery_context=recovery_context,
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
    circuit_breaker_failure_threshold: int = _DEFAULT_CIRCUIT_BREAKER_THRESHOLD,
    recovery_context: tuple[RecoveryStage, str] = _DEFAULT_RECOVERY_CONTEXT,
) -> Runnable[LanguageModelInput, OutputT]:
    """Create a tool-backed structured-output runnable with selective retries and fallbacks.

    Binds the full static `tools` sequence with `tool_choice` (defaulting to
    `"auto"`) to preserve KV-cache prefix stability, validates the expected
    `output_schema` tool call via `OutputValidationError`/Pydantic inside
    selective retries, and supports ordered `fallback_models` and session
    circuit breakers.

    Raises:
        ContractViolationError: If `output_schema` is not present in `tools`.
    """
    if output_schema not in tools:
        raise ContractViolationError(
            f"output_schema {output_schema.__name__!r} must be included in tools."
        )

    parser: Runnable[AIMessage, OutputT] = RunnableLambda(
        lambda message: _parse_tool_output(message, output_schema),
        name=f"parse_{output_schema.__name__}",
    )

    def _build_single(entry: LLMModelConfig) -> Runnable[LanguageModelInput, OutputT]:
        chat_model = _create_chat_model(entry, session_id=session_id)
        bound_model = chat_model.bind_tools(tools, tool_choice=tool_choice)
        # cast: LangChain's `|` operator widens `bound_model` output type (`BaseMessage`) vs `AIMessage`.
        return cast("Runnable[LanguageModelInput, OutputT]", bound_model | parser)

    candidates = _build_candidates(
        llm_config,
        build_single=_build_single,
        max_retries_override=max_retries,
    )
    return _ResilientRunnable(
        candidates,
        session_id=session_id,
        max_concurrent_llm_calls=max_concurrent_llm_calls,
        max_concurrent_summarizations=max_concurrent_summarizations,
        is_summarization=is_summarization,
        circuit_breaker_failure_threshold=circuit_breaker_failure_threshold,
        recovery_context=recovery_context,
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
    circuit_breaker_failure_threshold: int = _DEFAULT_CIRCUIT_BREAKER_THRESHOLD,
    recovery_context: tuple[RecoveryStage, str] = _DEFAULT_RECOVERY_CONTEXT,
) -> Runnable[LanguageModelInput, OutputT]:
    """Create a structured-output runnable with bulkheads, selective retries, and fallbacks.

    Reuses loop-scoped cached `BaseChatModel` instances with SDK retries
    disabled, forwards each candidate's `structured_output_kwargs` (with
    `include_raw=False`) to `with_structured_output`, optionally runs
    `validator` inside each attempt, and wraps execution with session circuit
    breakers, concurrency bulkheads, and classifier-gated retries.
    """
    post_validator: Runnable[OutputT, OutputT] | None = (
        RunnableLambda(validator, name=f"validate_{output_schema.__name__}")
        if validator is not None
        else None
    )

    def _build_single(entry: LLMModelConfig) -> Runnable[LanguageModelInput, OutputT]:
        chat_model = _create_chat_model(entry, session_id=session_id)
        # Any: provider-specific kwargs forwarded dynamically to `with_structured_output`.
        structured_kwargs: dict[str, Any] = {
            **entry.structured_output_kwargs,
            "include_raw": False,
        }
        # cast: `with_structured_output` returns `Runnable[..., dict | BaseModel]` with dynamic kwargs.
        structured_model = cast(
            "Runnable[LanguageModelInput, OutputT]",
            chat_model.with_structured_output(output_schema, **structured_kwargs),
        )
        if post_validator is not None:
            return structured_model | post_validator
        return structured_model

    candidates = _build_candidates(
        llm_config,
        build_single=_build_single,
        max_retries_override=max_retries,
    )
    return _ResilientRunnable(
        candidates,
        session_id=session_id,
        max_concurrent_llm_calls=max_concurrent_llm_calls,
        max_concurrent_summarizations=max_concurrent_summarizations,
        is_summarization=is_summarization,
        circuit_breaker_failure_threshold=circuit_breaker_failure_threshold,
        recovery_context=recovery_context,
    )

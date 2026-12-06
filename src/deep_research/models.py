"""Provider-agnostic chat and structured-output model factories."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, Final, cast

from langchain.chat_models import init_chat_model

from deep_research.configuration import parse_model_spec

if TYPE_CHECKING:
    from collections.abc import Callable, Sequence

    from langchain_core.language_models import BaseChatModel, LanguageModelInput
    from langchain_core.messages import AIMessage
    from langchain_core.runnables import Runnable
    from langchain_core.tools import BaseTool
    from pydantic import BaseModel

    from deep_research.configuration import LLMModelConfig

_RUNNABLE_RETRY_PROVIDERS: Final[frozenset[str]] = frozenset({"openrouter", "ollama"})


def _build_standard_kwargs(
    llm_config: LLMModelConfig,
    _session_id: str | None,
) -> dict[str, Any]:
    """Build standard LangChain `init_chat_model` kwargs (converting `max_retries` to retry count)."""
    kwargs: dict[str, Any] = {}
    if llm_config.temperature is not None:
        kwargs["temperature"] = llm_config.temperature
    if llm_config.max_output_tokens is not None:
        kwargs["max_tokens"] = llm_config.max_output_tokens
    if llm_config.reasoning_effort is not None:
        kwargs["reasoning_effort"] = llm_config.reasoning_effort
    if llm_config.timeout is not None:
        kwargs["timeout"] = llm_config.timeout
    if llm_config.max_retries is not None:
        kwargs["max_retries"] = llm_config.max_retries - 1
    return {**kwargs, **llm_config.provider_kwargs}


def _build_google_genai_kwargs(
    llm_config: LLMModelConfig,
    _session_id: str | None,
) -> dict[str, Any]:
    """Build `ChatGoogleGenerativeAI` kwargs (`max_retries` counts total attempts)."""
    kwargs: dict[str, Any] = {}
    if llm_config.temperature is not None:
        kwargs["temperature"] = llm_config.temperature
    if llm_config.max_output_tokens is not None:
        kwargs["max_tokens"] = llm_config.max_output_tokens
    if llm_config.reasoning_effort is not None:
        kwargs["reasoning_effort"] = llm_config.reasoning_effort
    if llm_config.timeout is not None:
        kwargs["timeout"] = llm_config.timeout
    if llm_config.max_retries is not None:
        kwargs["max_retries"] = llm_config.max_retries
    return {**kwargs, **llm_config.provider_kwargs}


def _build_openrouter_kwargs(
    llm_config: LLMModelConfig,
    session_id: str | None,
) -> dict[str, Any]:
    """Build `ChatOpenRouter` kwargs (ms timeout, `reasoning` dict, session ID, SDK retries disabled)."""
    kwargs: dict[str, Any] = {}
    if llm_config.temperature is not None:
        kwargs["temperature"] = llm_config.temperature
    if llm_config.max_output_tokens is not None:
        kwargs["max_completion_tokens"] = llm_config.max_output_tokens
    if llm_config.reasoning_effort is not None:
        kwargs["reasoning"] = {"effort": llm_config.reasoning_effort}
    if llm_config.timeout is not None:
        kwargs["request_timeout"] = int(llm_config.timeout * 1000)
    if llm_config.max_retries is not None:
        kwargs["max_retries"] = 0
    if session_id is not None:
        kwargs["session_id"] = session_id
    return {**kwargs, **llm_config.provider_kwargs}


def _build_ollama_kwargs(
    llm_config: LLMModelConfig,
    _session_id: str | None,
) -> dict[str, Any]:
    """Build `ChatOllama` kwargs (`num_predict` and `client_kwargs` timeout)."""
    kwargs: dict[str, Any] = {}
    if llm_config.temperature is not None:
        kwargs["temperature"] = llm_config.temperature
    if llm_config.max_output_tokens is not None:
        kwargs["num_predict"] = llm_config.max_output_tokens

    provider_kwargs = dict(llm_config.provider_kwargs)
    if llm_config.timeout is not None:
        client_kwargs = {"timeout": llm_config.timeout, **provider_kwargs.pop("client_kwargs", {})}
        kwargs["client_kwargs"] = client_kwargs

    return {**kwargs, **provider_kwargs}


_PROVIDER_KWARGS_BUILDERS: Final[
    dict[str, Callable[[LLMModelConfig, str | None], dict[str, Any]]]
] = {
    "google_genai": _build_google_genai_kwargs,
    "openrouter": _build_openrouter_kwargs,
    "ollama": _build_ollama_kwargs,
}


def _create_chat_model(
    llm_config: LLMModelConfig,
    *,
    session_id: str | None = None,
    disable_sdk_retries: bool = False,
) -> tuple[str, BaseChatModel]:
    """Instantiate a `BaseChatModel` via `init_chat_model` and return `(provider, model)`.

    When `disable_sdk_retries` is `True`, overrides `max_retries` to `1` so
    provider SDK retries remain off before wrapping with `.with_retry`.
    """
    provider, model_id = parse_model_spec(llm_config.model)
    effective_config = (
        llm_config.model_copy(update={"max_retries": 1}) if disable_sdk_retries else llm_config
    )
    builder = _PROVIDER_KWARGS_BUILDERS.get(provider, _build_standard_kwargs)
    kwargs = builder(effective_config, session_id)
    return provider, init_chat_model(model_id, model_provider=provider, **kwargs)


def init_model(
    llm_config: LLMModelConfig,
    *,
    session_id: str | None = None,
    tools: Sequence[dict[str, Any] | type[BaseModel] | Callable[..., Any] | BaseTool] | None = None,
) -> Runnable[LanguageModelInput, AIMessage]:
    """Create a provider-agnostic chat runnable via `init_chat_model`.

    Parses `llm_config.model` (`'provider:model'`), translates universal fields
    per provider, and merges `llm_config.provider_kwargs` with highest
    precedence. Uses native SDK retry counts for standard providers
    (`max_retries - 1` for retry-counting SDKs like OpenAI/Anthropic,
    `max_retries` for Google GenAI's total-attempt counter) and applies
    LangChain `.with_retry(stop_after_attempt=...)` for providers without
    bounded attempt-based SDK retries (`openrouter`—whose SDK retries are
    disabled—and `ollama`) when `max_retries > 1`.

    Args:
        llm_config: Per-role model configuration.
        session_id: Optional session identifier forwarded to providers that
            support request grouping (currently `openrouter`).
        tools: Optional tools bound to the underlying `BaseChatModel` before
            applying `.with_retry`.

    Returns:
        Configured chat `Runnable` instance.
    """
    provider, chat_model = _create_chat_model(llm_config, session_id=session_id)
    model: Runnable[LanguageModelInput, AIMessage] = (
        chat_model.bind_tools(tools) if tools is not None else chat_model
    )
    if (
        provider in _RUNNABLE_RETRY_PROVIDERS
        and llm_config.max_retries is not None
        and llm_config.max_retries > 1
    ):
        model = model.with_retry(stop_after_attempt=llm_config.max_retries)
    return model


def init_structured_model[OutputT: BaseModel](
    llm_config: LLMModelConfig,
    *,
    output_schema: type[OutputT],
    session_id: str | None = None,
    max_retries: int | None = None,
) -> Runnable[LanguageModelInput, OutputT]:
    """Create a structured-output runnable with retry handling for any provider.

    Builds a chat model via `_create_chat_model` with SDK retries disabled so
    they do not multiply with `.with_retry`, forwards
    `llm_config.structured_output_kwargs` (with `include_raw=False`) to
    `with_structured_output`, and applies `.with_retry(stop_after_attempt=...)`
    when the resolved attempt count (`max_retries` or `llm_config.max_retries`)
    is greater than `1`.

    Args:
        llm_config: Per-role model configuration.
        output_schema: Pydantic model class enforced as the output schema.
        session_id: Optional session identifier forwarded when supported.
        max_retries: Optional override for maximum total attempts in
            `.with_retry`; defaults to `llm_config.max_retries`.

    Returns:
        Runnable returning validated `output_schema` instances.
    """
    _, chat_model = _create_chat_model(
        llm_config,
        session_id=session_id,
        disable_sdk_retries=True,
    )
    attempts = max_retries if max_retries is not None else llm_config.max_retries
    structured_kwargs: dict[str, Any] = {
        **llm_config.structured_output_kwargs,
        "include_raw": False,
    }
    structured_model = chat_model.with_structured_output(output_schema, **structured_kwargs)
    if attempts is not None and attempts > 1:
        structured_model = structured_model.with_retry(stop_after_attempt=attempts)

    return cast("Runnable[LanguageModelInput, OutputT]", structured_model)

"""Runtime configuration models, environment overrides, and session helpers."""

from __future__ import annotations

import os
from collections.abc import Mapping
from datetime import date
from typing import TYPE_CHECKING, Any, Final

from pydantic import Field, field_validator, model_validator

from deep_research.schemas import FrozenBaseModel

if TYPE_CHECKING:
    from langchain_core.runnables import RunnableConfig
    from langgraph.prebuilt import ToolRuntime
    from langgraph.runtime import Runtime

_DEFAULT_MODEL: Final[str] = "openrouter:deepseek/deepseek-v4.1-flash-1017:floor"
_DEFAULT_OPENROUTER_PROVIDER_KWARGS: Final[dict[str, Any]] = {
    "openrouter_provider": {
        "ignore": ["open-inference", "morph", "wafer"],
        "require_parameters": True,
        "allow_fallbacks": True,
    },
    "streaming": True,
}
_DEFAULT_STRUCTURED_OUTPUT_KWARGS: Final[dict[str, Any]] = {
    "method": "json_schema",
    "strict": True,
}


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


class LLMModelConfig(FrozenBaseModel):
    """Provider-agnostic model parameters for a single agent role.

    Attributes:
        model: Model identifier in `'provider:model'` format (for example,
            `'openrouter:deepseek/deepseek-v4.1-flash-1017:floor'`,
            `'openai:gpt-5.4'`, `'anthropic:claude-sonnet-4-6'`,
            `'google_genai:gemini-3.1-pro-preview'`, or `'ollama:qwen3:32b'`).
        max_output_tokens: Maximum output tokens (`max_tokens` for most
            providers, `max_completion_tokens` for OpenRouter, `num_predict`
            for Ollama), or `None` to use the provider default.
        temperature: Sampling temperature, or `None` to use the provider
            default.
        reasoning_effort: Reasoning effort level (for example `'low'`,
            `'medium'`, `'high'`), translated per provider when set, or
            `None` to omit explicit reasoning settings.
        timeout: Per-request timeout in seconds (defaults to `60.0`; converted
            to milliseconds for OpenRouter, merged into
            `client_kwargs["timeout"]` for Ollama), or `None` to use the
            provider default.
        max_retries: Maximum total attempts per LLM call (defaults to `3`;
            `1` disables retries; `None` uses the provider default).
        provider_kwargs: Extra provider-specific keyword arguments forwarded
            directly to `init_chat_model` (takes precedence over adapter
            defaults, e.g. `openrouter_provider`, `streaming`,
            `use_responses_api`, `base_url`, or `reasoning`).
        structured_output_kwargs: Extra keyword arguments forwarded directly to
            `with_structured_output` (e.g. `{"method": "json_schema",
            "strict": True}`; `include_raw=False` is always enforced by
            `init_structured_model`).
    """

    model: str
    max_output_tokens: int | None = Field(default=None, gt=0)
    temperature: float | None = None
    reasoning_effort: str | None = None
    timeout: float | None = Field(default=60.0, gt=0)
    max_retries: int | None = Field(default=3, ge=1)
    provider_kwargs: dict[str, Any] = Field(default_factory=dict)
    structured_output_kwargs: dict[str, Any] = Field(default_factory=dict)

    @field_validator("model")
    @classmethod
    def _normalize_model(cls, value: str) -> str:
        """Validate and canonicalize `'provider:model'` identifiers."""
        provider, model_id = parse_model_spec(value)
        return f"{provider}:{model_id}"


def _default_llm_config(
    *,
    reasoning_effort: str,
    max_output_tokens: int,
    structured: bool = False,
) -> LLMModelConfig:
    """Build a default `LLMModelConfig` for a pipeline role."""
    return LLMModelConfig(
        model=_DEFAULT_MODEL,
        reasoning_effort=reasoning_effort,
        max_output_tokens=max_output_tokens,
        provider_kwargs=dict(_DEFAULT_OPENROUTER_PROVIDER_KWARGS),
        structured_output_kwargs=(dict(_DEFAULT_STRUCTURED_OUTPUT_KWARGS) if structured else {}),
    )


def get_session_id(config: RunnableConfig) -> str:
    """Return the thread-scoped session ID from a `RunnableConfig`.

    Reads `configurable.thread_id` and converts it to `str` for scoping store
    namespaces and provider session tracking.

    Args:
        config: LangGraph runnable configuration containing
            `configurable.thread_id`.

    Raises:
        ValueError: If `thread_id` is missing or `None` in
            `config["configurable"]`.
    """
    thread_id = config.get("configurable", {}).get("thread_id")
    if thread_id is None:
        raise ValueError("thread_id is not set in the configuration")

    return str(thread_id)


class Configuration(FrozenBaseModel):
    """Runtime configuration for the deep research graphs.

    When resolved via `from_runtime` or `_from_runnable_config`, values come
    from `runtime.context` (if already a `Configuration` instance), then
    `config["configurable"]`, then uppercased environment variables, and
    finally class defaults.

    Attributes:
        as_of: Optional date override used to format prompt dates instead of
            the current local date.
        max_structured_output_retries: Maximum total attempts for structured
            LLM calls.
        allow_clarification: Whether scoping may pause to ask the user a
            clarifying question.
        max_concurrent_researchers: Maximum number of parallel researchers
            dispatched per supervisor iteration (advertised in the prompt and
            enforced in `supervisor_tools`).
        max_supervisor_iterations: Maximum supervisor delegation turns.
        max_added_plan_tasks: Maximum emergent tasks added via
            `UpdateResearchPlan.additions` per supervisor run.
        max_researcher_tool_calls: Maximum tool calls allowed per researcher.
        max_researcher_tool_calls_per_turn: Maximum tool calls executed in a
            single researcher turn.
        max_content_length: Character limit for raw webpage content passed to
            summarization.
        scoping_llm_config: Model settings for clarification, brief, and plan
            nodes.
        recon_queries_llm_config: Model settings for `create_recon_queries`.
        researcher_llm_config: Model settings for `researcher`.
        summarization_llm_config: Model settings for webpage summarization in
            `tavily_search`.
        compression_llm_config: Model settings for `compress_research`.
        research_verifier_llm_config: Model settings for `verify_research`.
        supervisor_llm_config: Model settings for the `supervisor` node.
        writer_llm_config: Model settings for `write_report`.
        report_reviewer_llm_config: Model settings for `review_report`.
    """

    as_of: date | None = None
    max_structured_output_retries: int = 3
    allow_clarification: bool = True
    max_concurrent_researchers: int = 5
    max_supervisor_iterations: int = 5
    max_added_plan_tasks: int = 2
    max_researcher_tool_calls: int = 5
    max_researcher_tool_calls_per_turn: int = 2
    max_content_length: int = 20_000

    scoping_llm_config: LLMModelConfig = _default_llm_config(
        reasoning_effort="high",
        max_output_tokens=32_000,
        structured=True,
    )
    recon_queries_llm_config: LLMModelConfig = _default_llm_config(
        reasoning_effort="low",
        max_output_tokens=32_000,
        structured=True,
    )
    researcher_llm_config: LLMModelConfig = _default_llm_config(
        reasoning_effort="high",
        max_output_tokens=32_000,
    )
    summarization_llm_config: LLMModelConfig = _default_llm_config(
        reasoning_effort="low",
        max_output_tokens=32_000,
        structured=True,
    )
    compression_llm_config: LLMModelConfig = _default_llm_config(
        reasoning_effort="low",
        max_output_tokens=64_000,
        structured=True,
    )
    research_verifier_llm_config: LLMModelConfig = _default_llm_config(
        reasoning_effort="low",
        max_output_tokens=64_000,
        structured=True,
    )
    supervisor_llm_config: LLMModelConfig = _default_llm_config(
        reasoning_effort="high",
        max_output_tokens=32_000,
    )
    writer_llm_config: LLMModelConfig = _default_llm_config(
        reasoning_effort="high",
        max_output_tokens=64_000,
    )
    report_reviewer_llm_config: LLMModelConfig = _default_llm_config(
        reasoning_effort="high",
        max_output_tokens=64_000,
        structured=True,
    )

    @model_validator(mode="before")
    @classmethod
    def _apply_env_defaults(cls, data: object) -> object:
        """Populate omitted fields from uppercased environment variables."""
        if not isinstance(data, Mapping):
            return data

        values = dict(data)
        for field_name in cls.model_fields:
            if field_name not in values:
                env_value = os.getenv(field_name.upper())
                if env_value is not None:
                    values[field_name] = env_value

        return values

    @classmethod
    def _from_runnable_config(cls, config: RunnableConfig) -> Configuration:
        """Build a `Configuration` from `config["configurable"]`, env vars, and defaults.

        Non-`None` entries in `config["configurable"]` take precedence over
        uppercased environment variables, which in turn override class defaults.
        """
        configurable = config.get("configurable", {})
        values = {
            field_name: configurable[field_name]
            for field_name in cls.model_fields
            if field_name in configurable and configurable[field_name] is not None
        }
        return cls(**values)

    @classmethod
    def from_runtime(
        cls,
        runtime: Runtime[Configuration] | ToolRuntime[Configuration] | None,
        config: RunnableConfig | None = None,
    ) -> Configuration:
        """Resolve `Configuration` from runtime context or `RunnableConfig`.

        Returns `runtime.context` directly when it is already a `Configuration`
        instance; otherwise falls back to `config["configurable"]`, uppercased
        environment variables, and class defaults.

        Args:
            runtime: LangGraph node or tool runtime carrying `context`.
            config: Optional runnable configuration used when `runtime.context`
                is absent or not a `Configuration`.
        """
        if runtime is not None and isinstance(runtime.context, cls):
            return runtime.context

        return cls._from_runnable_config(config or {})

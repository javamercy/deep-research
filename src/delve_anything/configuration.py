"""Runtime configuration models, environment overrides, and session helpers."""

from __future__ import annotations

import copy
import os
from collections.abc import Mapping
from datetime import date
from functools import partial
from typing import TYPE_CHECKING, Any, Final

from pydantic import Field, field_validator, model_validator

from delve_anything.concurrency import (
    DEFAULT_LLM_MAX_CONCURRENCY,
    DEFAULT_LLM_SUMMARIZATION_MAX_CONCURRENCY,
    DEFAULT_TAVILY_MAX_CONCURRENCY,
)
from delve_anything.models import parse_model_spec
from delve_anything.schemas.base import BaseAppModel

if TYPE_CHECKING:
    from langchain_core.runnables import RunnableConfig
    from langgraph.prebuilt import ToolRuntime
    from langgraph.runtime import Runtime

_ENV_PREFIX: Final[str] = "DELVE_ANYTHING_"
_DEFAULT_MODEL: Final[str] = "openrouter:deepseek/deepseek-v4.1-flash-1214"
# OpenRouter provider routing for the default model. No provider is preferred:
# any endpoint that serves fp8 and charges at most $0.30 per million output
# tokens may take a call, so a run can move between providers as prices change.
# Without the fp8 filter OpenRouter may route to a cheaper 4-bit endpoint; if no
# endpoint passes both filters the request fails instead of exceeding the cap.
# These are `ChatOpenRouter` kwargs: they apply only to `openrouter:` models and
# never reach other providers (OpenAI, Anthropic, Google, Ollama). The price is a
# string because the OpenRouter SDK types `max_price` values as strings: with a
# float it silently drops the whole `provider` block, and no routing is sent.
_DEFAULT_OPENROUTER_MAX_COMPLETION_PRICE: Final[str] = "0.30"  # $ per 1M output tokens
# Any: heterogeneous provider kwargs forwarded verbatim to `init_chat_model`.
_DEFAULT_OPENROUTER_PROVIDER_KWARGS: Final[Mapping[str, Any]] = {
    "openrouter_provider": {
        "allow_fallbacks": True,
        "quantizations": ["fp8"],
        "max_price": {"completion": _DEFAULT_OPENROUTER_MAX_COMPLETION_PRICE},
        "require_parameters": True,
    },
}
# Any: heterogeneous structured-output kwargs forwarded to `with_structured_output`.
_DEFAULT_STRUCTURED_OUTPUT_KWARGS: Final[Mapping[str, Any]] = {
    "method": "json_schema",
    "strict": True,
}
LLM_CONFIG_FIELD_NAMES: Final[tuple[str, ...]] = (
    "clarification_llm_config",
    "research_brief_llm_config",
    "recon_queries_llm_config",
    "research_plan_llm_config",
    "researcher_llm_config",
    "summarization_llm_config",
    "compression_llm_config",
    "research_reviewer_llm_config",
    "supervisor_llm_config",
    "writer_llm_config",
    "report_reviewer_llm_config",
)


class LLMModelConfig(BaseAppModel):
    """Provider-agnostic model parameters for a single agent role.

    Attributes:
        model: Model identifier in `'provider:model'` format (for example,
            `'openrouter:deepseek/deepseek-v4.1-flash-1214'`,
            `'openai:gpt-6-luna'`, `'anthropic:claude-haiku-5-5'`,
            `'google_genai:gemini-3.8-flash'`, or `'ollama:qwen4:35b-a3b'`).
        max_output_tokens: Maximum output tokens (`max_tokens` for most
            providers, `max_completion_tokens` for OpenRouter, `num_predict`
            for Ollama), or `None` to use the provider default.
        temperature: Sampling temperature, or `None` to use the provider
            default.
        reasoning_effort: Reasoning effort level (for example `'low'`,
            `'medium'`, `'high'`), translated per provider when set, or
            `None` to omit explicit reasoning settings.
        timeout_seconds: Per-request timeout in seconds (defaults to `60.0`).
            Responses stream by default, so this limits the wait for each chunk
            rather than the whole response (converted to milliseconds for OpenRouter, merged into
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
        fallback_models: Optional ordered sequence of fallback `LLMModelConfig`
            entries tried when the primary model exhausts retries, hits a
            provider/model fatal error, or exceeds context limits. Nested
            `fallback_models` inside a fallback entry are forbidden.
    """

    model: str
    max_output_tokens: int | None = Field(default=None, gt=0)
    temperature: float | None = None
    reasoning_effort: str | None = None
    timeout_seconds: float | None = Field(default=60.0, gt=0)
    max_retries: int | None = Field(default=3, ge=1)
    # Any: provider-specific kwargs vary freely across LangChain chat model integrations.
    provider_kwargs: dict[str, Any] = Field(default_factory=dict)
    # Any: structured-output kwargs vary across LangChain provider implementations.
    structured_output_kwargs: dict[str, Any] = Field(default_factory=dict)
    fallback_models: tuple[LLMModelConfig, ...] = Field(default=())

    @field_validator("model")
    @classmethod
    def _normalize_model(cls, value: str) -> str:
        """Validate and canonicalize `'provider:model'` identifiers."""
        provider, model_id = parse_model_spec(value)
        return f"{provider}:{model_id}"

    @field_validator("fallback_models")
    @classmethod
    def _reject_nested_fallbacks(
        cls, value: tuple[LLMModelConfig, ...]
    ) -> tuple[LLMModelConfig, ...]:
        """Forbid nested `fallback_models` inside fallback entries to keep chains flat."""
        if any(entry.fallback_models for entry in value):
            raise ValueError("Nested fallback_models inside a fallback entry are not supported.")
        return value


LLMModelConfig.model_rebuild()


def _build_default_llm_config(
    *,
    reasoning_effort: str,
    max_output_tokens: int,
    is_structured: bool = False,
) -> LLMModelConfig:
    """Build an isolated default `LLMModelConfig` for a pipeline role."""
    return LLMModelConfig(
        model=_DEFAULT_MODEL,
        reasoning_effort=reasoning_effort,
        max_output_tokens=max_output_tokens,
        provider_kwargs=copy.deepcopy(_DEFAULT_OPENROUTER_PROVIDER_KWARGS),
        structured_output_kwargs=(dict(_DEFAULT_STRUCTURED_OUTPUT_KWARGS) if is_structured else {}),
    )


class Configuration(BaseAppModel):
    """Runtime configuration for the deep research graphs.

    When resolved via `from_runtime` or `_from_runnable_config`, values come
    from `runtime.context` (if already a `Configuration` instance), then
    `config["configurable"]`, then `DELVE_ANYTHING_*` environment variables, and
    finally class defaults.

    Attributes:
        as_of: Effective date used to format prompt dates; defaults to the
            current local date when `Configuration` is instantiated (including
            when explicitly passed as `None`) so a run keeps a stable prompt
            date across nodes.
        default_model: Optional `'provider:model'` identifier applied as a
            clean `LLMModelConfig(model=...)` to any omitted `*_llm_config`
            field (leaving `reasoning_effort`, `max_output_tokens`,
            `temperature`, `provider_kwargs`, and `structured_output_kwargs`
            at provider defaults). Explicit per-role `*_llm_config` entries
            take precedence over `default_model`.
        max_structured_output_retries: Maximum total attempts for structured
            LLM calls.
        allow_clarification: Whether scoping may pause to ask the user a
            clarifying question.
        enable_research_review: Whether `review_research` audits compressed
            findings with an LLM. When false, compressed findings pass
            through unreviewed without a recovery event.
        enable_report_review: Whether `review_report` audits the draft with
            an LLM. Off by default: in the writer evals the reviewer changed
            few words for about half the writer cost. When false, the draft is
            only cleaned and its citations formatted, without a recovery event.
        max_concurrent_researchers: Maximum number of parallel researchers
            dispatched per supervisor iteration (advertised in the prompt and
            enforced in `delegate_research`).
        max_concurrent_llm_calls: Maximum simultaneous in-flight LLM calls per
            run across all roles (bounded further by the process-wide LLM
            ceiling in `concurrency.py`).
        max_concurrent_summarizations: Maximum simultaneous in-flight webpage
            summarization LLM calls per run (bounded further by the
            process-wide summarization ceiling in `concurrency.py`).
        max_concurrent_tavily_calls: Maximum simultaneous in-flight Tavily
            search calls per run (bounded further by the process-wide Tavily
            ceiling in `concurrency.py`).
        max_supervisor_iterations: Maximum supervisor delegation turns.
        max_added_plan_tasks: Maximum emergent tasks added via
            `UpdateResearchPlan.additions` per supervisor run.
        max_researcher_tool_calls: Maximum tool calls allowed per researcher.
        max_researcher_tool_calls_per_turn: Maximum tool calls executed in a
            single researcher turn.
        max_content_length: Character limit for raw webpage content passed to
            summarization.
        circuit_breaker_failure_threshold: Consecutive exhausted transient
            failures before opening a session-scoped circuit breaker for a
            provider or search dependency.
        clarification_llm_config: Model settings for `assess_clarification`.
        research_brief_llm_config: Model settings for `write_research_brief`.
        recon_queries_llm_config: Model settings for `create_recon_queries`.
        research_plan_llm_config: Model settings for `create_plan`.
        researcher_llm_config: Model settings for `conduct_research`.
        summarization_llm_config: Model settings for webpage summarization in
            `tavily_search`.
        compression_llm_config: Model settings for `compress_research`.
        research_reviewer_llm_config: Model settings for `review_research`.
        supervisor_llm_config: Model settings for `supervise_research`.
        writer_llm_config: Model settings for `write_report`.
        report_reviewer_llm_config: Model settings for `review_report`.
    """

    as_of: date | None = Field(default=None, validate_default=True)
    default_model: str | None = None
    max_structured_output_retries: int = Field(default=3, ge=1)
    allow_clarification: bool = True
    enable_research_review: bool = False
    enable_report_review: bool = False
    max_concurrent_researchers: int = Field(default=4, ge=1)
    max_concurrent_llm_calls: int = Field(default=DEFAULT_LLM_MAX_CONCURRENCY, ge=1)
    max_concurrent_summarizations: int = Field(
        default=DEFAULT_LLM_SUMMARIZATION_MAX_CONCURRENCY, ge=1
    )
    max_concurrent_tavily_calls: int = Field(default=DEFAULT_TAVILY_MAX_CONCURRENCY, ge=1)
    max_supervisor_iterations: int = Field(default=5, ge=1)
    max_added_plan_tasks: int = Field(default=1, ge=1)
    max_researcher_tool_calls: int = Field(default=6, ge=1)
    max_researcher_tool_calls_per_turn: int = Field(default=2, ge=1)
    max_content_length: int = Field(default=20_000, ge=1)
    circuit_breaker_failure_threshold: int = Field(default=3, ge=1)

    clarification_llm_config: LLMModelConfig = Field(
        default_factory=partial(
            _build_default_llm_config,
            reasoning_effort="low",
            max_output_tokens=16_000,
            is_structured=True,
        )
    )
    research_brief_llm_config: LLMModelConfig = Field(
        default_factory=partial(
            _build_default_llm_config,
            reasoning_effort="low",
            max_output_tokens=16_000,
            is_structured=True,
        )
    )
    recon_queries_llm_config: LLMModelConfig = Field(
        default_factory=partial(
            _build_default_llm_config,
            reasoning_effort="low",
            max_output_tokens=8_000,
            is_structured=True,
        )
    )
    research_plan_llm_config: LLMModelConfig = Field(
        default_factory=partial(
            _build_default_llm_config,
            reasoning_effort="high",
            max_output_tokens=64_000,
            is_structured=True,
        )
    )
    researcher_llm_config: LLMModelConfig = Field(
        default_factory=partial(
            _build_default_llm_config,
            reasoning_effort="low",
            max_output_tokens=32_000,
        )
    )
    summarization_llm_config: LLMModelConfig = Field(
        default_factory=partial(
            _build_default_llm_config,
            reasoning_effort="none",
            max_output_tokens=16_000,
            is_structured=True,
        )
    )
    compression_llm_config: LLMModelConfig = Field(
        default_factory=partial(
            _build_default_llm_config,
            reasoning_effort="low",
            max_output_tokens=64_000,
            is_structured=True,
        )
    )
    research_reviewer_llm_config: LLMModelConfig = Field(
        default_factory=partial(
            _build_default_llm_config,
            reasoning_effort="low",
            max_output_tokens=32_000,
            is_structured=True,
        )
    )
    supervisor_llm_config: LLMModelConfig = Field(
        default_factory=partial(
            _build_default_llm_config,
            reasoning_effort="high",
            max_output_tokens=64_000,
        )
    )
    writer_llm_config: LLMModelConfig = Field(
        default_factory=partial(
            _build_default_llm_config,
            reasoning_effort="high",
            max_output_tokens=80_000,
        )
    )
    report_reviewer_llm_config: LLMModelConfig = Field(
        default_factory=partial(
            _build_default_llm_config,
            reasoning_effort="high",
            max_output_tokens=64_000,
        )
    )

    @property
    def today_str(self) -> str:
        """Formatted prompt date string derived from `as_of` (e.g., `Mon Nov 23, 2026`)."""
        return format_prompt_date(self.as_of)

    @field_validator("as_of", mode="before")
    @classmethod
    def _resolve_default_as_of(cls, value: object) -> object:
        """Resolve `None` or blank `as_of` values to today's local date once at init."""
        if value is None or (isinstance(value, str) and not value.strip()):
            return date.today()
        return value

    @field_validator("default_model", mode="before")
    @classmethod
    def _normalize_default_model(cls, value: object) -> object:
        """Normalize blank `default_model` values to `None` and canonicalize `'provider:model'`."""
        if value is None:
            return None
        if isinstance(value, str):
            if not value.strip():
                return None
            provider, model_id = parse_model_spec(value)
            return f"{provider}:{model_id}"
        return value

    @model_validator(mode="before")
    @classmethod
    def _apply_env_defaults(cls, raw_values: object) -> object:
        """Populate omitted fields from `DELVE_ANYTHING_*` env vars, then apply `default_model`."""
        if not isinstance(raw_values, Mapping):
            return raw_values

        values = dict(raw_values)
        for field_name in cls.model_fields:
            if field_name not in values:
                env_value = os.getenv(f"{_ENV_PREFIX}{field_name.upper()}")
                if env_value is not None:
                    values[field_name] = env_value

        raw_default_model = values.get("default_model")
        if isinstance(raw_default_model, str) and raw_default_model.strip():
            try:
                provider, model_id = parse_model_spec(raw_default_model)
            except ValueError:
                # Defer invalid specs to the `default_model` field validator for a single clear error.
                return values
            normalized_model = f"{provider}:{model_id}"
            for role_field in LLM_CONFIG_FIELD_NAMES:
                if role_field not in values:
                    values[role_field] = LLMModelConfig(model=normalized_model)

        return values

    @classmethod
    def _from_runnable_config(cls, config: RunnableConfig) -> Configuration:
        """Build a `Configuration` from `config["configurable"]`, env vars, and defaults.

        Non-`None` entries in `config["configurable"]` take precedence over
        `DELVE_ANYTHING_*` environment variables, which in turn override class defaults.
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
        instance; otherwise falls back to `config["configurable"]`,
        `DELVE_ANYTHING_*` environment variables, and class defaults.

        Args:
            runtime: LangGraph node or tool runtime carrying `context`.
            config: Optional runnable configuration used when `runtime.context`
                is absent or not a `Configuration`.
        """
        if runtime is not None and isinstance(runtime.context, cls):
            return runtime.context

        return cls._from_runnable_config(config or {})


def format_prompt_date(as_of: date | None = None) -> str:
    """Format `as_of` (or today's local date) for prompts (e.g., `Mon Nov 23, 2026`)."""
    target = as_of if as_of is not None else date.today()
    # `%-d` is unsupported on Windows, so the unpadded day is formatted separately.
    return f"{target:%a %b} {target.day}, {target:%Y}"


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

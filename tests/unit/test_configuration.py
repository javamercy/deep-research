"""Configuration defaults, fallback chains, circuit breaker, and `default_model` validation.

Spec: docs/exception-handling/spec.md §4.2, §9.1; docs/cli/SPEC.md §6.1.
"""

from datetime import date

import pytest
from pydantic import ValidationError

from deep_research.configuration import Configuration, LLMModelConfig, format_prompt_date

_ROLE_CONFIG_FIELDS: tuple[str, ...] = (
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


def test_flat_fallback_models_preserve_isolated_provider_kwargs() -> None:
    primary = LLMModelConfig(
        model="openrouter:deepseek/deepseek-v4.1-flash-1017:floor",
        provider_kwargs={"openrouter_provider": {"allow_fallbacks": False}},
        fallback_models=(
            LLMModelConfig(model="anthropic:claude-sonnet-4-6", reasoning_effort="medium"),
            LLMModelConfig(model="openai:gpt-5.4"),
        ),
    )

    config = Configuration(writer_llm_config=primary)

    assert len(config.writer_llm_config.fallback_models) == 2
    assert config.writer_llm_config.fallback_models[0].provider_kwargs == {}
    assert config.writer_llm_config.fallback_models[1].model == "openai:gpt-5.4"


def test_nested_fallback_models_are_rejected() -> None:
    nested = LLMModelConfig(
        model="anthropic:claude-sonnet-4-6",
        fallback_models=(LLMModelConfig(model="openai:gpt-5.4"),),
    )

    with pytest.raises(ValidationError, match="Nested fallback_models"):
        LLMModelConfig(
            model="openrouter:deepseek/deepseek-v4.1-flash-1017:floor",
            fallback_models=(nested,),
        )


def test_circuit_breaker_failure_threshold_defaults_to_three() -> None:
    config = Configuration()

    assert config.circuit_breaker_failure_threshold == 3


@pytest.mark.parametrize(
    "invalid_threshold", [pytest.param(0, id="zero"), pytest.param(-1, id="negative")]
)
def test_circuit_breaker_failure_threshold_rejects_non_positive_values(
    invalid_threshold: int,
) -> None:
    with pytest.raises(ValidationError):
        Configuration(circuit_breaker_failure_threshold=invalid_threshold)


def test_default_model_populates_all_eleven_roles_with_clean_provider_defaults() -> None:
    config = Configuration(default_model="openai:gpt-5.4")

    assert config.default_model == "openai:gpt-5.4"
    for field_name in _ROLE_CONFIG_FIELDS:
        role_config = getattr(config, field_name)
        assert role_config.model == "openai:gpt-5.4"
        assert role_config.reasoning_effort is None
        assert role_config.max_output_tokens is None
        assert role_config.temperature is None
        assert role_config.provider_kwargs == {}
        assert role_config.structured_output_kwargs == {}
        assert role_config.timeout_seconds == 60.0
        assert role_config.max_retries == 3


def test_default_model_normalizes_provider_alias() -> None:
    config = Configuration(default_model="google-genai:gemini-3.1-pro-preview")

    assert config.default_model == "google_genai:gemini-3.1-pro-preview"
    assert config.writer_llm_config.model == "google_genai:gemini-3.1-pro-preview"


@pytest.mark.parametrize(
    "invalid_model",
    [pytest.param("gpt-5.4", id="missing-provider"), pytest.param("openai:", id="missing-model")],
)
def test_default_model_rejects_invalid_model_spec(invalid_model: str) -> None:
    with pytest.raises(ValidationError, match="provider:model"):
        Configuration(default_model=invalid_model)


@pytest.mark.parametrize(
    "blank_model",
    [pytest.param("", id="empty"), pytest.param("   ", id="whitespace")],
)
def test_blank_default_model_normalizes_to_none_and_keeps_builtin_defaults(
    blank_model: str,
) -> None:
    config = Configuration(default_model=blank_model)

    assert config.default_model is None
    assert config.writer_llm_config.model.startswith("openrouter:")
    assert config.writer_llm_config.reasoning_effort == "high"
    assert config.writer_llm_config.max_output_tokens == 64_000
    assert "openrouter_provider" in config.writer_llm_config.provider_kwargs


def test_default_model_preserves_explicit_per_role_overrides() -> None:
    config = Configuration.model_validate(
        {
            "default_model": "openai:gpt-5.4",
            "writer_llm_config": {
                "model": "anthropic:claude-sonnet-4-6",
                "reasoning_effort": "high",
                "max_output_tokens": 32_000,
            },
        }
    )

    assert config.default_model == "openai:gpt-5.4"
    assert config.writer_llm_config.model == "anthropic:claude-sonnet-4-6"
    assert config.writer_llm_config.reasoning_effort == "high"
    assert config.writer_llm_config.max_output_tokens == 32_000
    for field_name in _ROLE_CONFIG_FIELDS:
        if field_name == "writer_llm_config":
            continue
        assert getattr(config, field_name).model == "openai:gpt-5.4"


def test_default_model_env_var_populates_omitted_roles(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("DEEP_RESEARCH_DEFAULT_MODEL", "anthropic:claude-sonnet-4-6")

    config = Configuration()

    assert config.default_model == "anthropic:claude-sonnet-4-6"
    assert config.supervisor_llm_config.model == "anthropic:claude-sonnet-4-6"
    assert config.supervisor_llm_config.provider_kwargs == {}
    assert config.clarification_llm_config.structured_output_kwargs == {}


def test_unprefixed_env_var_is_ignored(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("DEFAULT_MODEL", "anthropic:claude-sonnet-4-6")

    config = Configuration()

    assert config.default_model is None


def test_configuration_without_default_model_keeps_openrouter_defaults() -> None:
    config = Configuration()

    assert config.default_model is None
    assert config.clarification_llm_config.structured_output_kwargs == {
        "method": "json_schema",
        "strict": True,
    }
    assert config.writer_llm_config.reasoning_effort == "high"
    assert config.writer_llm_config.max_output_tokens == 64_000


@pytest.mark.parametrize(
    ("as_of", "expected"),
    [
        pytest.param(date(2026, 12, 5), "Sat Dec 5, 2026", id="unpadded-single-digit-day"),
        pytest.param(date(2026, 11, 23), "Mon Nov 23, 2026", id="two-digit-day"),
    ],
)
def test_prompt_date_is_rendered_without_platform_specific_directives(
    as_of: date, expected: str
) -> None:
    assert format_prompt_date(as_of) == expected

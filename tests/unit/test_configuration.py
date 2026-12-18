"""Configuration defaults, fallback chains, circuit breaker, and `default_model` validation."""

import json
from datetime import date

import pytest
from openrouter import components
from openrouter.utils import serialize_request_body
from pydantic import ValidationError

from delve_anything.configuration import (
    LLM_CONFIG_FIELD_NAMES,
    Configuration,
    LLMModelConfig,
    format_prompt_date,
)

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
        model="openrouter:deepseek/deepseek-v4.1-flash-1214",
        provider_kwargs={"openrouter_provider": {"allow_fallbacks": False}},
        fallback_models=(
            LLMModelConfig(model="anthropic:claude-haiku-5-5", reasoning_effort="medium"),
            LLMModelConfig(model="openai:gpt-6-luna"),
        ),
    )

    config = Configuration(writer_llm_config=primary)

    assert len(config.writer_llm_config.fallback_models) == 2
    assert config.writer_llm_config.fallback_models[0].provider_kwargs == {}
    assert config.writer_llm_config.fallback_models[1].model == "openai:gpt-6-luna"


def test_nested_fallback_models_are_rejected() -> None:
    nested = LLMModelConfig(
        model="anthropic:claude-haiku-5-5",
        fallback_models=(LLMModelConfig(model="openai:gpt-6-luna"),),
    )

    with pytest.raises(ValidationError, match="Nested fallback_models"):
        LLMModelConfig(
            model="openrouter:deepseek/deepseek-v4.1-flash-1214",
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
    config = Configuration(default_model="openai:gpt-6-luna")

    assert config.default_model == "openai:gpt-6-luna"
    for field_name in _ROLE_CONFIG_FIELDS:
        role_config = getattr(config, field_name)
        assert role_config.model == "openai:gpt-6-luna"
        assert role_config.reasoning_effort is None
        assert role_config.max_output_tokens is None
        assert role_config.temperature is None
        assert role_config.provider_kwargs == {}
        assert role_config.structured_output_kwargs == {}
        assert role_config.timeout_seconds == 60.0
        assert role_config.max_retries == 3


def test_default_model_normalizes_provider_alias() -> None:
    config = Configuration(default_model="google-genai:gemini-3.8-flash")

    assert config.default_model == "google_genai:gemini-3.8-flash"
    assert config.writer_llm_config.model == "google_genai:gemini-3.8-flash"


@pytest.mark.parametrize(
    "invalid_model",
    [
        pytest.param("gpt-6-luna", id="missing-provider"),
        pytest.param("openai:", id="missing-model"),
    ],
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
    assert config.writer_llm_config.max_output_tokens == 80_000
    assert "openrouter_provider" in config.writer_llm_config.provider_kwargs


def test_default_model_preserves_explicit_per_role_overrides() -> None:
    config = Configuration.model_validate(
        {
            "default_model": "openai:gpt-6-luna",
            "writer_llm_config": {
                "model": "anthropic:claude-haiku-5-5",
                "reasoning_effort": "high",
                "max_output_tokens": 32_000,
            },
        }
    )

    assert config.default_model == "openai:gpt-6-luna"
    assert config.writer_llm_config.model == "anthropic:claude-haiku-5-5"
    assert config.writer_llm_config.reasoning_effort == "high"
    assert config.writer_llm_config.max_output_tokens == 32_000
    for field_name in _ROLE_CONFIG_FIELDS:
        if field_name == "writer_llm_config":
            continue
        assert getattr(config, field_name).model == "openai:gpt-6-luna"


def test_default_model_env_var_populates_omitted_roles(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("DELVE_ANYTHING_DEFAULT_MODEL", "anthropic:claude-haiku-5-5")

    config = Configuration()

    assert config.default_model == "anthropic:claude-haiku-5-5"
    assert config.supervisor_llm_config.model == "anthropic:claude-haiku-5-5"
    assert config.supervisor_llm_config.provider_kwargs == {}
    assert config.clarification_llm_config.structured_output_kwargs == {}


def test_unprefixed_env_var_is_ignored(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("DEFAULT_MODEL", "anthropic:claude-haiku-5-5")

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
    assert config.writer_llm_config.max_output_tokens == 80_000


def test_builtin_default_routes_every_role_to_fp8_endpoints_under_the_price_cap() -> None:
    config = Configuration()

    roles = [getattr(config, name) for name in LLM_CONFIG_FIELD_NAMES]

    assert {role.model for role in roles} == {"openrouter:deepseek/deepseek-v4.1-flash-1214"}
    for role in roles:
        assert role.provider_kwargs["openrouter_provider"] == {
            "allow_fallbacks": True,
            "quantizations": ["fp8"],
            "max_price": {"completion": "0.30"},
            "require_parameters": True,
        }
        assert role.fallback_models == ()


def test_builtin_default_routing_survives_the_openrouter_sdk_request_body() -> None:
    # The SDK silently drops the whole `provider` block if a value has the wrong
    # type (a float `max_price` did), so check the body it would really send.
    routing = Configuration().writer_llm_config.provider_kwargs["openrouter_provider"]
    request = components.ChatRequest(
        model="deepseek/deepseek-v4.1-flash-1214",
        messages=[{"role": "user", "content": "hi"}],
        provider=routing,
    )

    body = json.loads(
        serialize_request_body(request, False, False, "json", components.ChatRequest).content
    )

    assert body["provider"] == routing


def test_builtin_default_prefers_no_provider() -> None:
    routing = Configuration().writer_llm_config.provider_kwargs["openrouter_provider"]

    assert "order" not in routing
    assert "only" not in routing


def test_builtin_provider_kwargs_are_isolated_per_role() -> None:
    config = Configuration()

    config.writer_llm_config.provider_kwargs["openrouter_provider"]["quantizations"].append("fp4")
    config.writer_llm_config.provider_kwargs["openrouter_provider"]["max_price"]["completion"] = 9

    assert config.researcher_llm_config.provider_kwargs["openrouter_provider"] == {
        "allow_fallbacks": True,
        "quantizations": ["fp8"],
        "max_price": {"completion": "0.30"},
        "require_parameters": True,
    }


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


def test_reviewers_are_off_by_default() -> None:
    configuration = Configuration()

    assert configuration.enable_research_review is False
    assert configuration.enable_report_review is False
    assert configuration.max_concurrent_researchers == 4
    assert configuration.max_researcher_tool_calls == 6
    assert configuration.max_concurrent_llm_calls == 12


def test_env_can_switch_reviewers_on(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("DELVE_ANYTHING_ENABLE_RESEARCH_REVIEW", "true")
    monkeypatch.setenv("DELVE_ANYTHING_ENABLE_REPORT_REVIEW", "1")
    configuration = Configuration()

    assert configuration.enable_research_review is True
    assert configuration.enable_report_review is True


def test_writer_has_a_larger_output_limit_than_the_other_high_effort_roles() -> None:
    configuration = Configuration()

    assert configuration.writer_llm_config.max_output_tokens == 80_000
    assert configuration.writer_llm_config.reasoning_effort == "high"
    assert configuration.researcher_llm_config.max_output_tokens == 32_000
    # Only the writer was raised to 80k; the 64k roles keep their limit.
    for field_name in (
        "research_plan_llm_config",
        "compression_llm_config",
        "supervisor_llm_config",
        "report_reviewer_llm_config",
    ):
        assert getattr(configuration, field_name).max_output_tokens == 64_000

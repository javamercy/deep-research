"""Fallback model chain and circuit breaker threshold validation in `Configuration`.

Spec: docs/exception-handling/spec.md §4.2, §9.1.
"""

import pytest
from pydantic import ValidationError

from deep_research.configuration import Configuration, LLMModelConfig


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

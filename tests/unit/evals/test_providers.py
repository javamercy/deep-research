"""Provider pinning for eval runs: every node on one model and one endpoint, no fallbacks.

Baseline: APPROACH §9 provider pinning; OpenRouter "Targeting Specific Provider Endpoints".
"""

from __future__ import annotations

from evals.metadata import agent_llm
from evals.providers import EVAL_MODEL, EVAL_PROVIDER, pin_provider

from delve_anything.configuration import LLM_CONFIG_FIELD_NAMES, Configuration, LLMModelConfig


def test_every_node_is_pinned_to_one_endpoint_without_fallbacks() -> None:
    pinned = pin_provider(Configuration())

    for name in LLM_CONFIG_FIELD_NAMES:
        config = getattr(pinned, name)
        assert config.model == EVAL_MODEL
        assert ":floor" not in config.model
        assert config.provider_kwargs["openrouter_provider"] == {
            "order": [EVAL_PROVIDER],
            "allow_fallbacks": False,
            "require_parameters": True,
        }
        assert config.fallback_models == ()


def test_pinning_keeps_other_node_settings_and_drops_model_fallbacks() -> None:
    writer = Configuration().writer_llm_config.model_copy(
        update={
            "provider_kwargs": {"openrouter_provider": {"ignore": ["x"]}, "streaming": True},
            "fallback_models": (LLMModelConfig(model="openai:gpt-6-luna"),),
        }
    )
    original = Configuration(writer_llm_config=writer)

    pinned = pin_provider(original).writer_llm_config

    assert pinned.provider_kwargs["streaming"] is True
    assert "ignore" not in pinned.provider_kwargs["openrouter_provider"]
    assert pinned.reasoning_effort == original.writer_llm_config.reasoning_effort
    assert pinned.max_output_tokens == original.writer_llm_config.max_output_tokens
    assert pinned.structured_output_kwargs == original.writer_llm_config.structured_output_kwargs
    assert pinned.fallback_models == ()
    assert original.writer_llm_config.fallback_models != ()


def test_metadata_sees_the_pin() -> None:
    nodes = agent_llm(pin_provider(Configuration()))

    assert all(node["pinned"] for node in nodes.values())
    assert {node["model"] for node in nodes.values()} == {EVAL_MODEL}

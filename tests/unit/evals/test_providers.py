"""Eval routing: every node on one model, OpenRouter fp8 endpoints under a price cap, no fallbacks.

Baseline: existing behavior of `evals.providers` and OpenRouter Provider
Selection docs (`quantizations`, `max_price`).
"""

from __future__ import annotations

import json

from evals.metadata import agent_llm
from evals.providers import (
    EVAL_MAX_COMPLETION_PRICE,
    EVAL_MODEL,
    eval_openrouter_provider,
    route_eval_model,
)
from openrouter import components
from openrouter.utils import serialize_request_body

from delve_anything.configuration import LLM_CONFIG_FIELD_NAMES, Configuration, LLMModelConfig

_EXPECTED_ROUTING = {
    "allow_fallbacks": True,
    "quantizations": ["fp8"],
    "max_price": {"completion": "0.30"},
    "require_parameters": True,
}


def test_every_node_runs_the_eval_model_on_fp8_under_the_price_cap() -> None:
    routed = route_eval_model(Configuration())

    for name in LLM_CONFIG_FIELD_NAMES:
        config = getattr(routed, name)
        assert config.model == EVAL_MODEL
        assert ":floor" not in config.model
        assert config.provider_kwargs["openrouter_provider"] == _EXPECTED_ROUTING
        assert config.fallback_models == ()
    assert EVAL_MAX_COMPLETION_PRICE == "0.30"


def test_eval_routing_survives_the_openrouter_sdk_request_body() -> None:
    # The SDK silently drops the whole `provider` block if a value has the wrong
    # type (a float `max_price` did), so check the body it would really send.
    request = components.ChatRequest(
        model="deepseek/deepseek-v4.1-flash-1214",
        messages=[{"role": "user", "content": "hi"}],
        provider=eval_openrouter_provider(),
    )

    body = json.loads(
        serialize_request_body(request, False, False, "json", components.ChatRequest).content
    )

    assert body["provider"] == _EXPECTED_ROUTING


def test_eval_routing_prefers_no_provider() -> None:
    routing = eval_openrouter_provider()

    assert "order" not in routing
    assert "only" not in routing


def test_eval_routing_is_a_fresh_copy_per_node() -> None:
    routed = route_eval_model(Configuration())

    routed.writer_llm_config.provider_kwargs["openrouter_provider"]["quantizations"].append("fp4")
    routed.writer_llm_config.provider_kwargs["openrouter_provider"]["max_price"]["completion"] = 9

    assert routed.researcher_llm_config.provider_kwargs["openrouter_provider"] == _EXPECTED_ROUTING
    assert eval_openrouter_provider() == _EXPECTED_ROUTING


def test_routing_replaces_node_routing_keeps_other_settings_and_drops_model_fallbacks() -> None:
    writer = Configuration().writer_llm_config.model_copy(
        update={
            "provider_kwargs": {
                "openrouter_provider": {"order": ["pareto-inference/fp8"]},
                "streaming": True,
            },
            "fallback_models": (LLMModelConfig(model="openai:gpt-6-luna"),),
        }
    )
    original = Configuration(writer_llm_config=writer)

    routed = route_eval_model(original).writer_llm_config

    assert routed.provider_kwargs["streaming"] is True
    assert routed.provider_kwargs["openrouter_provider"] == _EXPECTED_ROUTING
    assert routed.reasoning_effort == original.writer_llm_config.reasoning_effort
    assert routed.max_output_tokens == original.writer_llm_config.max_output_tokens
    assert routed.structured_output_kwargs == original.writer_llm_config.structured_output_kwargs
    assert routed.fallback_models == ()
    assert original.writer_llm_config.fallback_models != ()


def test_non_openrouter_model_gets_no_openrouter_routing() -> None:
    routed = route_eval_model(Configuration(), model="openai:gpt-6-luna")

    for name in LLM_CONFIG_FIELD_NAMES:
        config = getattr(routed, name)
        assert config.model == "openai:gpt-6-luna"
        assert "openrouter_provider" not in config.provider_kwargs


def test_metadata_sees_the_routing_as_constrained() -> None:
    nodes = agent_llm(route_eval_model(Configuration()))

    assert all(node["routing_constrained"] for node in nodes.values())
    assert {node["model"] for node in nodes.values()} == {EVAL_MODEL}
    assert all(node["openrouter_provider"] == _EXPECTED_ROUTING for node in nodes.values())

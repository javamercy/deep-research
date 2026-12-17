"""Model and OpenRouter routing for eval runs: one model, fp8 only, price-capped.

Eval runs use `deepseek/deepseek-v4.1-flash-1214` with no preferred provider:
any OpenRouter endpoint that serves fp8 and charges at most $0.30 per million
output tokens may serve a call, and the request fails rather than exceeding the
cap if no endpoint matches both filters. Requiring `fp8` prevents routing to
lower-precision (e.g. fp4) endpoints. Eval runs apply this routing themselves
so changes to `src` defaults cannot silently alter what an experiment measures.
`ChatOpenRouter` does not report which provider served a call
(`response_metadata` has no `provider`); OpenRouter's
`GET /api/v1/generation?id=<response id>` exposes it as `provider_name`.

Per OpenRouter's Provider Selection docs, `quantizations` and `max_price` (USD
per million tokens) filter endpoints and `allow_fallbacks: true` lets any
matching endpoint serve the request. The price must be a string: the OpenRouter
SDK (`openrouter` 1.3.x, used by `ChatOpenRouter`) types `max_price` values as
strings and silently drops the entire `provider` block when a numeric value is
passed, leaving requests unrouted. `openrouter_provider` is a `ChatOpenRouter`
kwarg, so it is set only on `openrouter:` models; other providers (OpenAI,
Anthropic, Google, Ollama) never receive it.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, Final

from delve_anything.configuration import LLM_CONFIG_FIELD_NAMES
from delve_anything.models import parse_model_spec

if TYPE_CHECKING:
    from collections.abc import Mapping

    from delve_anything.configuration import Configuration

EVAL_MODEL: Final[str] = "openrouter:deepseek/deepseek-v4.1-flash-1214"
EVAL_QUANTIZATIONS: Final[tuple[str, ...]] = ("fp8",)
EVAL_MAX_COMPLETION_PRICE: Final[str] = "0.30"  # $ per 1M output tokens; str, see above
_OPENROUTER: Final[str] = "openrouter"


# Any: OpenRouter provider settings are arbitrary JSON.
def eval_openrouter_provider() -> dict[str, Any]:
    """A fresh copy of the OpenRouter `provider` routing every eval node uses."""
    return {
        "allow_fallbacks": True,
        "quantizations": list(EVAL_QUANTIZATIONS),
        "max_price": {"completion": EVAL_MAX_COMPLETION_PRICE},
        "require_parameters": True,
    }


# Any: provider kwargs vary in value type across SDKs.
def _routed_kwargs(model: str, provider_kwargs: Mapping[str, Any]) -> dict[str, Any]:
    """`provider_kwargs` with the eval routing on OpenRouter models and none elsewhere."""
    kwargs = {key: value for key, value in provider_kwargs.items() if key != "openrouter_provider"}
    provider, _ = parse_model_spec(model)
    if provider == _OPENROUTER:
        kwargs["openrouter_provider"] = eval_openrouter_provider()
    return kwargs


def route_eval_model(configuration: Configuration, *, model: str = EVAL_MODEL) -> Configuration:
    """Return `configuration` with every node on `model` and the eval OpenRouter routing.

    Other per-node settings (temperature, reasoning effort, token limits,
    structured output, streaming) are kept. Model fallbacks are removed. A
    non-OpenRouter `model` gets no `openrouter_provider` kwarg.
    """
    updates = {}
    for field_name in LLM_CONFIG_FIELD_NAMES:
        config = getattr(configuration, field_name)
        updates[field_name] = config.model_copy(
            update={
                "model": model,
                "provider_kwargs": _routed_kwargs(model, config.provider_kwargs),
                "fallback_models": (),
            }
        )
    return configuration.model_copy(update=updates)

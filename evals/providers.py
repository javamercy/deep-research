"""Provider pinning for eval runs (APPROACH §9): one model, one OpenRouter endpoint, no fallbacks.

Owner decision 2026-12-15: `deepseek/deepseek-v4.1-flash-1214` on the
`pareto-inference/fp8` endpoint, for evals and for the `src` defaults alike.
Before that, `:floor` sent each call to the cheapest endpoint, which for `1017`
was an fp4 one (Relace), so two runs of the same code could run different model
builds. Eval runs still apply this pin themselves, so a later change to the
`src` defaults cannot silently change what an experiment measures.

Routing per OpenRouter's Provider Routing docs ("Targeting Specific Provider
Endpoints"): an exact endpoint slug in `order` with `allow_fallbacks: false`
routes only there and fails otherwise. `:floor` is dropped: it bypasses that
routing and adds flex-tier endpoints. Changing the pin is a deliberate change
that shows in the experiment metadata, never a silent fallback.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Final

from delve_anything.configuration import LLM_CONFIG_FIELD_NAMES

if TYPE_CHECKING:
    from delve_anything.configuration import Configuration

EVAL_MODEL: Final[str] = "openrouter:deepseek/deepseek-v4.1-flash-1214"
EVAL_PROVIDER: Final[str] = "pareto-inference/fp8"


def pin_provider(
    configuration: Configuration,
    *,
    model: str = EVAL_MODEL,
    provider: str = EVAL_PROVIDER,
) -> Configuration:
    """Return `configuration` with every node on `model`, served only by `provider`.

    Other per-node settings (temperature, reasoning effort, token limits,
    structured output, streaming) are kept. Model fallbacks are removed.
    """
    updates = {}
    for field_name in LLM_CONFIG_FIELD_NAMES:
        config = getattr(configuration, field_name)
        provider_kwargs = {
            **config.provider_kwargs,
            "openrouter_provider": {
                "order": [provider],
                "allow_fallbacks": False,
                "require_parameters": True,
            },
        }
        updates[field_name] = config.model_copy(
            update={"model": model, "provider_kwargs": provider_kwargs, "fallback_models": ()}
        )
    return configuration.model_copy(update=updates)

"""Builders for `Configuration` values used by graph-level tests."""

from datetime import date
from typing import Any, Final

from delve_anything.configuration import Configuration, LLMModelConfig

_LLM_CONFIG_SUFFIX: Final = "_llm_config"
_FIXED_DATE: Final = date(2026, 1, 15)


# Any: overrides are heterogeneous `Configuration` fields, validated by Pydantic.
def build_configuration(**overrides: Any) -> Configuration:
    """Build a deterministic `Configuration` whose roles each use their own scripted model.

    The role `research_plan_llm_config` uses model ID `research_plan`, and so on.
    LLM attempts are limited to one; tests about retries override that explicitly.
    """
    role_configs = {
        field_name: LLMModelConfig(
            model=f"scripted:{field_name.removesuffix(_LLM_CONFIG_SUFFIX)}",
            max_retries=1,
        )
        for field_name in Configuration.model_fields
        if field_name.endswith(_LLM_CONFIG_SUFFIX)
    }
    return Configuration.model_validate(
        {"as_of": _FIXED_DATE, "max_structured_output_retries": 1, **role_configs, **overrides}
    )

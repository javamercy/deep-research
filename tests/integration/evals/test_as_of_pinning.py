"""`as_of` reaches every date-aware prompt, and the real clock reaches none.

Baseline: ROADMAP Phase 0, "`as_of` date pinning reaches every date-aware prompt".
Runs the whole graph on scripted models with a far-future `as_of`, so a prompt
that silently used today's date would show up.
"""

from __future__ import annotations

import pkgutil
from datetime import date
from typing import TYPE_CHECKING

import pytest
from evals.e2e.target import run_e2e_task
from tests.builders.configuration import build_configuration
from tests.integration.evals.test_e2e_target import _script_happy_path

from delve_anything import prompts
from delve_anything.configuration import format_prompt_date
from delve_anything.prompts import researcher, scoping, supervisor, writer

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence

    from tests.doubles.chat_model import ScriptedChatModels
    from tests.doubles.tavily import ScriptedTavilyClient

_PINNED = date(2031, 3, 1)
_PROMPT_MODULES = (scoping, supervisor, researcher, writer)


def _date_aware_templates() -> dict[str, str]:
    """Every prompt template in `delve_anything.prompts` that takes `{date}`."""
    found = {
        f"{module.__name__.rsplit('.', 1)[-1]}.{name}": value
        for module in _PROMPT_MODULES
        for name, value in vars(module).items()
        if name.isupper() and isinstance(value, str) and "{date}" in value
    }
    assert found, "no date-aware prompt templates found"
    return found


def _rendered_marker(template: str, prompt_date: str) -> str:
    """The text just before the first `{date}`, followed by the rendered date."""
    lead = template.split("{date}", 1)[0]
    return lead[-40:] + prompt_date


def test_every_prompt_module_is_scanned() -> None:
    package_modules = {info.name for info in pkgutil.iter_modules(prompts.__path__)}
    scanned = {module.__name__.rsplit(".", 1)[-1] for module in _PROMPT_MODULES}
    assert package_modules == scanned


async def test_pinned_as_of_reaches_every_date_aware_prompt_and_today_reaches_none(
    *,
    chat_models: ScriptedChatModels,
    tavily_client: ScriptedTavilyClient,
) -> None:
    _script_happy_path(chat_models, tavily_client)

    async def answer(question: str, previous: Sequence[Mapping[str, str]]) -> str:
        return "Japan."

    run = await run_e2e_task(
        "Compare the train routes.",
        configuration=build_configuration(max_researcher_tool_calls=1, as_of=_PINNED),
        search_cache=None,
        answer_clarification=answer,
    )
    assert run.error is None
    assert run.as_of == _PINNED.isoformat()

    prompt_texts = [
        message.text for prompt in chat_models.all_received_prompts() for message in prompt
    ]
    everything = "\n".join(prompt_texts)
    pinned_date = format_prompt_date(_PINNED)

    unreached = [
        name
        for name, template in _date_aware_templates().items()
        if _rendered_marker(template, pinned_date) not in everything
    ]
    assert unreached == [], f"date-aware prompts not rendered with as_of: {unreached}"

    today = date.today()
    assert format_prompt_date(today) not in everything
    assert today.isoformat() not in everything


async def test_e2e_target_refuses_a_configuration_without_explicit_as_of(
    *,
    chat_models: ScriptedChatModels,
    tavily_client: ScriptedTavilyClient,
) -> None:
    configuration = build_configuration(max_researcher_tool_calls=1)
    unpinned = configuration.model_copy()
    unpinned.__pydantic_fields_set__.discard("as_of")

    with pytest.raises(ValueError, match="as_of"):
        await run_e2e_task("Compare the train routes.", configuration=unpinned, search_cache=None)

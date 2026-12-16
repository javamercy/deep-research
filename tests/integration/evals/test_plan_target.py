"""The plan target runs the real create_plan node on frozen inputs.

Spec: create_plan node loop (owner 2026-12-16): inputs are exactly what the node
reads (`research_brief`, `landscape_context`) plus `as_of`; outputs carry the plan,
the agent cost and an `error` when the node fails cleanly.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import httpx
import openai
from evals.failures import extract_run_error
from evals.plan.target import make_plan_target
from tests.builders.configuration import build_configuration
from tests.doubles.chat_model import build_tool_response

from delve_anything.schemas.research_plan import ResearchPlan, ResearchTask

if TYPE_CHECKING:
    from langchain_core.messages import AIMessage
    from tests.doubles.chat_model import ScriptedChatModels

_PLAN = ResearchPlan(
    tasks=[
        ResearchTask(
            id="gpai_obligations",
            objective="Identify the GPAI obligations that apply from August 2025.",
            success_criteria="Each obligation is cited with its article and date.",
            depends_on=[],
        )
    ]
)
_INPUTS = {
    "research_brief": "I want to know which GPAI obligations started in August 2025.",
    "landscape_context": "<landscape_context><result><title>T</title></result></landscape_context>",
    "as_of": "2026-12-16",
}


def _with_cost(message: AIMessage, cost: float) -> AIMessage:
    return message.model_copy(
        update={
            "usage_metadata": {"input_tokens": 700, "output_tokens": 300, "total_tokens": 1000},
            "response_metadata": {"model_name": "scripted", "cost": cost},
        }
    )


async def test_target_returns_the_plan_and_its_cost(chat_models: ScriptedChatModels) -> None:
    model = chat_models.script("research_plan", _with_cost(build_tool_response(_PLAN), 0.0022))
    target = make_plan_target(build_configuration())

    outputs = await target(dict(_INPUTS))

    assert outputs["research_plan"] == _PLAN.model_dump(mode="json")
    assert outputs["total_cost_usd"] == 0.0022
    assert outputs["usage"]["calls"] == 1
    assert outputs["usage"]["input_tokens"] == 700
    assert "error" not in outputs
    assert extract_run_error(outputs=outputs) is None
    [prompt] = model.received_prompts
    assert "Wed Dec 16, 2026" in prompt[0].content
    assert _INPUTS["research_brief"] in prompt[1].content
    assert prompt[2].content == _INPUTS["landscape_context"]


async def test_missing_landscape_sends_no_second_message(chat_models: ScriptedChatModels) -> None:
    model = chat_models.script("research_plan", _with_cost(build_tool_response(_PLAN), 0.001))
    inputs = {key: value for key, value in _INPUTS.items() if key != "landscape_context"}

    await make_plan_target(build_configuration())(inputs)

    assert len(model.received_prompts[0]) == 2


async def test_failed_node_becomes_an_error_output(chat_models: ScriptedChatModels) -> None:
    server_error = openai.InternalServerError(
        "Upstream unavailable",
        response=httpx.Response(503, request=httpx.Request("POST", "https://example.org")),
        body=None,
    )
    chat_models.script("research_plan", server_error)

    outputs = await make_plan_target(build_configuration())(dict(_INPUTS))

    assert outputs["research_plan"] is None
    error = extract_run_error(outputs=outputs)
    assert error is not None
    assert error["type"].startswith("RunFailed")

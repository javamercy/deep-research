"""Simulated user responder for interactive scoping clarification evaluations."""

from __future__ import annotations

from typing import TYPE_CHECKING

from langchain_core.messages import HumanMessage, SystemMessage

from delve_anything.models import init_structured_model
from evals.scoping.prompts import SIMULATED_USER_SYSTEM_PROMPT, SIMULATED_USER_USER_PROMPT
from evals.scoping.schemas import SimulatedUserReply

if TYPE_CHECKING:
    from delve_anything.configuration import LLMModelConfig


async def answer_clarification(
    *,
    original_question: str,
    clarification_question: str,
    user_persona: str,
    llm_config: LLMModelConfig,
    max_concurrent_llm_calls: int,
) -> str:
    """Generate a concise persona-grounded reply to a clarification interrupt."""
    model = init_structured_model(
        llm_config,
        output_schema=SimulatedUserReply,
        max_concurrent_llm_calls=max_concurrent_llm_calls,
    )
    messages = [
        SystemMessage(content=SIMULATED_USER_SYSTEM_PROMPT),
        HumanMessage(
            content=SIMULATED_USER_USER_PROMPT.format(
                original_question=original_question,
                user_persona=user_persona,
                clarification_question=clarification_question,
            )
        ),
    ]
    reply = await model.ainvoke(messages)
    return reply.answer

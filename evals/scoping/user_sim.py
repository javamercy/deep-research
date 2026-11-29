from langchain_core.messages import HumanMessage, SystemMessage

from deep_research.configuration import LLMModelConfig
from deep_research.openrouter import init_openrouter_structured_model
from evals.config import SIMULATED_USER_LLM_CONFIG
from evals.scoping.prompts import SIMULATED_USER_SYSTEM_PROMPT, SIMULATED_USER_USER_PROMPT
from evals.scoping.schemas import SimulatedUserReply


async def answer_clarification(
    *,
    original_question: str,
    clarification_question: str,
    user_persona: str,
    llm_config: LLMModelConfig = SIMULATED_USER_LLM_CONFIG,
    max_retries: int = 3,
) -> str:
    """Generate a concise persona-grounded reply to a clarification interrupt."""
    model = init_openrouter_structured_model(
        llm_config,
        output_schema=SimulatedUserReply,
        max_retries=max_retries,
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

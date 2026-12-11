from langchain_core.messages import HumanMessage, SystemMessage

from deep_research.models import init_structured_model
from evals.configuration import EvalConfiguration
from evals.scoping.prompts import SIMULATED_USER_SYSTEM_PROMPT, SIMULATED_USER_USER_PROMPT
from evals.scoping.schemas import SimulatedUserReply


async def answer_clarification(
    *,
    original_question: str,
    clarification_question: str,
    user_persona: str,
    eval_config: EvalConfiguration,
) -> str:
    """Generate a concise persona-grounded reply to a clarification interrupt."""
    model = init_structured_model(
        eval_config.simulated_user_llm_config,
        output_schema=SimulatedUserReply,
        max_concurrent_llm_calls=eval_config.max_concurrent_llm_calls,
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

"""Evaluation target callables for scoping nodes and end-to-end scoping runs."""

from __future__ import annotations

import time
from collections.abc import Mapping
from typing import TYPE_CHECKING, Any, Final

from langchain_core.callbacks import get_usage_metadata_callback
from langchain_core.messages import HumanMessage, convert_to_messages
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.types import Command, Interrupt
from pydantic import BaseModel

from delve_anything.configuration import Configuration, LLMModelConfig
from delve_anything.schemas.scoping import ClarificationAnswer
from delve_anything.workflows.scoping import build_scoping_graph
from evals.configuration import EvalConfiguration, create_eval_config
from evals.scoping.simulated_user import answer_clarification
from evals.targets import add_usage_metadata, invoke_graph_node

if TYPE_CHECKING:
    from datetime import date

    from langchain_core.messages.ai import UsageMetadata

    from evals.types import EvalPayload, TargetFunc

_INTERRUPT_KEY: Final[str] = "__interrupt__"
_ASK_CLARIFICATION_NODE: Final[str] = "ask_clarification"
_ASSESS_CLARIFICATION_NODE: Final[str] = "assess_clarification"
_WRITE_RESEARCH_BRIEF_NODE: Final[str] = "write_research_brief"
_CREATE_RECON_QUERIES_NODE: Final[str] = "create_recon_queries"
_CREATE_PLAN_NODE: Final[str] = "create_plan"
_DURATION_DECIMALS: Final[int] = 2


# Any: LangGraph state snapshots carry heterogeneous per-channel values.
def _serialize_scoping_snapshot(values: Mapping[str, Any]) -> EvalPayload:
    plan = values.get("research_plan")
    serialized_plan = plan.model_dump() if isinstance(plan, BaseModel) else plan
    serialized_messages = [
        {"role": message.type, "content": message.content} for message in values.get("messages", [])
    ]
    return {
        "messages": serialized_messages,
        "research_brief": values.get("research_brief"),
        "target_language": values.get("target_language"),
        "recon_queries": values.get("recon_queries"),
        "landscape_context": values.get("landscape_context"),
        "research_plan": serialized_plan,
    }


def _extract_node_update(output: object) -> EvalPayload:
    """Extract the state update mapping from a direct node invocation or `Command`."""
    update = output.update if isinstance(output, Command) else output
    if isinstance(update, Mapping):
        return dict(update)
    raise TypeError(f"Expected mapping or Command with dict update, got {type(output).__name__}.")


# Any: LangGraph `Command` generic parameter varies across routing branches.
def _extract_clarification_outputs(command: Command[Any]) -> tuple[bool, object, str, str]:
    goto = command.goto
    update = command.update if isinstance(command.update, dict) else {}
    needs_clarification = goto == _ASK_CLARIFICATION_NODE
    question = str(update.get("clarification_question") or "") if needs_clarification else ""

    verification = ""
    if not needs_clarification:
        raw_messages = update.get("messages")
        if isinstance(raw_messages, list) and raw_messages:
            content = getattr(raw_messages[-1], "content", "")
            verification = content if isinstance(content, str) else str(content)

    return needs_clarification, goto, question, verification


def build_scoping_e2e_target(
    *,
    simulated_user_llm_config: LLMModelConfig,
    max_concurrent_llm_calls: int,
    max_clarification_turns: int,
) -> TargetFunc:
    """Build an end-to-end scoping target with a simulated clarification responder."""

    async def run_scoping_e2e_target(inputs: EvalPayload) -> EvalPayload:
        """Run `scoping_graph` end-to-end with a simulated user on interrupts.

        Tracks agent-only LLM `usage` across scoping turns (excluding simulated
        user calls).
        """
        question: str = inputs["question"]
        user_persona: str = inputs["user_persona"]
        as_of: date | None = inputs.get("as_of")

        scoping_graph = build_scoping_graph(checkpointer=InMemorySaver())
        config = create_eval_config()
        configuration = Configuration(as_of=as_of)

        clarification_questions: list[str] = []
        clarification_answers: list[str] = []
        agent_usage: dict[str, UsageMetadata] = {}

        start_seconds = time.perf_counter()
        with get_usage_metadata_callback() as turn_usage:
            graph_output: EvalPayload = await scoping_graph.ainvoke(
                {"messages": [HumanMessage(content=question)]},
                config=config,
                context=configuration,
            )
        agent_usage = add_usage_metadata(agent_usage, turn_usage.usage_metadata)

        while (
            _INTERRUPT_KEY in graph_output
            and len(clarification_questions) < max_clarification_turns
        ):
            interrupt: Interrupt = graph_output[_INTERRUPT_KEY][0]
            clarification_question: str = interrupt.value["question"]
            clarification_questions.append(clarification_question)

            clarification_answer = await answer_clarification(
                original_question=question,
                clarification_question=clarification_question,
                user_persona=user_persona,
                llm_config=simulated_user_llm_config,
                max_concurrent_llm_calls=max_concurrent_llm_calls,
            )
            clarification_answers.append(clarification_answer)

            with get_usage_metadata_callback() as turn_usage:
                graph_output = await scoping_graph.ainvoke(
                    Command(resume=ClarificationAnswer(answer=clarification_answer)),
                    config=config,
                    context=configuration,
                )
            agent_usage = add_usage_metadata(agent_usage, turn_usage.usage_metadata)

        duration_seconds = round(time.perf_counter() - start_seconds, _DURATION_DECIMALS)
        has_hit_clarification_limit = _INTERRUPT_KEY in graph_output

        snapshot = await scoping_graph.aget_state(config)
        return {
            "clarification_turns": len(clarification_questions),
            "clarification_questions": clarification_questions,
            "clarification_answers": clarification_answers,
            "hit_clarification_limit": has_hit_clarification_limit,
            **_serialize_scoping_snapshot(snapshot.values),
            "usage": agent_usage,
            "duration": duration_seconds,
        }

    return run_scoping_e2e_target


async def run_scoping_e2e(inputs: EvalPayload) -> EvalPayload:
    """Run `scoping_graph` end-to-end using default `EvalConfiguration` settings."""
    eval_configuration = EvalConfiguration()
    target = build_scoping_e2e_target(
        simulated_user_llm_config=eval_configuration.simulated_user_llm_config,
        max_concurrent_llm_calls=eval_configuration.max_concurrent_llm_calls,
        max_clarification_turns=eval_configuration.max_clarification_turns,
    )
    return await target(inputs)


async def run_write_research_brief(inputs: EvalPayload) -> EvalPayload:
    """Turn example messages into a brief using the example's optional `as_of` date.

    Returns the generated brief, target language, model usage, and elapsed seconds.
    """
    scoping_graph = build_scoping_graph(checkpointer=InMemorySaver())
    invocation = await invoke_graph_node(
        scoping_graph.nodes[_WRITE_RESEARCH_BRIEF_NODE],
        {"messages": convert_to_messages(inputs["messages"])},
        as_of=inputs.get("as_of"),
    )
    output = _extract_node_update(invocation.output)
    return {
        "research_brief": output["research_brief"],
        "target_language": output["target_language"],
        "usage": invocation.usage,
        "duration": invocation.duration_seconds,
    }


async def run_create_plan(inputs: EvalPayload) -> EvalPayload:
    """Generate a plan from a frozen brief and optional landscape context.

    Passes `inputs["research_brief"]`, optional `inputs["landscape_context"]`
    (defaulting to `""`), and optional `inputs["as_of"]` into `create_plan`.
    Returns the JSON-serialized `research_plan`, model usage, and elapsed seconds.
    """
    scoping_graph = build_scoping_graph(checkpointer=InMemorySaver())
    invocation = await invoke_graph_node(
        scoping_graph.nodes[_CREATE_PLAN_NODE],
        {
            "research_brief": inputs["research_brief"],
            "landscape_context": inputs.get("landscape_context") or "",
        },
        as_of=inputs.get("as_of"),
    )
    output = _extract_node_update(invocation.output)
    return {
        "research_plan": output["research_plan"].model_dump(mode="json"),
        "usage": invocation.usage,
        "duration": invocation.duration_seconds,
    }


async def run_create_recon_queries(inputs: EvalPayload) -> EvalPayload:
    """Generate 0 to 3 pre-planning recon queries from a frozen research brief.

    Passes `inputs["research_brief"]` and optional `inputs["as_of"]` into
    `create_recon_queries`. Returns `recon_queries`, model usage, and elapsed
    seconds.
    """
    scoping_graph = build_scoping_graph(checkpointer=InMemorySaver())
    invocation = await invoke_graph_node(
        scoping_graph.nodes[_CREATE_RECON_QUERIES_NODE],
        {"research_brief": inputs["research_brief"]},
        as_of=inputs.get("as_of"),
    )
    output = _extract_node_update(invocation.output)
    return {
        "recon_queries": output["recon_queries"],
        "usage": invocation.usage,
        "duration": invocation.duration_seconds,
    }


async def run_assess_clarification(inputs: EvalPayload) -> EvalPayload:
    """Assess whether conversation messages require clarification or can proceed.

    Converts `inputs["messages"]`, forwards optional `inputs["as_of"]`, and
    forces `allow_clarification=True` into `assess_clarification`. Returns the
    routing decision (`need_clarification`, `goto`), active text (`question` or
    `verification`), model usage, and elapsed seconds.
    """
    scoping_graph = build_scoping_graph(checkpointer=InMemorySaver())
    invocation = await invoke_graph_node(
        scoping_graph.nodes[_ASSESS_CLARIFICATION_NODE],
        {"messages": convert_to_messages(inputs["messages"])},
        as_of=inputs.get("as_of"),
        allow_clarification=True,
    )
    needs_clarification, goto, question, verification = _extract_clarification_outputs(
        invocation.output
    )
    return {
        "need_clarification": needs_clarification,
        "goto": goto,
        "question": question,
        "verification": verification,
        "usage": invocation.usage,
        "duration": invocation.duration_seconds,
    }

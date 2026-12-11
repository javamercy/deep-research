import time
from typing import TYPE_CHECKING, Any

from langchain_core.callbacks import get_usage_metadata_callback
from langchain_core.messages import HumanMessage, convert_to_messages
from langchain_core.messages.ai import UsageMetadata, add_usage
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.types import Command, Interrupt
from pydantic import BaseModel

from deep_research.configuration import Configuration
from deep_research.schemas.scoping import ClarificationAnswer
from deep_research.workflows.scoping import build_scoping_graph
from evals.configuration import EvalConfiguration, create_eval_config, create_eval_runtime
from evals.scoping.user_sim import answer_clarification
from evals.types import TargetFunc

if TYPE_CHECKING:
    from datetime import date


def _merge_usage_metadata(
    target: dict[str, UsageMetadata],
    delta: dict[str, UsageMetadata],
) -> None:
    """Merge per-model `UsageMetadata` counts from `delta` into `target` in place."""
    for model_name, model_usage in delta.items():
        target[model_name] = add_usage(target.get(model_name), model_usage)


def make_run_scoping_e2e(eval_configuration: EvalConfiguration) -> TargetFunc:
    """Build an end-to-end scoping target bound to `eval_configuration`."""

    async def run_scoping_e2e(inputs: dict[str, Any]) -> dict[str, Any]:
        """Run scoping_graph end-to-end with a simulated user on interrupts.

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

        start = time.perf_counter()
        with get_usage_metadata_callback() as turn_usage:
            result: dict[str, Any] = await scoping_graph.ainvoke(
                {"messages": [HumanMessage(content=question)]},
                config=config,
                context=configuration,
            )
        _merge_usage_metadata(agent_usage, turn_usage.usage_metadata)

        while (
            "__interrupt__" in result
            and len(clarification_questions) < eval_configuration.max_clarification_turns
        ):
            interrupt: Interrupt = result["__interrupt__"][0]
            clarification_question: str = interrupt.value["question"]
            clarification_questions.append(clarification_question)

            clarification_answer = await answer_clarification(
                original_question=question,
                clarification_question=clarification_question,
                user_persona=user_persona,
                eval_config=eval_configuration,
            )
            clarification_answers.append(clarification_answer)

            with get_usage_metadata_callback() as turn_usage:
                result = await scoping_graph.ainvoke(
                    Command(resume=ClarificationAnswer(answer=clarification_answer)),
                    config=config,
                    context=configuration,
                )
            _merge_usage_metadata(agent_usage, turn_usage.usage_metadata)

        duration = round(time.perf_counter() - start, 2)
        hit_clarification_limit = "__interrupt__" in result

        snapshot = await scoping_graph.aget_state(config)
        values: dict[str, Any] = snapshot.values
        plan = values.get("research_plan")
        serialized_plan = plan.model_dump() if isinstance(plan, BaseModel) else plan
        serialized_messages = [
            {"role": message.type, "content": message.content}
            for message in values.get("messages", [])
        ]

        return {
            "clarification_turns": len(clarification_questions),
            "clarification_questions": clarification_questions,
            "clarification_answers": clarification_answers,
            "hit_clarification_limit": hit_clarification_limit,
            "messages": serialized_messages,
            "research_brief": values.get("research_brief"),
            "target_language": values.get("target_language"),
            "recon_queries": values.get("recon_queries"),
            "landscape_context": values.get("landscape_context"),
            "research_plan": serialized_plan,
            "usage": dict(agent_usage),
            "duration": duration,
        }

    return run_scoping_e2e


run_scoping_e2e: TargetFunc = make_run_scoping_e2e(EvalConfiguration())


async def run_write_research_brief(inputs: dict[str, Any]) -> dict[str, Any]:
    """Turn example messages into a brief using the example's optional as-of date.

    Returns the generated brief, target language, model usage, and elapsed seconds.
    """
    messages = convert_to_messages(inputs["messages"])
    as_of: date | None = inputs.get("as_of")

    scoping_graph = build_scoping_graph(checkpointer=InMemorySaver())
    start = time.perf_counter()

    with get_usage_metadata_callback() as usage:
        result: dict[str, Any] = await scoping_graph.nodes["write_research_brief"].ainvoke(
            {"messages": messages},
            config=create_eval_config(),
            runtime=create_eval_runtime(as_of=as_of),
        )

        duration = round(time.perf_counter() - start, 2)

        return {
            "research_brief": result["research_brief"],
            "target_language": result["target_language"],
            "usage": dict(usage.usage_metadata),
            "duration": duration,
        }


async def run_create_plan(inputs: dict[str, Any]) -> dict[str, Any]:
    """Generate a plan from a frozen brief and optional landscape context.

    Passes `inputs["research_brief"]`, optional `inputs["landscape_context"]`
    (defaulting to `""`), and optional `inputs["as_of"]` into the `create_plan`
    node. Returns the JSON-serialized `research_plan`, model usage, and elapsed
    seconds.
    """
    as_of: date | None = inputs.get("as_of")

    scoping_graph = build_scoping_graph(checkpointer=InMemorySaver())
    start = time.perf_counter()

    with get_usage_metadata_callback() as usage:
        result: dict[str, Any] = await scoping_graph.nodes["create_plan"].ainvoke(
            {
                "research_brief": inputs["research_brief"],
                "landscape_context": inputs.get("landscape_context") or "",
            },
            config=create_eval_config(),
            runtime=create_eval_runtime(as_of=as_of),
        )

        duration = round(time.perf_counter() - start, 2)

        return {
            "research_plan": result["research_plan"].model_dump(mode="json"),
            "usage": dict(usage.usage_metadata),
            "duration": duration,
        }


async def run_create_recon_queries(inputs: dict[str, Any]) -> dict[str, Any]:
    """Generate 0 to 3 pre-planning recon queries from a frozen research brief.

    Passes `inputs["research_brief"]` and optional `inputs["as_of"]` into the
    `create_recon_queries` node. Returns `recon_queries`, model usage, and
    elapsed seconds.
    """
    as_of: date | None = inputs.get("as_of")

    scoping_graph = build_scoping_graph(checkpointer=InMemorySaver())
    start = time.perf_counter()

    with get_usage_metadata_callback() as usage:
        result: dict[str, Any] = await scoping_graph.nodes["create_recon_queries"].ainvoke(
            {"research_brief": inputs["research_brief"]},
            config=create_eval_config(),
            runtime=create_eval_runtime(as_of=as_of),
        )

        duration = round(time.perf_counter() - start, 2)

        return {
            "recon_queries": result["recon_queries"],
            "usage": dict(usage.usage_metadata),
            "duration": duration,
        }


async def run_assess_clarification(inputs: dict[str, Any]) -> dict[str, Any]:
    """Assess whether conversation messages require user clarification or can proceed.

    Converts `inputs["messages"]`, forwards optional `inputs["as_of"]`, and
    forces `allow_clarification=True` into the `assess_clarification` node.
    Returns the routing decision (`need_clarification`, `goto`), active text
    (`question` or `verification`), model usage, and elapsed seconds.
    """
    messages = convert_to_messages(inputs["messages"])
    as_of: date | None = inputs.get("as_of")

    scoping_graph = build_scoping_graph(checkpointer=InMemorySaver())
    start = time.perf_counter()

    with get_usage_metadata_callback() as usage:
        result: Command[Any] = await scoping_graph.nodes["assess_clarification"].ainvoke(
            {"messages": messages},
            config=create_eval_config(),
            runtime=create_eval_runtime(as_of=as_of, allow_clarification=True),
        )

        duration = round(time.perf_counter() - start, 2)
        goto = result.goto
        update = result.update if isinstance(result.update, dict) else {}
        need_clarification = goto == "ask_clarification"
        question = str(update.get("clarification_question") or "") if need_clarification else ""

        verification = ""
        if not need_clarification:
            raw_messages = update.get("messages")
            if isinstance(raw_messages, list) and raw_messages:
                content = getattr(raw_messages[-1], "content", "")
                verification = content if isinstance(content, str) else str(content)

        return {
            "need_clarification": need_clarification,
            "goto": goto,
            "question": question,
            "verification": verification,
            "usage": dict(usage.usage_metadata),
            "duration": duration,
        }

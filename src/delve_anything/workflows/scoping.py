"""Scoping workflow for request clarification, research brief synthesis, and planning."""

import asyncio
import logging
from collections.abc import Sequence
from typing import Final, Literal, TypedDict

from langchain_core.language_models import LanguageModelInput
from langchain_core.messages import (
    AIMessage,
    BaseMessage,
    HumanMessage,
    SystemMessage,
    get_buffer_string,
)
from langchain_core.runnables import Runnable, RunnableConfig
from langgraph.constants import START
from langgraph.errors import GraphBubbleUp
from langgraph.graph import StateGraph
from langgraph.graph.state import CompiledStateGraph
from langgraph.runtime import Runtime
from langgraph.types import Checkpointer, Command, interrupt

from delve_anything.configuration import Configuration, LLMModelConfig, get_session_id
from delve_anything.formatting import landscape_context_to_xml
from delve_anything.models import init_structured_model
from delve_anything.prompts.scoping import (
    ASSESS_CLARIFICATION_SYSTEM_PROMPT,
    ASSESS_CLARIFICATION_USER_PROMPT,
    CREATE_PLAN_SYSTEM_PROMPT,
    CREATE_PLAN_USER_PROMPT,
    CREATE_RECON_QUERIES_SYSTEM_PROMPT,
    CREATE_RECON_QUERIES_USER_PROMPT,
    WRITE_RESEARCH_BRIEF_SYSTEM_PROMPT,
    WRITE_RESEARCH_BRIEF_USER_PROMPT,
)
from delve_anything.recovery import (
    classify_error,
    collect_recovery_events,
    emit_lifecycle_event,
    emit_progress_event,
    emit_recovery_event,
)
from delve_anything.schemas.base import BaseAppModel
from delve_anything.schemas.recovery import RecoveryEvent, RecoveryStage, RunStatus
from delve_anything.schemas.research_plan import ResearchPlan
from delve_anything.schemas.scoping import (
    ClarificationAnswer,
    ClarificationDecision,
    ReconQueries,
    ResearchQuestion,
)
from delve_anything.search.tavily import (
    TavilySearchDepth,
    TavilyTopic,
    search_tavily_multiple,
)
from delve_anything.state.scoping import ScopingInputState, ScopingOutputState, ScopingState

logger: logging.Logger = logging.getLogger(__name__)

_SCOPING_STAGE: Final[RecoveryStage] = "scoping"
_SCOPING_PROPAGATE_CLASSES: Final[frozenset[str]] = frozenset({"control", "contract", "internal"})
_CLARIFICATION_INTERRUPT_TYPE: Final[str] = "clarification"
_RECON_MAX_RESULTS_PER_QUERY: Final[int] = 3
_RECON_SEARCH_TOPIC: Final[TavilyTopic] = "general"
_RECON_SEARCH_DEPTH: Final[TavilySearchDepth] = "advanced"

# Pyrefly does not recognize TypedDict schemas as satisfying LangGraph's StateLike bound.
# pyrefly: ignore [bad-specialization]
type _ScopingGraph = CompiledStateGraph[
    ScopingState,
    Configuration,
    ScopingInputState,
    ScopingOutputState,
]


class _ScopingFailureUpdate(TypedDict):
    """Terminal state update written when a mandatory scoping step fails operationally."""

    run_status: RunStatus
    recovery_events: list[RecoveryEvent]


def _build_structured_model[OutputT: BaseAppModel](
    llm_config: LLMModelConfig,
    *,
    output_schema: type[OutputT],
    max_structured_output_retries: int,
    max_concurrent_llm_calls: int,
    circuit_breaker_failure_threshold: int,
    session_id: str,
    node: str,
) -> Runnable[LanguageModelInput, OutputT]:
    """Initialize a structured-output model with scoping resilience and concurrency settings."""
    return init_structured_model(
        llm_config,
        output_schema=output_schema,
        max_retries=max_structured_output_retries,
        session_id=session_id,
        max_concurrent_llm_calls=max_concurrent_llm_calls,
        circuit_breaker_failure_threshold=circuit_breaker_failure_threshold,
        recovery_context=(_SCOPING_STAGE, node),
    )


def _attach_recovery_events(
    update: dict[str, object],
    collected_events: Sequence[RecoveryEvent],
) -> dict[str, object]:
    """Return `update` with `recovery_events` attached when any events were collected."""
    if not collected_events:
        return update
    return {**update, "recovery_events": list(collected_events)}


def _build_scoping_failure_update(
    exc: Exception,
    *,
    node: str,
    session_id: str,
    collected_events: Sequence[RecoveryEvent],
) -> _ScopingFailureUpdate:
    """Classify a scoping error, re-raising non-operational classes or building a failure update.

    Re-raises Class 1 (`control`), Class 2A (`contract`), and Class 4 (`internal`)
    errors untouched. For exhausted operational failures (Class 2B, 3A, 3B), logs
    the exception, emits a sanitized fatal `RecoveryEvent`, and returns the
    terminal `run_status="failed"` update payload.
    """
    classified = classify_error(exc)
    if classified.error_class in _SCOPING_PROPAGATE_CLASSES:
        raise exc

    logger.error(
        "Scoping node %s failed (session_id=%s, category=%s): %s",
        node,
        session_id,
        classified.category,
        classified.sanitized_message,
        exc_info=exc,
    )
    fatal_event = emit_recovery_event(
        RecoveryEvent(
            stage=_SCOPING_STAGE,
            node=node,
            severity="error",
            impact="fatal",
            error_category=classified.category,
            action_taken="aborted_run",
            message=f"Scoping failed in {node} ({classified.category}).",
        )
    )
    events = (
        list(collected_events)
        if any(event.id == fatal_event.id for event in collected_events)
        else [*collected_events, fatal_event]
    )
    return {
        "run_status": "failed",
        "recovery_events": events,
    }


async def assess_clarification(
    state: ScopingState,
    config: RunnableConfig,
    runtime: Runtime[Configuration],
) -> Command[Literal["ask_clarification", "write_research_brief", "__end__"]]:
    """Assess whether the user request needs clarification before research begins.

    Reads `messages` from state and resolves runtime settings (`allow_clarification`,
    `clarification_llm_config`, `max_structured_output_retries`) plus
    `configurable.thread_id` for session tracking. When `allow_clarification` is false,
    skips the model call and routes directly to `write_research_brief`. Because `messages`
    uses the `add_messages` reducer, the verification acknowledgement is returned as a
    single-item list to append to the conversation. Operational failures route cleanly
    to `"__end__"` with `run_status="failed"`, while control, contract, and internal
    errors propagate immediately.

    Returns:
        A `Command` routing to `ask_clarification` with `clarification_question` set,
        to `write_research_brief` with an appended verification `AIMessage` (or no update
        when clarification is disabled), or to `"__end__"` on exhausted operational error.
    """
    configuration = Configuration.from_runtime(runtime, config)
    session_id = get_session_id(config)

    if not configuration.allow_clarification:
        return Command(goto="write_research_brief")

    emit_progress_event(
        stage=_SCOPING_STAGE,
        node="assess_clarification",
        message="Checking if clarification is needed...",
    )
    messages = [
        SystemMessage(
            content=ASSESS_CLARIFICATION_SYSTEM_PROMPT.format(date=configuration.today_str)
        ),
        HumanMessage(
            content=ASSESS_CLARIFICATION_USER_PROMPT.format(
                messages=get_buffer_string(messages=state["messages"])
            )
        ),
    ]

    with collect_recovery_events() as collected_events:
        try:
            model = _build_structured_model(
                configuration.clarification_llm_config,
                output_schema=ClarificationDecision,
                max_structured_output_retries=configuration.max_structured_output_retries,
                max_concurrent_llm_calls=configuration.max_concurrent_llm_calls,
                circuit_breaker_failure_threshold=configuration.circuit_breaker_failure_threshold,
                session_id=session_id,
                node="assess_clarification",
            )
            decision = await model.ainvoke(messages, config=config)
        except (GraphBubbleUp, asyncio.CancelledError):
            raise
        except Exception as exc:
            return Command(
                goto="__end__",
                update=_build_scoping_failure_update(
                    exc,
                    node="assess_clarification",
                    session_id=session_id,
                    collected_events=collected_events,
                ),
            )

    if decision.need_clarification:
        return Command(
            goto="ask_clarification",
            update=_attach_recovery_events(
                {"clarification_question": decision.question},
                collected_events,
            ),
        )

    return Command(
        goto="write_research_brief",
        update=_attach_recovery_events(
            {"messages": [AIMessage(content=decision.verification)]},
            collected_events,
        ),
    )


def ask_clarification(state: ScopingState) -> dict[str, list[BaseMessage]]:
    """Interrupt execution to collect the user's answer to a clarification question.

    Reads `clarification_question` from state and suspends the graph with payload
    `{"type": "clarification", "question": ...}` and `response_schema=ClarificationAnswer`.
    Requires a `checkpointer` at runtime and expects to be resumed with a
    `ClarificationAnswer` payload (`answer`). Because `messages` uses the `add_messages`
    reducer, only the new question `AIMessage` and answer `HumanMessage` are returned.

    Returns:
        A partial state update appending the question and user answer to `messages`.
    """
    question = state["clarification_question"]
    clarification = interrupt(
        {
            "type": _CLARIFICATION_INTERRUPT_TYPE,
            "question": question,
        },
        response_schema=ClarificationAnswer,
    )

    return {
        "messages": [
            AIMessage(content=question),
            HumanMessage(content=clarification.answer),
        ],
    }


async def write_research_brief(
    state: ScopingState,
    config: RunnableConfig,
    runtime: Runtime[Configuration],
) -> Command[Literal["create_recon_queries", "__end__"]]:
    """Synthesize the conversation history into a structured research brief.

    Reads `messages` from state and invokes `research_brief_llm_config` (retried up to
    `max_structured_output_retries`) with `ResearchQuestion` structured output.
    Requires `configurable.thread_id` for session tracking. Exhausted operational
    failures abort scoping cleanly (`run_status="failed"`).

    Returns:
        A `Command` routing to `create_recon_queries` with `research_brief` and
        `target_language` set, or to `"__end__"` on exhausted operational error.
    """
    configuration = Configuration.from_runtime(runtime, config)
    session_id = get_session_id(config)
    emit_progress_event(
        stage=_SCOPING_STAGE,
        node="write_research_brief",
        message="Writing research brief...",
    )
    messages = [
        SystemMessage(
            content=WRITE_RESEARCH_BRIEF_SYSTEM_PROMPT.format(date=configuration.today_str)
        ),
        HumanMessage(
            content=WRITE_RESEARCH_BRIEF_USER_PROMPT.format(
                messages=get_buffer_string(state["messages"])
            )
        ),
    ]

    with collect_recovery_events() as collected_events:
        try:
            model = _build_structured_model(
                configuration.research_brief_llm_config,
                output_schema=ResearchQuestion,
                max_structured_output_retries=configuration.max_structured_output_retries,
                max_concurrent_llm_calls=configuration.max_concurrent_llm_calls,
                circuit_breaker_failure_threshold=configuration.circuit_breaker_failure_threshold,
                session_id=session_id,
                node="write_research_brief",
            )
            research_question = await model.ainvoke(messages, config=config)
        except (GraphBubbleUp, asyncio.CancelledError):
            raise
        except Exception as exc:
            return Command(
                goto="__end__",
                update=_build_scoping_failure_update(
                    exc,
                    node="write_research_brief",
                    session_id=session_id,
                    collected_events=collected_events,
                ),
            )

    return Command(
        goto="create_recon_queries",
        update=_attach_recovery_events(
            {
                "research_brief": research_question.research_brief,
                "target_language": research_question.target_language,
            },
            collected_events,
        ),
    )


async def create_recon_queries(
    state: ScopingState,
    config: RunnableConfig,
    runtime: Runtime[Configuration],
) -> Command[Literal["run_recon_search", "__end__"]]:
    """Generate 0 to 3 pre-planning reconnaissance queries from `research_brief`.

    Reads `research_brief` from state and invokes `recon_queries_llm_config` with
    `ReconQueries` structured output (capped at 3 queries, retried up to
    `max_structured_output_retries`). Requires `configurable.thread_id` for
    session tracking. Exhausted operational failures abort scoping cleanly
    (`run_status="failed"`).

    Returns:
        A `Command` routing to `run_recon_search` with `recon_queries` set, or to
        `"__end__"` on exhausted operational error.
    """
    configuration = Configuration.from_runtime(runtime, config)
    session_id = get_session_id(config)
    emit_progress_event(
        stage=_SCOPING_STAGE,
        node="create_recon_queries",
        message="Planning recon searches...",
    )
    messages = [
        SystemMessage(
            content=CREATE_RECON_QUERIES_SYSTEM_PROMPT.format(date=configuration.today_str)
        ),
        HumanMessage(
            content=CREATE_RECON_QUERIES_USER_PROMPT.format(
                research_question=state["research_brief"]
            )
        ),
    ]

    with collect_recovery_events() as collected_events:
        try:
            model = _build_structured_model(
                configuration.recon_queries_llm_config,
                output_schema=ReconQueries,
                max_structured_output_retries=configuration.max_structured_output_retries,
                max_concurrent_llm_calls=configuration.max_concurrent_llm_calls,
                circuit_breaker_failure_threshold=configuration.circuit_breaker_failure_threshold,
                session_id=session_id,
                node="create_recon_queries",
            )
            recon_queries = await model.ainvoke(messages, config=config)
        except (GraphBubbleUp, asyncio.CancelledError):
            raise
        except Exception as exc:
            return Command(
                goto="__end__",
                update=_build_scoping_failure_update(
                    exc,
                    node="create_recon_queries",
                    session_id=session_id,
                    collected_events=collected_events,
                ),
            )

    if recon_queries.queries:
        emit_lifecycle_event(
            stage=_SCOPING_STAGE,
            node="create_recon_queries",
            event="recon_planned",
            data={"queries": list(recon_queries.queries)},
        )

    return Command(
        goto="run_recon_search",
        update=_attach_recovery_events(
            {"recon_queries": recon_queries.queries},
            collected_events,
        ),
    )


async def run_recon_search(
    state: ScopingState,
    config: RunnableConfig,
    runtime: Runtime[Configuration],
) -> Command[Literal["create_plan", "__end__"]]:
    """Run parallel snippet-only Tavily searches for `recon_queries` and format XML context.

    Reads `recon_queries` from state. Short-circuits with an empty
    `landscape_context` string when `recon_queries` is empty; otherwise resolves
    `max_concurrent_tavily_calls` and `configurable.thread_id` (required when
    `recon_queries` is non-empty), queries Tavily with `search_depth="advanced"`
    and `include_raw_content=False` (without writing to `BaseStore`), and
    serializes surviving deduplicated hits via `landscape_context_to_xml`.
    Partial query failures emit absorbed recovery events and proceed; total
    operational failure aborts scoping cleanly (`run_status="failed"`).

    Returns:
        A `Command` routing to `create_plan` with `landscape_context` set, or to
        `"__end__"` when every non-empty recon query fails operationally.
    """
    queries = state["recon_queries"]
    if not queries:
        return Command(goto="create_plan", update={"landscape_context": ""})

    configuration = Configuration.from_runtime(runtime, config)
    session_id = get_session_id(config)
    search_word = "search" if len(queries) == 1 else "searches"
    emit_progress_event(
        stage=_SCOPING_STAGE,
        node="run_recon_search",
        message=f"Running {len(queries)} recon {search_word}...",
    )

    with collect_recovery_events() as collected_events:
        try:
            search_results = await search_tavily_multiple(
                queries,
                max_results=_RECON_MAX_RESULTS_PER_QUERY,
                topic=_RECON_SEARCH_TOPIC,
                include_raw_content=False,
                search_depth=_RECON_SEARCH_DEPTH,
                session_id=session_id,
                max_concurrent_tavily_calls=configuration.max_concurrent_tavily_calls,
                circuit_breaker_failure_threshold=configuration.circuit_breaker_failure_threshold,
                recovery_context=(_SCOPING_STAGE, "run_recon_search"),
            )
        except (GraphBubbleUp, asyncio.CancelledError):
            raise
        except Exception as exc:
            return Command(
                goto="__end__",
                update=_build_scoping_failure_update(
                    exc,
                    node="run_recon_search",
                    session_id=session_id,
                    collected_events=collected_events,
                ),
            )

    landscape_context = landscape_context_to_xml(search_results) if search_results else ""
    if landscape_context:
        emit_lifecycle_event(
            stage=_SCOPING_STAGE,
            node="run_recon_search",
            event="recon_completed",
            data={"count": len(queries)},
        )
    return Command(
        goto="create_plan",
        update=_attach_recovery_events(
            {"landscape_context": landscape_context},
            collected_events,
        ),
    )


async def create_plan(
    state: ScopingState,
    config: RunnableConfig,
    runtime: Runtime[Configuration],
) -> Command[Literal["__end__"]]:
    """Generate a structured research plan from `research_brief` and optional reconnaissance context.

    Reads `research_brief` and optional `landscape_context` from state, appending
    `landscape_context` as a second `HumanMessage` when non-empty. Invokes
    `research_plan_llm_config` with `ResearchPlan` structured output (retried up to
    `max_structured_output_retries`). Requires `configurable.thread_id` for session
    tracking. Sets `run_status="completed"` on success or aborts cleanly with
    `run_status="failed"` on exhausted operational errors.

    Returns:
        A terminal `Command` targeting `"__end__"` with `research_plan` and
        `run_status="completed"` on success, or `run_status="failed"` and
        `recovery_events` on operational failure.
    """
    configuration = Configuration.from_runtime(runtime, config)
    session_id = get_session_id(config)
    emit_progress_event(
        stage=_SCOPING_STAGE,
        node="create_plan",
        message="Building research plan...",
    )
    messages: list[BaseMessage] = [
        SystemMessage(content=CREATE_PLAN_SYSTEM_PROMPT.format(date=configuration.today_str)),
        HumanMessage(
            content=CREATE_PLAN_USER_PROMPT.format(research_question=state["research_brief"])
        ),
    ]
    if landscape_context := state.get("landscape_context"):
        messages.append(HumanMessage(content=landscape_context))

    with collect_recovery_events() as collected_events:
        try:
            model = _build_structured_model(
                configuration.research_plan_llm_config,
                output_schema=ResearchPlan,
                max_structured_output_retries=configuration.max_structured_output_retries,
                max_concurrent_llm_calls=configuration.max_concurrent_llm_calls,
                circuit_breaker_failure_threshold=configuration.circuit_breaker_failure_threshold,
                session_id=session_id,
                node="create_plan",
            )
            research_plan = await model.ainvoke(messages, config=config)
        except (GraphBubbleUp, asyncio.CancelledError):
            raise
        except Exception as exc:
            return Command(
                goto="__end__",
                update=_build_scoping_failure_update(
                    exc,
                    node="create_plan",
                    session_id=session_id,
                    collected_events=collected_events,
                ),
            )

    return Command(
        goto="__end__",
        update=_attach_recovery_events(
            {
                "research_plan": research_plan,
                "run_status": "completed",
            },
            collected_events,
        ),
    )


def build_scoping_graph(checkpointer: Checkpointer) -> _ScopingGraph:
    """Build and compile the scoping workflow graph.

    Uses `ScopingState` internally with `ScopingInputState` as input,
    `ScopingOutputState` as output, and `Configuration` as context schema.
    Declares fixed edges from `START` to `assess_clarification` and from
    `ask_clarification` back to `assess_clarification`; all five mandatory
    scoping steps (`assess_clarification`, `write_research_brief`,
    `create_recon_queries`, `run_recon_search`, `create_plan`) route via
    `Command` so exhausted operational errors terminate directly at `"__end__"`
    with `run_status="failed"`.

    Args:
        checkpointer: Checkpointer for state persistence, or `None` when supplied by the
            runtime (such as LangGraph Studio). A checkpointer is required at execution
            time for the `ask_clarification` interrupt.

    Returns:
        The compiled scoping workflow graph.
    """
    # Pyrefly does not recognize TypedDict schemas as satisfying LangGraph's StateLike bound.
    # pyrefly: ignore [bad-specialization]
    builder = StateGraph[
        ScopingState,
        Configuration,
        ScopingInputState,
        ScopingOutputState,
    ](
        ScopingState,
        context_schema=Configuration,
        input_schema=ScopingInputState,
        output_schema=ScopingOutputState,
    )

    # Pyrefly rejects async nodes accepting `(state, config, runtime)` against LangGraph's add_node stubs.
    builder.add_node("assess_clarification", assess_clarification)  # pyrefly: ignore [bad-argument-type]
    builder.add_node("ask_clarification", ask_clarification)
    builder.add_node("write_research_brief", write_research_brief)  # pyrefly: ignore [bad-argument-type]
    builder.add_node("create_recon_queries", create_recon_queries)  # pyrefly: ignore [bad-argument-type]
    builder.add_node("run_recon_search", run_recon_search)  # pyrefly: ignore [bad-argument-type]
    builder.add_node("create_plan", create_plan)  # pyrefly: ignore [bad-argument-type]

    builder.add_edge(START, "assess_clarification")
    builder.add_edge("ask_clarification", "assess_clarification")

    return builder.compile(checkpointer=checkpointer)

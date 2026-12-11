"""Scoping workflow for request clarification, research brief synthesis, and planning."""

from typing import Final, Literal

from langchain_core.language_models import LanguageModelInput
from langchain_core.messages import (
    AIMessage,
    BaseMessage,
    HumanMessage,
    SystemMessage,
    get_buffer_string,
)
from langchain_core.runnables import Runnable, RunnableConfig
from langgraph.constants import END, START
from langgraph.graph import StateGraph
from langgraph.graph.state import CompiledStateGraph
from langgraph.runtime import Runtime
from langgraph.types import Checkpointer, Command, interrupt

from deep_research.configuration import Configuration, LLMModelConfig, get_session_id
from deep_research.formatting import landscape_context_to_xml
from deep_research.models import init_structured_model
from deep_research.prompts.scoping import (
    ASSESS_CLARIFICATION_SYSTEM_PROMPT,
    ASSESS_CLARIFICATION_USER_PROMPT,
    CREATE_PLAN_SYSTEM_PROMPT,
    CREATE_PLAN_USER_PROMPT,
    CREATE_RECON_QUERIES_SYSTEM_PROMPT,
    CREATE_RECON_QUERIES_USER_PROMPT,
    WRITE_RESEARCH_BRIEF_SYSTEM_PROMPT,
    WRITE_RESEARCH_BRIEF_USER_PROMPT,
)
from deep_research.schemas.base import BaseAppModel
from deep_research.schemas.research_plan import ResearchPlan
from deep_research.schemas.scoping import (
    ClarificationAnswer,
    ClarificationDecision,
    ReconQueries,
    ResearchQuestion,
)
from deep_research.search.tavily import (
    TavilySearchDepth,
    TavilyTopic,
    search_tavily_multiple,
)
from deep_research.state.scoping import ScopingInputState, ScopingOutputState, ScopingState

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


def _build_structured_model[OutputT: BaseAppModel](
    llm_config: LLMModelConfig,
    *,
    output_schema: type[OutputT],
    max_structured_output_retries: int,
    max_concurrent_llm_calls: int,
    session_id: str,
) -> Runnable[LanguageModelInput, OutputT]:
    """Initialize a structured-output model with scoping retry and concurrency settings."""
    return init_structured_model(
        llm_config,
        output_schema=output_schema,
        max_retries=max_structured_output_retries,
        session_id=session_id,
        max_concurrent_llm_calls=max_concurrent_llm_calls,
    )


async def assess_clarification(
    state: ScopingState,
    config: RunnableConfig,
    runtime: Runtime[Configuration],
) -> Command[Literal["ask_clarification", "write_research_brief"]]:
    """Assess whether the user request needs clarification before research begins.

    Reads `messages` from state and resolves runtime settings (`allow_clarification`,
    `clarification_llm_config`, `max_structured_output_retries`) plus
    `configurable.thread_id` for session tracking. When `allow_clarification` is false,
    skips the model call and routes directly to `write_research_brief`. Because `messages`
    uses the `add_messages` reducer, the verification acknowledgement is returned as a
    single-item list to append to the conversation.

    Returns:
        A `Command` routing to `ask_clarification` with `clarification_question` set, or
        to `write_research_brief` with an appended verification `AIMessage` (or no update
        when clarification is disabled).
    """
    configuration = Configuration.from_runtime(runtime, config)
    session_id = get_session_id(config)

    if not configuration.allow_clarification:
        return Command(goto="write_research_brief")

    model = _build_structured_model(
        configuration.clarification_llm_config,
        output_schema=ClarificationDecision,
        max_structured_output_retries=configuration.max_structured_output_retries,
        max_concurrent_llm_calls=configuration.max_concurrent_llm_calls,
        session_id=session_id,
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
    decision = await model.ainvoke(messages, config=config)

    if decision.need_clarification:
        return Command(
            goto="ask_clarification",
            update={"clarification_question": decision.question},
        )

    return Command(
        goto="write_research_brief",
        update={"messages": [AIMessage(content=decision.verification)]},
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
) -> dict[str, str]:
    """Synthesize the conversation history into a structured research brief.

    Reads `messages` from state and invokes `research_brief_llm_config` (retried up to
    `max_structured_output_retries`) with `ResearchQuestion` structured output.
    Requires `configurable.thread_id` for session tracking.

    Returns:
        A partial state update setting `research_brief` and `target_language`.
    """
    configuration = Configuration.from_runtime(runtime, config)
    session_id = get_session_id(config)

    model = _build_structured_model(
        configuration.research_brief_llm_config,
        output_schema=ResearchQuestion,
        max_structured_output_retries=configuration.max_structured_output_retries,
        max_concurrent_llm_calls=configuration.max_concurrent_llm_calls,
        session_id=session_id,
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
    research_question = await model.ainvoke(messages, config=config)

    return {
        "research_brief": research_question.research_brief,
        "target_language": research_question.target_language,
    }


async def create_recon_queries(
    state: ScopingState,
    config: RunnableConfig,
    runtime: Runtime[Configuration],
) -> dict[str, list[str]]:
    """Generate 0 to 3 pre-planning reconnaissance queries from `research_brief`.

    Reads `research_brief` from state and invokes `recon_queries_llm_config` with
    `ReconQueries` structured output (capped at 3 queries, retried up to
    `max_structured_output_retries`). Requires `configurable.thread_id` for
    session tracking.

    Returns:
        A partial state update setting `recon_queries`.
    """
    configuration = Configuration.from_runtime(runtime, config)
    session_id = get_session_id(config)

    model = _build_structured_model(
        configuration.recon_queries_llm_config,
        output_schema=ReconQueries,
        max_structured_output_retries=configuration.max_structured_output_retries,
        max_concurrent_llm_calls=configuration.max_concurrent_llm_calls,
        session_id=session_id,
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
    recon_queries = await model.ainvoke(messages, config=config)

    return {"recon_queries": recon_queries.queries}


async def run_recon_search(
    state: ScopingState,
    config: RunnableConfig,
    runtime: Runtime[Configuration],
) -> dict[str, str]:
    """Run parallel snippet-only Tavily searches for `recon_queries` and format XML context.

    Reads `recon_queries` from state. Short-circuits with an empty
    `landscape_context` string when `recon_queries` is empty or when Tavily
    returns no results; otherwise resolves `max_concurrent_tavily_calls` and
    `configurable.thread_id` (required when `recon_queries` is non-empty),
    queries Tavily with `search_depth="advanced"` and
    `include_raw_content=False` (without writing to `BaseStore`), and
    serializes the deduplicated hits via `landscape_context_to_xml`.

    Returns:
        A partial state update setting `landscape_context`.
    """
    queries = state["recon_queries"]
    if not queries:
        return {"landscape_context": ""}

    configuration = Configuration.from_runtime(runtime, config)
    session_id = get_session_id(config)

    search_results = await search_tavily_multiple(
        queries,
        max_results=_RECON_MAX_RESULTS_PER_QUERY,
        topic=_RECON_SEARCH_TOPIC,
        include_raw_content=False,
        search_depth=_RECON_SEARCH_DEPTH,
        session_id=session_id,
        max_concurrent_tavily_calls=configuration.max_concurrent_tavily_calls,
    )
    if not search_results:
        return {"landscape_context": ""}

    return {"landscape_context": landscape_context_to_xml(search_results)}


async def create_plan(
    state: ScopingState,
    config: RunnableConfig,
    runtime: Runtime[Configuration],
) -> dict[str, ResearchPlan]:
    """Generate a structured research plan from `research_brief` and optional reconnaissance context.

    Reads `research_brief` and optional `landscape_context` from state, appending
    `landscape_context` as a second `HumanMessage` when non-empty. Invokes
    `research_plan_llm_config` with `ResearchPlan` structured output (retried up to
    `max_structured_output_retries`). Requires `configurable.thread_id` for session
    tracking.

    Returns:
        A partial state update setting `research_plan`.
    """
    configuration = Configuration.from_runtime(runtime, config)
    session_id = get_session_id(config)

    model = _build_structured_model(
        configuration.research_plan_llm_config,
        output_schema=ResearchPlan,
        max_structured_output_retries=configuration.max_structured_output_retries,
        max_concurrent_llm_calls=configuration.max_concurrent_llm_calls,
        session_id=session_id,
    )
    messages: list[BaseMessage] = [
        SystemMessage(content=CREATE_PLAN_SYSTEM_PROMPT.format(date=configuration.today_str)),
        HumanMessage(
            content=CREATE_PLAN_USER_PROMPT.format(research_question=state["research_brief"])
        ),
    ]
    if landscape_context := state.get("landscape_context"):
        messages.append(HumanMessage(content=landscape_context))

    research_plan = await model.ainvoke(messages, config=config)

    return {"research_plan": research_plan}


# Pyrefly does not recognize TypedDict schemas as satisfying LangGraph's StateLike bound.
def build_scoping_graph(
    checkpointer: Checkpointer,
) -> CompiledStateGraph[ScopingState, Configuration, ScopingInputState, ScopingOutputState]:  # pyrefly: ignore [bad-specialization]
    """Build and compile the scoping workflow graph.

    Uses `ScopingState` internally with `ScopingInputState` as input,
    `ScopingOutputState` as output, and `Configuration` as context schema.
    Declares fixed edges from `START` to `assess_clarification`, from
    `ask_clarification` back to `assess_clarification`, and sequentially from
    `write_research_brief` through `create_recon_queries`, `run_recon_search`,
    and `create_plan` to `END`; clarification branching is driven by `Command`
    returns in `assess_clarification`.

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
    builder.add_edge("write_research_brief", "create_recon_queries")
    builder.add_edge("create_recon_queries", "run_recon_search")
    builder.add_edge("run_recon_search", "create_plan")
    builder.add_edge("create_plan", END)

    return builder.compile(checkpointer=checkpointer)

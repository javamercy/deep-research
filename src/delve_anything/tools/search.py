"""Web search tool with query-focused summaries and per-URL caching."""

from __future__ import annotations

import asyncio
import logging
from typing import TYPE_CHECKING, Annotated, Final
from weakref import WeakValueDictionary

from langchain_core.tools import InjectedToolArg, tool
from langgraph.errors import GraphBubbleUp
from langgraph.prebuilt import ToolRuntime

from delve_anything.configuration import Configuration, get_session_id
from delve_anything.formatting import processed_search_results_to_xml
from delve_anything.memory.sources import (
    append_source_extraction,
    get_source_by_id,
    normalize_query_key,
)
from delve_anything.models import init_structured_model
from delve_anything.recovery import (
    CircuitOpenError,
    ContractViolationError,
    classify_error,
    emit_recovery_event,
)
from delve_anything.schemas.recovery import RecoveryEvent, RecoveryStage
from delve_anything.schemas.sources import (
    ContentSummary,
    ProcessedSearchResult,
    SourceExtraction,
)
from delve_anything.search.summarization import summarize_search_result
from delve_anything.search.tavily import TavilyTopic, search_tavily

if TYPE_CHECKING:
    from langchain_core.language_models import LanguageModelInput
    from langchain_core.runnables import Runnable, RunnableConfig
    from langgraph.store.base import BaseStore

    from delve_anything.schemas.sources import TavilySearchResult

logger: logging.Logger = logging.getLogger(__name__)

_DEFAULT_MAX_RESULTS: Final[int] = 5
_DEFAULT_TOPIC: Final[TavilyTopic] = "general"
_TAVILY_RECOVERY_CONTEXT: Final[tuple[RecoveryStage, str]] = ("research", "tavily_search")

_EXTRACTION_LOCKS: WeakValueDictionary[tuple[str, str, str], asyncio.Lock] = WeakValueDictionary()


def _get_extraction_lock(
    *,
    session_id: str,
    source_id: str,
    query_key: str,
) -> asyncio.Lock:
    """Return the lock that avoids duplicate summaries for one `(session_id, source_id, query_key)`."""
    key = (session_id, source_id, query_key)
    lock = _EXTRACTION_LOCKS.get(key)
    if lock is None:
        lock = asyncio.Lock()
        _EXTRACTION_LOCKS[key] = lock

    return lock


async def _get_or_summarize_source(
    store: BaseStore,
    search_result: TavilySearchResult,
    *,
    query: str,
    session_id: str,
    summarization_model: Runnable[LanguageModelInput, ContentSummary],
    max_content_chars: int,
    prompt_date: str | None = None,
    config: RunnableConfig | None = None,
) -> ProcessedSearchResult:
    """Return a cached query summary or summarize the result and save it in `store`.

    Locks on `(session_id, search_result.id, query_key)` so identical concurrent
    queries do not summarize the same URL twice, while different queries on the
    same URL run in parallel and merge safely inside `append_source_extraction`.
    """
    cleaned_query = query.strip()
    query_key = normalize_query_key(cleaned_query)
    lock = _get_extraction_lock(
        session_id=session_id,
        source_id=search_result.id,
        query_key=query_key,
    )

    async with lock:
        existing = await get_source_by_id(store, session_id=session_id, source_id=search_result.id)
        if existing is not None and (cached := existing.extractions.get(query_key)) is not None:
            return ProcessedSearchResult(
                id=existing.id,
                url=existing.url,
                title=existing.title,
                summary=cached.summary,
                key_excerpts=cached.key_excerpts,
            )

        summarized = await summarize_search_result(
            search_result,
            query=cleaned_query,
            summarization_model=summarization_model,
            max_content_chars=max_content_chars,
            prompt_date=prompt_date,
            config=config,
        )
        await append_source_extraction(
            store,
            session_id=session_id,
            source_id=summarized.id,
            url=summarized.url,
            title=summarized.title,
            extraction=SourceExtraction(
                query=cleaned_query,
                summary=summarized.summary,
                key_excerpts=summarized.key_excerpts,
            ),
        )
        return summarized


@tool(parse_docstring=True)
async def tavily_search(
    query: str,
    runtime: ToolRuntime[Configuration],
    max_results: Annotated[int, InjectedToolArg] = _DEFAULT_MAX_RESULTS,
    topic: Annotated[TavilyTopic, InjectedToolArg] = _DEFAULT_TOPIC,
) -> str:
    """Search the web and return query-focused source summaries with citation IDs.

    Use one focused search query per call—start broad for initial exploration
    and follow up with narrower queries to fill specific gaps. Each result is
    returned as a `<source id="...">` entry with its URL, title, summary, and
    optional key excerpts.

    Args:
        query: A targeted web search query string.
        runtime: Injected execution context; hidden from the model.
        max_results: Injected limit on results returned per call; hidden from the model.
        topic: Injected Tavily topic category; hidden from the model.

    Returns:
        XML `<sources>` string with one `ProcessedSearchResult` per search hit.

    Raises:
        ValueError: If `runtime.store` is `None`, `thread_id` is missing from config,
            or `TAVILY_API_KEY` is unset.
    """
    if runtime.store is None:
        raise ContractViolationError("ToolRuntime store is not available.")

    configuration = Configuration.from_runtime(runtime, runtime.config)
    session_id = get_session_id(runtime.config)

    summarization_model = init_structured_model(
        configuration.summarization_llm_config,
        output_schema=ContentSummary,
        max_retries=configuration.max_structured_output_retries,
        session_id=session_id,
        max_concurrent_llm_calls=configuration.max_concurrent_llm_calls,
        max_concurrent_summarizations=configuration.max_concurrent_summarizations,
        is_summarization=True,
        circuit_breaker_failure_threshold=configuration.circuit_breaker_failure_threshold,
        recovery_context=_TAVILY_RECOVERY_CONTEXT,
    )

    try:
        search_results = await search_tavily(
            query,
            max_results=max_results,
            topic=topic,
            include_raw_content=True,
            session_id=session_id,
            max_concurrent_tavily_calls=configuration.max_concurrent_tavily_calls,
            circuit_breaker_failure_threshold=configuration.circuit_breaker_failure_threshold,
            recovery_context=_TAVILY_RECOVERY_CONTEXT,
        )
    except CircuitOpenError as exc:
        raise RuntimeError(
            f"Web search unavailable (circuit open: {exc.reason}); "
            "proceed with already-gathered sources."
        ) from exc
    except GraphBubbleUp:
        raise
    except Exception as exc:
        classified = classify_error(exc)
        if classified.error_class in ("control", "contract"):
            raise
        raise RuntimeError(
            f"Web search failed ({classified.category}): {classified.sanitized_message}"
        ) from exc

    raw_outcomes: list[ProcessedSearchResult | BaseException] = await asyncio.gather(
        *(
            _get_or_summarize_source(
                runtime.store,
                search_result,
                query=query,
                session_id=session_id,
                summarization_model=summarization_model,
                max_content_chars=configuration.max_content_length,
                prompt_date=configuration.today_str,
                config=runtime.config,
            )
            for search_result in search_results
        ),
        return_exceptions=True,
    )

    summarized_results: list[ProcessedSearchResult] = []
    last_failure_message: str | None = None
    for search_result, outcome in zip(search_results, raw_outcomes, strict=True):
        if isinstance(outcome, BaseException):
            if not isinstance(outcome, Exception):
                raise outcome
            classified = classify_error(outcome)
            if classified.error_class in ("control", "contract"):
                raise outcome
            last_failure_message = classified.sanitized_message
            logger.warning(
                "Skipping search result %s after processing/storage error: %s",
                search_result.url,
                outcome,
            )
            emit_recovery_event(
                RecoveryEvent(
                    stage="research",
                    node="tavily_search",
                    severity="warning",
                    impact="absorbed",
                    error_category=classified.category,
                    action_taken="skipped_failed_source",
                    message=(
                        f"Skipped one search result after {classified.category} error "
                        "during processing or storage."
                    ),
                )
            )
            continue

        summarized_results.append(outcome)

    if search_results and not summarized_results:
        raise RuntimeError(
            f"Failed to process retrieved search results: {last_failure_message or 'unknown error'}"
        )

    return processed_search_results_to_xml(summarized_results)

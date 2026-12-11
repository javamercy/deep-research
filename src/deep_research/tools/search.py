"""Web search tool with query-focused summaries and per-URL caching."""

import asyncio
import logging
from typing import Annotated, Literal
from weakref import WeakValueDictionary

from langchain_core.language_models import LanguageModelInput
from langchain_core.runnables import Runnable, RunnableConfig
from langchain_core.tools import InjectedToolArg, tool
from langgraph.prebuilt import ToolRuntime
from langgraph.store.base import BaseStore

from deep_research.configuration import Configuration, get_session_id
from deep_research.formatting import processed_search_results_to_xml
from deep_research.memory.sources import (
    append_source_extraction,
    get_source_by_id,
    normalize_query_key,
)
from deep_research.models import init_structured_model
from deep_research.schemas.sources import (
    ContentSummary,
    ProcessedSearchResult,
    SourceExtraction,
    TavilySearchResult,
)
from deep_research.search.summarization import summarize_search_result
from deep_research.search.tavily import search_tavily

logger = logging.getLogger(__name__)

_EXTRACTION_LOCKS: WeakValueDictionary[tuple[str, str, str], asyncio.Lock] = WeakValueDictionary()


def _get_extraction_lock(session_id: str, source_id: str, query_key: str) -> asyncio.Lock:
    """Return the lock that avoids duplicate summaries for one `(session_id, source_id, query_key)`."""
    key = (session_id, source_id, query_key)
    lock = _EXTRACTION_LOCKS.get(key)
    if lock is None:
        lock = asyncio.Lock()
        _EXTRACTION_LOCKS[key] = lock

    return lock


async def _get_or_process_source(
    store: BaseStore,
    result: TavilySearchResult,
    *,
    query: str,
    session_id: str,
    summarization_model: Runnable[LanguageModelInput, ContentSummary],
    max_content_length: int,
    date_str: str | None = None,
    config: RunnableConfig | None = None,
) -> ProcessedSearchResult:
    """Return a cached query summary or summarize the result and save it in `store`.

    Locks on `(session_id, result.id, query_key)` so identical concurrent queries
    do not summarize the same URL twice, while different queries on the same URL
    run in parallel and merge safely inside `append_source_extraction`.
    """
    cleaned_query = query.strip()
    query_key = normalize_query_key(cleaned_query)
    lock = _get_extraction_lock(session_id, result.id, query_key)

    async with lock:
        existing = await get_source_by_id(store, session_id=session_id, source_id=result.id)
        if existing is not None and (cached := existing.extractions.get(query_key)) is not None:
            return ProcessedSearchResult(
                id=existing.id,
                url=existing.url,
                title=existing.title,
                summary=cached.summary,
                key_excerpts=cached.key_excerpts,
            )

        processed = await summarize_search_result(
            result,
            query=cleaned_query,
            summarization_model=summarization_model,
            max_content_chars=max_content_length,
            prompt_date=date_str,
            config=config,
        )
        await append_source_extraction(
            store,
            session_id=session_id,
            source_id=processed.id,
            url=processed.url,
            title=processed.title,
            extraction=SourceExtraction(
                query=cleaned_query,
                summary=processed.summary,
                key_excerpts=processed.key_excerpts,
            ),
        )
        return processed


@tool(parse_docstring=True)
async def tavily_search(
    query: str,
    runtime: ToolRuntime[Configuration],
    max_results: Annotated[int, InjectedToolArg] = 5,
    topic: Annotated[Literal["general", "news", "finance"], InjectedToolArg] = "general",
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
        raise ValueError("ToolRuntime store is not available.")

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
    )

    search_results = await search_tavily(
        query,
        max_results=max_results,
        topic=topic,
        include_raw_content=True,
        session_id=session_id,
        max_concurrent_tavily_calls=configuration.max_concurrent_tavily_calls,
    )

    processed_results = await asyncio.gather(
        *(
            _get_or_process_source(
                runtime.store,
                search_result,
                query=query,
                session_id=session_id,
                summarization_model=summarization_model,
                max_content_length=configuration.max_content_length,
                date_str=configuration.today_str,
                config=runtime.config,
            )
            for search_result in search_results
        )
    )

    return processed_search_results_to_xml(list(processed_results))

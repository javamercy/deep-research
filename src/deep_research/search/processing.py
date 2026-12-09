"""Query-focused webpage summarization and snippet fallback for search results."""

import logging

from langchain_core.language_models import LanguageModelInput
from langchain_core.messages import HumanMessage, SystemMessage
from langchain_core.runnables import Runnable, RunnableConfig

from deep_research.configuration import format_prompt_date
from deep_research.prompts.research import (
    SUMMARIZE_WEBPAGE_SYSTEM_PROMPT,
    SUMMARIZE_WEBPAGE_USER_PROMPT,
)
from deep_research.schemas import ContentSummary, ProcessedSearchResult, TavilySearchResult

logger = logging.getLogger(__name__)


async def process_search_result(
    search_result: TavilySearchResult,
    *,
    query: str,
    summarization_model: Runnable[LanguageModelInput, ContentSummary],
    config: RunnableConfig | None = None,
    max_content_length: int = 20_000,
    date_str: str | None = None,
) -> ProcessedSearchResult:
    """Summarize a search result for a query, or fall back to its Tavily snippet.

    When `search_result.raw_content` is present, sends it to `summarization_model`
    with `query`. If `raw_content` is longer than `max_content_length`, truncates
    it and also includes `search_result.content` as `<tavily_snippet>` so relevant
    text past the cutoff is not lost. When `raw_content` is missing or the model
    call fails, logs a warning on error and returns `search_result.content` with
    `key_excerpts=None`.

    Args:
        search_result: Raw Tavily result to process.
        query: Search query used to focus the summary.
        summarization_model: Structured model runnable returning `ContentSummary`.
        config: Optional LangChain runnable configuration forwarded to the model.
        max_content_length: Maximum raw character count sent to the summarizer.
        date_str: Optional preformatted prompt date string; defaults to today's
            local date formatted via `format_prompt_date`.

    Returns:
        `ProcessedSearchResult` preserving `id`, `title`, and `url`.
    """
    summary = search_result.content
    key_excerpts: str | None = None

    if search_result.raw_content:
        webpage_content = search_result.raw_content
        snippet: str | None = None
        if len(webpage_content) > max_content_length:
            webpage_content = webpage_content[:max_content_length] + "..."
            snippet = search_result.content or None

        try:
            content_summary = await _summarize_webpage_content(
                webpage_content,
                query=query,
                title=search_result.title,
                url=search_result.url,
                summarization_model=summarization_model,
                snippet=snippet,
                config=config,
                date_str=date_str,
            )
            summary = content_summary.summary
            key_excerpts = content_summary.key_excerpts or None
        except Exception as e:
            logger.warning(
                "Error summarizing content for URL %s; falling back to snippet: %s",
                search_result.url,
                e,
            )

    return ProcessedSearchResult(
        id=search_result.id,
        title=search_result.title,
        url=search_result.url,
        summary=summary,
        key_excerpts=key_excerpts,
    )


async def _summarize_webpage_content(
    webpage_content: str,
    *,
    query: str,
    title: str,
    url: str,
    summarization_model: Runnable[LanguageModelInput, ContentSummary],
    snippet: str | None = None,
    config: RunnableConfig | None = None,
    date_str: str | None = None,
) -> ContentSummary:
    """Call `summarization_model` with the query-focused webpage prompts."""
    snippet_section = f"\n<tavily_snippet>\n{snippet}\n</tavily_snippet>\n" if snippet else ""
    prompt_date = date_str if date_str is not None else format_prompt_date()
    messages = [
        SystemMessage(content=SUMMARIZE_WEBPAGE_SYSTEM_PROMPT.format(date=prompt_date)),
        HumanMessage(
            content=SUMMARIZE_WEBPAGE_USER_PROMPT.format(
                query=query,
                title=title,
                url=url,
                snippet_section=snippet_section,
                webpage_content=webpage_content,
            )
        ),
    ]
    return await summarization_model.ainvoke(messages, config=config)

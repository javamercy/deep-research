"""Query-focused webpage summarization and snippet fallback for search results."""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING, Final

from langchain_core.messages import HumanMessage, SystemMessage
from langgraph.errors import GraphBubbleUp

from delve_anything.configuration import format_prompt_date
from delve_anything.prompts.researcher import (
    SUMMARIZE_WEBPAGE_SYSTEM_PROMPT,
    SUMMARIZE_WEBPAGE_USER_PROMPT,
)
from delve_anything.recovery import classify_error, emit_recovery_event
from delve_anything.schemas.recovery import RecoveryEvent
from delve_anything.schemas.sources import ProcessedSearchResult

if TYPE_CHECKING:
    from langchain_core.language_models import LanguageModelInput
    from langchain_core.runnables import Runnable, RunnableConfig

    from delve_anything.schemas.sources import ContentSummary, TavilySearchResult

logger = logging.getLogger(__name__)

_DEFAULT_MAX_CONTENT_CHARS: Final[int] = 20_000
_TRUNCATION_SUFFIX: Final[str] = "..."
# Names the summarizer's runs in traces and callbacks: it runs inside the search tool,
# not as a graph node, so the tag is the only way to tell its LLM calls apart.
SUMMARIZE_WEBPAGE_RUN_NAME: Final[str] = "summarize_webpage"


async def _summarize_webpage_content(
    webpage_content: str,
    *,
    query: str,
    title: str,
    url: str,
    summarization_model: Runnable[LanguageModelInput, ContentSummary],
    snippet: str | None = None,
    config: RunnableConfig | None = None,
    prompt_date: str | None = None,
) -> ContentSummary:
    """Call `summarization_model` with the query-focused webpage prompts."""
    snippet_section = f"\n<tavily_snippet>\n{snippet}\n</tavily_snippet>" if snippet else ""
    formatted_date = prompt_date if prompt_date is not None else format_prompt_date()
    messages = [
        SystemMessage(content=SUMMARIZE_WEBPAGE_SYSTEM_PROMPT.format(date=formatted_date)),
        HumanMessage(
            content=SUMMARIZE_WEBPAGE_USER_PROMPT.format(
                title=title,
                url=url,
                webpage_content=webpage_content,
                snippet_section=snippet_section,
                query=query,
            )
        ),
    ]
    named_model = summarization_model.with_config(
        run_name=SUMMARIZE_WEBPAGE_RUN_NAME, tags=[SUMMARIZE_WEBPAGE_RUN_NAME]
    )
    return await named_model.ainvoke(messages, config=config)


async def summarize_search_result(
    search_result: TavilySearchResult,
    *,
    query: str,
    summarization_model: Runnable[LanguageModelInput, ContentSummary],
    config: RunnableConfig | None = None,
    max_content_chars: int = _DEFAULT_MAX_CONTENT_CHARS,
    prompt_date: str | None = None,
) -> ProcessedSearchResult:
    """Summarize a search result for a query, or fall back to its Tavily snippet.

    When `search_result.raw_content` is present, sends it to `summarization_model`
    with `query`. If `raw_content` is longer than `max_content_chars`, truncates
    it and also includes `search_result.content` as `<tavily_snippet>` so relevant
    text past the cutoff is not lost. When `raw_content` is missing or the model
    call fails, logs a warning on error and returns `search_result.content` with
    `key_excerpts=None`.

    Args:
        search_result: Raw Tavily result to summarize.
        query: Search query used to focus the summary.
        summarization_model: Structured model runnable returning `ContentSummary`.
        config: Optional LangChain runnable configuration forwarded to the model.
        max_content_chars: Maximum raw character count sent to the summarizer.
        prompt_date: Optional preformatted prompt date string; defaults to today's
            local date formatted via `format_prompt_date`.

    Returns:
        `ProcessedSearchResult` preserving `id`, `title`, and `url`.
    """
    if not search_result.raw_content:
        return ProcessedSearchResult(
            id=search_result.id,
            title=search_result.title,
            url=search_result.url,
            summary=search_result.content,
            key_excerpts=None,
        )

    webpage_content = search_result.raw_content
    snippet: str | None = None
    if len(webpage_content) > max_content_chars:
        webpage_content = webpage_content[:max_content_chars] + _TRUNCATION_SUFFIX
        snippet = search_result.content or None

    summary = search_result.content
    key_excerpts: str | None = None
    try:
        content_summary = await _summarize_webpage_content(
            webpage_content,
            query=query,
            title=search_result.title,
            url=search_result.url,
            summarization_model=summarization_model,
            snippet=snippet,
            config=config,
            prompt_date=prompt_date,
        )
        summary = content_summary.summary
        key_excerpts = content_summary.key_excerpts or None
    except GraphBubbleUp:
        raise
    except Exception as exc:
        classified = classify_error(exc)
        if classified.error_class in ("control", "contract"):
            raise
        logger.warning(
            "Error summarizing content for URL %s; falling back to snippet: %s",
            search_result.url,
            exc,
        )
        emit_recovery_event(
            RecoveryEvent(
                stage="research",
                node="tavily_search",
                severity="warning",
                impact="absorbed",
                error_category=classified.category,
                action_taken="snippet_fallback",
                message=(
                    f"Webpage summarization failed ({classified.category}); "
                    "fell back to search snippet."
                ),
            )
        )

    return ProcessedSearchResult(
        id=search_result.id,
        title=search_result.title,
        url=search_result.url,
        summary=summary,
        key_excerpts=key_excerpts,
    )

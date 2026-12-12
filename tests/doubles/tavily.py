"""Scripted stand-in for the Tavily SDK client."""

from typing import Any

import pytest


class ScriptedTavilyClient:
    """Tavily client that answers scripted queries and records every query it receives."""

    def __init__(self) -> None:
        # Any: Tavily returns untyped JSON result dicts.
        self._outcomes_by_query: dict[str, list[list[dict[str, Any]] | Exception]] = {}
        self._call_count_by_query: dict[str, int] = {}
        self.received_queries: list[str] = []

    def script(
        self,
        query: str,
        outcome: list[dict[str, Any]] | Exception,
        *additional_outcomes: list[dict[str, Any]] | Exception,
    ) -> None:
        """Register one repeating outcome or a sequence of outcomes for `query`."""
        self._outcomes_by_query[query] = [outcome, *additional_outcomes]
        self._call_count_by_query[query] = 0

    # Any: mirrors the untyped `AsyncTavilyClient.search` contract.
    async def search(self, query: str, **kwargs: Any) -> dict[str, Any]:
        """Return the outcome scripted for `query`, failing the test when there is none."""
        self.received_queries.append(query)
        if query not in self._outcomes_by_query:
            pytest.fail(f"Unscripted Tavily query {query!r}.")

        outcomes = self._outcomes_by_query[query]
        call_index = self._call_count_by_query[query]
        self._call_count_by_query[query] = call_index + 1
        outcome = outcomes[min(call_index, len(outcomes) - 1)]
        if isinstance(outcome, Exception):
            raise outcome
        return {"query": query, "results": outcome}

    def find_violations(self) -> list[str]:
        """Describe every unscripted query, including those production code swallowed."""
        return [
            f"query {query!r} was never scripted"
            for query in self.received_queries
            if query not in self._outcomes_by_query
        ]

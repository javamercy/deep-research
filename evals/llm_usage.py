"""Calls, tokens and OpenRouter cost of eval-side LLM calls (judge, simulated user).

Kept apart from agent cost (APPROACH §7). `UsageCallback` is passed in the
`callbacks` of one logical call (a verdict, a simulated-user turn) and sees every
model attempt inside it, retries included. `ChatOpenRouter` puts OpenRouter's
`usage.cost` in `response_metadata["cost"]` (`langchain-openrouter` 0.3.0 source).
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import TYPE_CHECKING, Any

from langchain_core.callbacks import AsyncCallbackHandler
from langchain_core.outputs import ChatGeneration

if TYPE_CHECKING:
    from uuid import UUID

    from langchain_core.outputs import LLMResult


@dataclass(slots=True)
class LLMUsage:
    """Calls, tokens and cost, summed over attempts and calls."""

    calls: int = 0
    failed_calls: int = 0
    input_tokens: int = 0
    cache_read_tokens: int = 0
    cache_creation_tokens: int = 0
    output_tokens: int = 0
    reasoning_tokens: int = 0
    cost_usd: float = 0.0
    cost_known: bool = True

    @property
    def total_cost_usd(self) -> float | None:
        """Summed cost, or `None` when any call reported none (or failed)."""
        return round(self.cost_usd, 8) if self.cost_known else None

    def add(self, other: LLMUsage) -> None:
        """Add `other` into this total; unknown cost stays unknown."""
        self.calls += other.calls
        self.failed_calls += other.failed_calls
        self.input_tokens += other.input_tokens
        self.cache_read_tokens += other.cache_read_tokens
        self.cache_creation_tokens += other.cache_creation_tokens
        self.output_tokens += other.output_tokens
        self.reasoning_tokens += other.reasoning_tokens
        self.cost_usd += other.cost_usd
        self.cost_known = self.cost_known and other.cost_known

    # Any: JSON for run files and outputs.
    def to_dict(self) -> dict[str, Any]:
        """JSON-ready totals, with `cost_usd` as `None` when unknown."""
        data = asdict(self)
        data["cost_usd"] = self.total_cost_usd
        return data


class UsageCallback(AsyncCallbackHandler):
    """Collects usage and cost from every model call made under it."""

    def __init__(self) -> None:
        self.usage = LLMUsage()

    async def on_llm_end(self, response: LLMResult, *, run_id: UUID, **kwargs: Any) -> None:
        del run_id, kwargs
        self.usage.calls += 1
        generation = (
            response.generations[0][0] if response.generations and response.generations[0] else None
        )
        if not isinstance(generation, ChatGeneration):
            self.usage.cost_known = False
            return
        message = generation.message
        usage = getattr(message, "usage_metadata", None) or {}
        input_details = usage.get("input_token_details") or {}
        self.usage.input_tokens += int(usage.get("input_tokens") or 0)
        self.usage.cache_read_tokens += int(input_details.get("cache_read") or 0)
        self.usage.cache_creation_tokens += int(input_details.get("cache_creation") or 0)
        self.usage.output_tokens += int(usage.get("output_tokens") or 0)
        self.usage.reasoning_tokens += int(
            (usage.get("output_token_details") or {}).get("reasoning") or 0
        )
        cost = (message.response_metadata or {}).get("cost")
        if isinstance(cost, (int, float)) and not isinstance(cost, bool):
            self.usage.cost_usd += float(cost)
        else:
            self.usage.cost_known = False

    async def on_llm_error(self, error: BaseException, *, run_id: UUID, **kwargs: Any) -> None:
        del error, run_id, kwargs
        # A failed call may still be billed, and its cost is not reported.
        self.usage.calls += 1
        self.usage.failed_calls += 1
        self.usage.cost_known = False

"""Unit tests for `UsageTracker` and stream event normalization in `cli/runner.py`.

Spec: docs/cli/SPEC.md §8.1-§8.3; Scenario C8.
"""

from __future__ import annotations

from uuid import uuid4

from langchain_core.messages import AIMessage
from langchain_core.outputs import ChatGeneration, LLMResult

from deep_research.cli.runner import UsageTracker, normalize_stream_chunk
from deep_research.schemas.recovery import RecoveryEvent
from deep_research.schemas.research_plan import ResearchPlan, ResearchTask


async def test_usage_tracker_accumulates_tokens_cache_reasoning_and_cost() -> None:
    tracker = UsageTracker()
    first = LLMResult(
        generations=[
            [
                ChatGeneration(
                    message=AIMessage(
                        content="one",
                        usage_metadata={
                            "input_tokens": 1000,
                            "output_tokens": 200,
                            "total_tokens": 1200,
                            "input_token_details": {"cache_read": 400},
                            "output_token_details": {"reasoning": 50},
                        },
                        response_metadata={"cost": 0.0015},
                    )
                )
            ]
        ]
    )
    second = LLMResult(
        generations=[
            [
                ChatGeneration(
                    message=AIMessage(
                        content="two",
                        usage_metadata={
                            "input_tokens": 500,
                            "output_tokens": 100,
                            "total_tokens": 600,
                            "input_token_details": {"cache_read": 350},
                        },
                        response_metadata={"cost": 0.0005},
                    )
                )
            ]
        ]
    )

    await tracker.on_llm_end(first, run_id=uuid4())
    await tracker.on_llm_end(second, run_id=uuid4())
    summary = tracker.snapshot()

    assert summary.llm_calls == 2
    assert summary.input_tokens == 1500
    assert summary.cache_read_tokens == 750
    assert summary.cache_hit_rate == 0.5
    assert summary.output_tokens == 300
    assert summary.reasoning_tokens == 50
    assert summary.total_cost_usd == 0.002


async def test_usage_tracker_keeps_cost_none_when_provider_omits_cost() -> None:
    tracker = UsageTracker()
    result = LLMResult(
        generations=[
            [
                ChatGeneration(
                    message=AIMessage(
                        content="ok",
                        usage_metadata={
                            "input_tokens": 100,
                            "output_tokens": 25,
                            "total_tokens": 125,
                        },
                        response_metadata={},
                    )
                )
            ]
        ]
    )

    await tracker.on_llm_end(result, run_id=uuid4())
    summary = tracker.snapshot()

    assert summary.llm_calls == 1
    assert summary.total_cost_usd is None
    assert summary.cache_hit_rate == 0.0


def test_normalize_stream_chunk_handles_custom_progress_and_deduplicates_recovery() -> None:
    seen_ids: set[str] = set()
    recovery = RecoveryEvent(
        id="abc123def456",
        stage="research",
        node="conduct_research",
        severity="warning",
        impact="absorbed",
        error_category="rate_limit",
        action_taken="fallback_model_used",
        message="Switched to fallback model after rate_limit error.",
        task_id="t1",
    )

    progress_events = normalize_stream_chunk(
        "custom",
        {
            "type": "progress",
            "stage": "scoping",
            "node": "create_plan",
            "message": "Creating structured research plan.",
        },
        seen_recovery_ids=seen_ids,
    )
    first_recovery = normalize_stream_chunk(
        "custom",
        {"type": "recovery", "event": recovery.model_dump(mode="json")},
        seen_recovery_ids=seen_ids,
    )
    duplicate_recovery = normalize_stream_chunk(
        "custom",
        {"type": "recovery", "event": recovery.model_dump(mode="json")},
        seen_recovery_ids=seen_ids,
    )

    assert len(progress_events) == 1
    assert progress_events[0].kind == "progress"
    assert progress_events[0].stage == "scoping"
    assert progress_events[0].message == "Creating structured research plan."

    assert len(first_recovery) == 1
    assert first_recovery[0].kind == "recovery"
    assert first_recovery[0].severity == "warning"
    assert first_recovery[0].task_id == "t1"
    assert "fallback_model_used" in (first_recovery[0].detail or "")
    assert duplicate_recovery == ()


def test_normalize_stream_chunk_extracts_plan_and_verbose_search_milestones() -> None:
    seen_ids: set[str] = set()
    plan = ResearchPlan(
        tasks=[
            ResearchTask(
                id="t1",
                objective="Inspect Firefox WebGPU status",
                success_criteria="Identify release version",
                depends_on=[],
            ),
            ResearchTask(
                id="t2",
                objective="Inspect Safari WebGPU status",
                success_criteria="Identify release version",
                depends_on=[],
            ),
        ]
    )

    plan_events = normalize_stream_chunk(
        "updates",
        {"create_plan": {"research_plan": plan}},
        seen_recovery_ids=seen_ids,
    )
    search_events = normalize_stream_chunk(
        "updates",
        {
            "conduct_research": {
                "researcher_messages": [
                    AIMessage(
                        content="",
                        tool_calls=[
                            {
                                "id": "call_1",
                                "name": "tavily_search",
                                "args": {"query": "Firefox WebGPU 2026"},
                            }
                        ],
                    )
                ]
            }
        },
        seen_recovery_ids=seen_ids,
    )

    milestones = [event for event in plan_events if event.kind == "milestone"]
    verbose = [event for event in plan_events if event.kind == "verbose"]
    assert len(milestones) == 1
    assert "2 task" in milestones[0].message
    assert len(verbose) == 2

    assert len(search_events) == 1
    assert search_events[0].kind == "verbose"
    assert "Firefox WebGPU 2026" in search_events[0].message

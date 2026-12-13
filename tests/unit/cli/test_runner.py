"""Unit tests for `UsageTracker` and stream event normalization in `cli/runner.py`."""

from __future__ import annotations

from uuid import uuid4

from langchain_core.messages import AIMessage, ToolMessage
from langchain_core.outputs import ChatGeneration, LLMResult

from delve_anything.cli.runner import (
    StreamProgressTracker,
    UsageTracker,
    normalize_stream_chunk,
)
from delve_anything.schemas.recovery import RecoveryEvent
from delve_anything.schemas.research_plan import ResearchPlan, ResearchTask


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


def test_normalize_stream_chunk_tracks_recon_rounds_subagents_and_citations() -> None:
    seen_ids: set[str] = set()
    tracker = StreamProgressTracker()
    branch_a = ("supervisor_graph:1", "run_researcher:a")

    recon_query_events = normalize_stream_chunk(
        "updates",
        {"create_recon_queries": {"recon_queries": ["q1", "q2"]}},
        seen_recovery_ids=seen_ids,
        progress_tracker=tracker,
    )
    recon_done_events = normalize_stream_chunk(
        "updates",
        {"run_recon_search": {"landscape_context": "<landscape/>"}},
        seen_recovery_ids=seen_ids,
        progress_tracker=tracker,
    )
    dispatch_events = normalize_stream_chunk(
        "updates",
        {
            "supervise_research": {
                "supervisor_messages": [
                    AIMessage(
                        content="",
                        tool_calls=[
                            {
                                "id": "call_a",
                                "name": "ConductResearch",
                                "args": {"task_id": "arch", "research_topic": "Compare arch"},
                            },
                            {
                                "id": "call_b",
                                "name": "ConductResearch",
                                "args": {"task_id": "bench", "research_topic": "Compare bench"},
                            },
                        ],
                    )
                ]
            }
        },
        seen_recovery_ids=seen_ids,
        progress_tracker=tracker,
    )
    subagent_progress = normalize_stream_chunk(
        "custom",
        {
            "type": "progress",
            "stage": "research",
            "node": "conduct_research",
            "message": "Planning next search...",
            "task_id": "arch",
        },
        seen_recovery_ids=seen_ids,
        progress_tracker=tracker,
        namespace=branch_a,
    )
    tagged_search = normalize_stream_chunk(
        "updates",
        {
            "conduct_research": {
                "researcher_messages": [
                    AIMessage(
                        content="",
                        tool_calls=[
                            {"id": "s1", "name": "tavily_search", "args": {"query": "diff llm"}}
                        ],
                    )
                ]
            }
        },
        seen_recovery_ids=seen_ids,
        progress_tracker=tracker,
        namespace=branch_a,
    )
    first_finish = normalize_stream_chunk(
        "updates",
        {
            "run_researcher": {
                "compressed_researches": [("Compare arch", "findings")],
                "supervisor_messages": [
                    ToolMessage(content="## Task `arch`\n\nfindings", tool_call_id="call_a")
                ],
            }
        },
        seen_recovery_ids=seen_ids,
        progress_tracker=tracker,
    )
    second_failed = normalize_stream_chunk(
        "updates",
        {
            "run_researcher": {
                "supervisor_messages": [
                    ToolMessage(content="timeout", tool_call_id="call_b", status="error")
                ],
            }
        },
        seen_recovery_ids=seen_ids,
        progress_tracker=tracker,
    )
    complete_events = normalize_stream_chunk(
        "updates",
        {
            "supervise_research": {
                "supervisor_messages": [
                    AIMessage(
                        content="",
                        tool_calls=[{"id": "call_done", "name": "ResearchComplete", "args": {}}],
                    )
                ]
            }
        },
        seen_recovery_ids=seen_ids,
        progress_tracker=tracker,
    )
    draft_events = normalize_stream_chunk(
        "updates",
        {
            "write_report": {
                "draft_report": "draft",
                "allowed_sources_by_id": {"s1": object(), "s2": object()},
            }
        },
        seen_recovery_ids=seen_ids,
        progress_tracker=tracker,
    )
    review_events = normalize_stream_chunk(
        "updates",
        {
            "review_report": {
                "final_report": "# Report\n\nBody [1][2].\n\n## Sources\n\n- [1] A\n- [2] B\n",
                "run_status": "partial",
            }
        },
        seen_recovery_ids=seen_ids,
        progress_tracker=tracker,
    )

    assert len(recon_query_events) == 2
    assert recon_done_events[0].message == "Recon complete (2 searches)"
    assert dispatch_events[0].symbol == "→"
    assert dispatch_events[0].message == "Round 1 · sent 2 sub-agents (arch, bench)"
    assert subagent_progress[0].kind == "progress"
    assert subagent_progress[0].message == "2 sub-agents out hunting sources..."
    assert subagent_progress[1].kind == "verbose"
    assert subagent_progress[1].task_id == "arch"
    assert tagged_search[0].task_id == "arch"
    assert tagged_search[0].message == 'searching: "diff llm"'
    assert first_finish[0].message == "arch checked in (1/2)"
    assert first_finish[1].kind == "progress"
    assert first_finish[1].message == "1 sub-agent wrapping up..."
    assert second_failed == ()
    assert complete_events[0].message == "Research wrapped · 1 of 2 tasks verified"
    assert draft_events[0].message == "First draft written (2 sources)"
    assert (
        review_events[0].message
        == "Report verified & citations polished (2 cited · with limitations note)"
    )


def test_normalize_stream_chunk_handles_lifecycle_events_and_deduplicates_updates() -> None:
    seen_ids: set[str] = set()
    tracker = StreamProgressTracker()

    recon_planned = normalize_stream_chunk(
        "custom",
        {
            "type": "lifecycle",
            "stage": "scoping",
            "node": "create_recon_queries",
            "event": "recon_planned",
            "data": {"queries": ["q1", "q2"]},
        },
        seen_recovery_ids=seen_ids,
        progress_tracker=tracker,
    )
    recon_done = normalize_stream_chunk(
        "custom",
        {
            "type": "lifecycle",
            "stage": "scoping",
            "node": "run_recon_search",
            "event": "recon_completed",
            "data": {"count": 2},
        },
        seen_recovery_ids=seen_ids,
        progress_tracker=tracker,
    )
    dispatched = normalize_stream_chunk(
        "custom",
        {
            "type": "lifecycle",
            "stage": "supervision",
            "node": "delegate_research",
            "event": "tasks_dispatched",
            "data": {"tasks": [{"task_id": "arch", "topic": "Compare arch"}]},
        },
        seen_recovery_ids=seen_ids,
        progress_tracker=tracker,
    )
    search_queries = normalize_stream_chunk(
        "custom",
        {
            "type": "lifecycle",
            "stage": "research",
            "node": "run_research_tools",
            "event": "search_queries",
            "task_id": "arch",
            "data": {"queries": ["masked diffusion"]},
        },
        seen_recovery_ids=seen_ids,
        progress_tracker=tracker,
    )
    task_finished = normalize_stream_chunk(
        "custom",
        {
            "type": "lifecycle",
            "stage": "research",
            "node": "run_researcher",
            "event": "task_finished",
            "task_id": "arch",
            "data": {"has_findings": True},
        },
        seen_recovery_ids=seen_ids,
        progress_tracker=tracker,
    )
    duplicate_update = normalize_stream_chunk(
        "updates",
        {"run_researcher": {"compressed_researches": [("Compare arch", "findings")]}},
        seen_recovery_ids=seen_ids,
        progress_tracker=tracker,
    )
    research_done = normalize_stream_chunk(
        "custom",
        {
            "type": "lifecycle",
            "stage": "supervision",
            "node": "delegate_research",
            "event": "research_completed",
        },
        seen_recovery_ids=seen_ids,
        progress_tracker=tracker,
    )
    draft_written = normalize_stream_chunk(
        "custom",
        {
            "type": "lifecycle",
            "stage": "writing",
            "node": "write_report",
            "event": "draft_written",
            "data": {"source_count": 3},
        },
        seen_recovery_ids=seen_ids,
        progress_tracker=tracker,
    )

    assert len(recon_planned) == 2
    assert recon_done[0].message == "Recon complete (2 searches)"
    assert dispatched[0].message == "Round 1 · sent 1 sub-agent (arch)"
    assert search_queries[0].task_id == "arch"
    assert search_queries[0].message == 'searching: "masked diffusion"'
    assert task_finished[0].message == "arch checked in (1/1)"
    assert duplicate_update == ()
    assert research_done[0].message == "Research wrapped · 1 task verified"
    assert draft_written[0].message == "First draft written (3 sources)"

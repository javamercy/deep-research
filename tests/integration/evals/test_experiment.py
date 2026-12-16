"""Run once, score many: the experiment target stores full runs locally and returns compact outputs.

Baseline: APPROACH §2 "Run once, score many" and ROADMAP Phase 0 "Scoring on stored outputs".
"""

from __future__ import annotations

import json
from typing import TYPE_CHECKING, Any

import pytest
from evals.e2e import experiment
from evals.e2e.experiment import (
    OUTPUTS_SCHEMA,
    RunFileMissingError,
    compact_outputs,
    load_run,
    make_e2e_target,
    rescore_experiment,
)
from evals.e2e.search_cache import SearchCache
from tests.builders.configuration import build_configuration
from tests.integration.evals.test_e2e_target import _SOURCE_ID, _script_happy_path

if TYPE_CHECKING:
    from pathlib import Path

    from tests.doubles.chat_model import ScriptedChatModels
    from tests.doubles.tavily import ScriptedTavilyClient


async def test_target_runs_once_saves_full_run_and_returns_compact_outputs(
    *,
    chat_models: ScriptedChatModels,
    tavily_client: ScriptedTavilyClient,
    tmp_path: Path,
) -> None:
    _script_happy_path(chat_models, tavily_client)
    chat_models.script("clarification")
    runs_dir = tmp_path / "runs"
    target = make_e2e_target(
        configuration=build_configuration(max_researcher_tool_calls=1, allow_clarification=False),
        search_cache=SearchCache(root=tmp_path / "cache"),
        run_dir_name="exp-1",
        runs_dir=runs_dir,
    )

    outputs = await target(
        {"task_id": "trains", "question": "Compare the train routes.", "as_of": "2031-03-01"}
    )

    assert outputs["schema"] == OUTPUTS_SCHEMA
    assert outputs["error"] is None
    assert outputs["as_of"] == "2031-03-01"
    assert outputs["final_report"]
    assert outputs["citation_map"] == {"1": _SOURCE_ID}
    assert outputs["citation_map_verified"] is True
    assert [source["id"] for source in outputs["sources"]] == [_SOURCE_ID]
    assert outputs["search_cache"]["misses"] > 0
    assert outputs["run_file"].startswith("exp-1/trains__e2e-")
    # Compact outputs stay small: no steps, LLM calls or intermediate artefacts.
    assert not {"steps", "llm_calls", "artefacts", "final_state"} & outputs.keys()

    full = load_run(outputs, runs_dir=runs_dir)
    assert full["as_of"] == "2031-03-01"
    assert full["question"] == "Compare the train routes."
    assert full["artefacts"]["final_report"] == outputs["final_report"]
    assert json.dumps(outputs)  # LangSmith outputs must be JSON


def test_compact_outputs_accepts_older_run_files_and_unknown_costs() -> None:
    record: dict[str, Any] = {
        "as_of": "2026-12-15",
        "error": None,
        "artefacts": {"final_report": "# Report"},
        "sources": [{"id": "abcd1234", "url": "https://example.org", "title": "T", "x": 1}],
        "usage_by_node": {"a": {"cost_usd": 0.25}, "b": {"cost_usd": None}},
    }

    outputs = compact_outputs(record, run_file="smoke/old.json")

    assert outputs["search_cache"] is None
    assert outputs["total_cost_usd"] is None
    assert outputs["sources"] == [{"id": "abcd1234", "url": "https://example.org", "title": "T"}]
    record["usage_by_node"]["b"]["cost_usd"] = 0.5
    assert compact_outputs(record, run_file="smoke/old.json")["total_cost_usd"] == 0.75


def test_load_run_explains_missing_run_files(tmp_path: Path) -> None:
    with pytest.raises(RunFileMissingError, match="run_file"):
        load_run({"final_report": "x"}, runs_dir=tmp_path)
    with pytest.raises(RunFileMissingError, match=r"exp-1/gone\.json"):
        load_run({"run_file": "exp-1/gone.json"}, runs_dir=tmp_path)


async def test_rescore_passes_the_existing_experiment_as_target(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls: list[tuple[tuple[Any, ...], dict[str, Any]]] = []

    async def fake_aevaluate(*args: Any, **kwargs: Any) -> str:
        calls.append((args, kwargs))
        return "results"

    def no_error(outputs: dict[str, Any]) -> bool:
        return outputs["error"] is None

    monkeypatch.setattr(experiment, "aevaluate", fake_aevaluate)

    result = await rescore_experiment("e2e-baseline-v1-abc", evaluators=[no_error])

    assert result == "results"
    args, kwargs = calls[0]
    assert args == ("e2e-baseline-v1-abc",)
    # Wrapped with the failed-run guard, under the evaluator's own name.
    [wrapped] = kwargs["evaluators"]
    assert wrapped is not no_error
    assert wrapped.__name__ == "no_error"
    assert kwargs["max_concurrency"] == experiment.DEFAULT_SCORING_CONCURRENCY
    assert "data" not in kwargs
    assert "experiment_prefix" not in kwargs


class _ScriptedUserModel:
    """Stands in for Hy4 Flash: answers each simulated-user turn in order, with a cost."""

    def __init__(self, *replies: str) -> None:
        self.replies = list(replies)
        self.prompts: list[str] = []

    async def ainvoke(self, messages: Any, config: Any = None, **kwargs: Any) -> Any:
        from uuid import uuid4

        from langchain_core.messages import AIMessage
        from langchain_core.outputs import ChatGeneration, LLMResult

        self.prompts.append(str(messages[-1].content))
        message = AIMessage(
            content=self.replies.pop(0),
            usage_metadata={"input_tokens": 150, "output_tokens": 5, "total_tokens": 155},
            response_metadata={"cost": 0.00007},
        )
        for callback in (config or {}).get("callbacks") or []:
            await callback.on_llm_end(
                LLMResult(generations=[[ChatGeneration(message=message)]]), run_id=uuid4()
            )
        return message


async def test_persona_task_gets_its_answer_from_the_simulated_user(
    *,
    chat_models: ScriptedChatModels,
    tavily_client: ScriptedTavilyClient,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from evals.simulated_user import SimulatedUser

    _script_happy_path(chat_models, tavily_client)
    user_model = _ScriptedUserModel("Japan.")
    built: list[SimulatedUser] = []

    def build_user(**kwargs: Any) -> SimulatedUser:
        user = SimulatedUser(**kwargs, model=user_model)  # type: ignore[arg-type]
        built.append(user)
        return user

    monkeypatch.setattr(experiment, "SimulatedUser", build_user)
    runs_dir = tmp_path / "runs"
    target = make_e2e_target(
        configuration=build_configuration(max_researcher_tool_calls=1),
        search_cache=SearchCache(root=tmp_path / "cache"),
        run_dir_name="exp-1",
        runs_dir=runs_dir,
    )

    outputs = await target(
        {
            "task_id": "trains",
            "question": "Compare the train routes.",
            "as_of": "2031-03-01",
            "persona": {"hidden_facts": ["I live in Japan."], "answer_style": "Short."},
        }
    )

    assert outputs["error"] is None
    assert outputs["clarification_turns"] == [{"question": "Which country?", "answer": "Japan."}]
    assert outputs["sim_user_cost_usd"] == pytest.approx(0.00007)
    assert outputs["simulated_user"]["replies"] == 1
    # The agent never sees the persona; only the simulated user's prompt has it.
    full = load_run(outputs, runs_dir=runs_dir)
    assert "I live in Japan." not in json.dumps(full["final_state"])
    assert "I live in Japan." in user_model.prompts[0]
    assert full["simulated_user"]["cost_usd"] == pytest.approx(0.00007)
    # Kept apart from agent cost: the simulated-user call is not an agent LLM call.
    assert all(call.get("cost_usd") != pytest.approx(0.00007) for call in full["llm_calls"])
    assert "simulated_user" not in full["usage_by_node"]


async def test_task_without_persona_gets_the_fixed_reply_and_no_model_call(
    *,
    chat_models: ScriptedChatModels,
    tavily_client: ScriptedTavilyClient,
    tmp_path: Path,
) -> None:
    from evals.simulated_user import NO_DETAILS_REPLY

    _script_happy_path(chat_models, tavily_client)
    target = make_e2e_target(
        configuration=build_configuration(max_researcher_tool_calls=1),
        search_cache=SearchCache(root=tmp_path / "cache"),
        run_dir_name="exp-1",
        runs_dir=tmp_path / "runs",
    )

    outputs = await target(
        {"task_id": "trains", "question": "Compare the train routes.", "as_of": "2031-03-01"}
    )

    assert outputs["error"] is None
    assert outputs["clarification_turns"] == [
        {"question": "Which country?", "answer": NO_DETAILS_REPLY}
    ]
    assert outputs["sim_user_cost_usd"] == 0.0
    assert outputs["simulated_user"]["has_persona"] is False


async def test_persona_turn_cap_reaches_the_task_run(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from evals.e2e.target import E2ERun

    seen: dict[str, Any] = {}

    async def fake_run(question: str, **kwargs: Any) -> E2ERun:
        seen.update(kwargs)
        return E2ERun(
            schema_version="x",
            thread_id="e2e-1",
            question=question,
            as_of="2031-03-01",
            started_at="t",
        )

    monkeypatch.setattr(experiment, "run_e2e_task", fake_run)
    target = make_e2e_target(
        configuration=build_configuration(),
        search_cache=None,
        run_dir_name="exp-1",
        runs_dir=tmp_path / "runs",
    )

    await target(
        {
            "task_id": "t",
            "question": "q",
            "as_of": "2031-03-01",
            "persona": {"hidden_facts": ["f"], "answer_style": "s", "max_turns": 1},
        }
    )

    assert seen["max_clarification_turns"] == 1
    assert seen["answer_clarification"].persona.max_turns == 1

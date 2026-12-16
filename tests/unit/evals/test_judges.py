"""Judge plumbing: pinned model, binary verdict, versioned prompts, own concurrency, cost.

Spec: docs/evals/APPROACH.md §2 (judge), §6 (one criterion per judge), §7 (separation).
"""

from __future__ import annotations

import asyncio
import json
import subprocess
import sys
import types
from typing import TYPE_CHECKING, Any
from uuid import uuid4

import pytest
from evals import judges
from evals.configuration import EvalConfiguration
from evals.judges import (
    DATA_NOT_INSTRUCTIONS,
    REQUIRED_SECTIONS,
    Judge,
    JudgePrompt,
    JudgeResult,
    JudgeUsage,
    JudgeVerdict,
    check_prompt_lock,
    check_prompt_structure,
    collect_judge_prompts,
    judge_llm_config,
    lock_entries,
    read_lock,
    update_lock,
)
from evals.llm_usage import UsageCallback
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage
from langchain_core.outputs import ChatGeneration, LLMResult
from langchain_core.runnables import Runnable

if TYPE_CHECKING:
    from pathlib import Path

    from langchain_core.runnables import RunnableConfig

GROUNDED = JudgePrompt(
    name="groundedness",
    version=1,
    system="Criterion: every claim in the sentence is supported by the source.",
    user_template="<sentence>{sentence}</sentence>\n<source>{source}</source>",
)


def _llm_result(
    *,
    cost: float | None,
    input_tokens: int = 100,
    output_tokens: int = 20,
    cache_read: int = 0,
    cache_creation: int = 0,
) -> LLMResult:
    message = AIMessage(
        content="{}",
        usage_metadata={
            "input_tokens": input_tokens,
            "output_tokens": output_tokens,
            "total_tokens": input_tokens + output_tokens,
            "input_token_details": {
                "cache_read": cache_read,
                "cache_creation": cache_creation,
            },
            "output_token_details": {"reasoning": 5},
        },
        response_metadata={} if cost is None else {"cost": cost},
    )
    return LLMResult(generations=[[ChatGeneration(message=message)]])


class _FakeJudgeModel(Runnable[Any, JudgeVerdict]):
    """Returns a fixed verdict and reports each call's usage to the callbacks it is given."""

    def __init__(
        self,
        verdict: JudgeVerdict,
        *,
        costs: tuple[float | None, ...] = (0.001,),
        delay_s: float = 0.0,
    ) -> None:
        self.verdict = verdict
        self.costs = costs
        self.delay_s = delay_s
        self.calls: list[tuple[Any, RunnableConfig | None]] = []
        self.in_flight = 0
        self.max_in_flight = 0

    def invoke(
        self, input: Any, config: RunnableConfig | None = None, **kwargs: Any
    ) -> JudgeVerdict:
        raise NotImplementedError

    async def ainvoke(
        self, input: Any, config: RunnableConfig | None = None, **kwargs: Any
    ) -> JudgeVerdict:
        self.calls.append((input, config))
        self.in_flight += 1
        self.max_in_flight = max(self.max_in_flight, self.in_flight)
        try:
            await asyncio.sleep(self.delay_s)
            for callback in (config or {}).get("callbacks") or []:
                for cost in self.costs:
                    await callback.on_llm_end(_llm_result(cost=cost), run_id=uuid4())
            return self.verdict
        finally:
            self.in_flight -= 1


PASS = JudgeVerdict(evidence="rose 4%", reasoning="The source says 4%.", verdict="pass")
FAIL = JudgeVerdict(evidence="none", reasoning="The source never says this.", verdict="fail")


# --- model settings ---------------------------------------------------------


def test_judge_is_haiku_pinned_to_anthropic_without_fallbacks_and_strict_json() -> None:
    config = judge_llm_config()

    assert config.model == "openrouter:anthropic/claude-haiku-5.5"
    assert config.provider_kwargs["openrouter_provider"] == {
        "order": ["anthropic"],
        "allow_fallbacks": False,
        "require_parameters": True,
    }
    assert config.fallback_models == ()
    assert config.reasoning_effort == "low"
    assert config.structured_output_kwargs == {"method": "json_schema", "strict": True}


def test_judge_config_can_swap_to_the_runner_up() -> None:
    config = judge_llm_config(model="openrouter:z-ai/glm-5.3-flash", provider="hyperbolic/bf16")

    assert config.model == "openrouter:z-ai/glm-5.3-flash"
    assert config.provider_kwargs["openrouter_provider"]["order"] == ["hyperbolic/bf16"]


def test_old_eval_configuration_uses_the_same_pinned_judge() -> None:
    assert EvalConfiguration().scoping_judge_llm_config == judge_llm_config()


# --- prompts ----------------------------------------------------------------


def test_prompt_renders_system_with_data_rule_and_fills_every_field() -> None:
    messages = GROUNDED.render(sentence="Sales rose 4%.", source="Sales rose 4% in Q3.")

    assert isinstance(messages[0], SystemMessage)
    assert isinstance(messages[1], HumanMessage)
    assert messages[0].content.endswith(
        f"\n\n<data_boundaries>\n{DATA_NOT_INSTRUCTIONS}\n</data_boundaries>"
    )
    assert messages[1].content == (
        "<sentence>Sales rose 4%.</sentence>\n<source>Sales rose 4% in Q3.</source>"
    )
    assert GROUNDED.fields == ("sentence", "source")


@pytest.mark.parametrize(
    "values",
    [
        pytest.param({"sentence": "s"}, id="missing"),
        pytest.param({"sentence": "s", "source": "x", "extra": "y"}, id="unexpected"),
    ],
)
def test_prompt_rejects_missing_or_unexpected_fields(values: dict[str, str]) -> None:
    with pytest.raises(ValueError, match=r"missing fields|unexpected fields"):
        GROUNDED.render(**values)


@pytest.mark.parametrize(
    ("kwargs", "match"),
    [
        pytest.param({"name": " "}, "name", id="empty-name"),
        pytest.param({"version": 0}, "version", id="version-zero"),
        pytest.param({"user_template": "no fields"}, "no fields", id="no-fields"),
    ],
)
def test_prompt_rejects_bad_definitions(kwargs: dict[str, Any], match: str) -> None:
    base: dict[str, Any] = {
        "name": "c",
        "version": 1,
        "system": "Criterion.",
        "user_template": "<x>{x}</x>",
    }
    with pytest.raises(ValueError, match=match):
        JudgePrompt(**{**base, **kwargs})


def test_fingerprint_tracks_text_but_not_version() -> None:
    reworded = JudgePrompt(
        name=GROUNDED.name,
        version=GROUNDED.version,
        system=GROUNDED.system + " Numbers must match exactly.",
        user_template=GROUNDED.user_template,
    )
    new_template = JudgePrompt(
        name=GROUNDED.name,
        version=GROUNDED.version,
        system=GROUNDED.system,
        user_template="<claim>{sentence}</claim>\n<source>{source}</source>",
    )
    bumped = JudgePrompt(
        name=GROUNDED.name,
        version=2,
        system=GROUNDED.system,
        user_template=GROUNDED.user_template,
    )

    assert reworded.fingerprint != GROUNDED.fingerprint
    assert new_template.fingerprint != GROUNDED.fingerprint
    assert bumped.fingerprint == GROUNDED.fingerprint
    assert GROUNDED.label == f"groundedness@v1:{GROUNDED.fingerprint}"


def test_render_cached_marks_system_and_optional_cached_user_prefix() -> None:
    single = GROUNDED.render_cached(sentence="Sales rose 4%.", source="Sales rose 4%.")
    assert single[0].content == [
        {
            "type": "text",
            "text": GROUNDED.system_message,
            "cache_control": {"type": "ephemeral"},
        }
    ]
    assert (
        single[1].content == "<sentence>Sales rose 4%.</sentence>\n<source>Sales rose 4%.</source>"
    )

    split = JudgePrompt(
        name="req_check",
        version=1,
        system="Criterion.",
        cached_user_template="<plan>{plan}</plan>",
        user_template="<requirement>{requirement}</requirement>",
    )
    cached_msgs = split.render_cached(plan="Task 1", requirement="Covers X.")
    plain_msgs = split.render(plan="Task 1", requirement="Covers X.")

    assert split.fields == ("plan", "requirement")
    assert cached_msgs[0].content == [
        {"type": "text", "text": split.system_message, "cache_control": {"type": "ephemeral"}}
    ]
    assert cached_msgs[1].content == [
        {"type": "text", "text": "<plan>Task 1</plan>", "cache_control": {"type": "ephemeral"}},
        {"type": "text", "text": "<requirement>Covers X.</requirement>"},
    ]
    assert plain_msgs[0].content == split.system_message
    assert plain_msgs[1].content == "<plan>Task 1</plan>\n\n<requirement>Covers X.</requirement>"

    changed_prefix = JudgePrompt(
        name="req_check",
        version=1,
        system="Criterion.",
        cached_user_template="<research_plan>{plan}</research_plan>",
        user_template="<requirement>{requirement}</requirement>",
    )
    assert changed_prefix.fingerprint != split.fingerprint


def test_cached_judge_messages_survive_openrouter_sdk_wire_serialization() -> None:
    from langchain_openrouter import ChatOpenRouter
    from openrouter.components import ChatRequest
    from openrouter.utils import serializers

    prompt = JudgePrompt(
        name="req_check",
        version=1,
        system="Criterion.",
        cached_user_template="<plan>{plan}</plan>",
        user_template="<requirement>{requirement}</requirement>",
    )
    llm = ChatOpenRouter(model="anthropic/claude-haiku-5.5", openrouter_api_key="test-key")
    messages = prompt.render_cached(plan="Task 1", requirement="Covers X.")
    msg_dicts, params = llm._create_message_dicts(messages, stop=None)

    wire = json.loads(
        serializers.marshal_json(
            ChatRequest.model_validate({"messages": msg_dicts, **params}), ChatRequest
        )
    )

    assert wire["messages"][0]["content"][0]["cache_control"] == {"type": "ephemeral"}
    assert wire["messages"][1]["content"][0]["cache_control"] == {"type": "ephemeral"}
    assert "cache_control" not in wire["messages"][1]["content"][1]


async def test_judge_enables_cache_control_for_anthropic_and_skips_it_for_other_models() -> None:
    haiku_model = _FakeJudgeModel(PASS)
    haiku_judge = Judge(model=haiku_model)
    await haiku_judge.judge(GROUNDED, sentence="s", source="x")

    glm_model = _FakeJudgeModel(PASS)
    glm_judge = Judge(
        llm_config=judge_llm_config(
            model="openrouter:z-ai/glm-5.3-flash", provider="hyperbolic/bf16"
        ),
        model=glm_model,
    )
    await glm_judge.judge(GROUNDED, sentence="s", source="x")

    assert haiku_judge.prompt_caching is True
    assert isinstance(haiku_model.calls[0][0][0].content, list)
    assert haiku_model.calls[0][0][0].content[0]["cache_control"] == {"type": "ephemeral"}
    assert glm_judge.prompt_caching is False
    assert isinstance(glm_model.calls[0][0][0].content, str)


async def test_usage_callback_and_feedback_record_cache_token_details() -> None:
    callback = UsageCallback()

    await callback.on_llm_end(
        _llm_result(cost=0.001, input_tokens=900, cache_read=750, cache_creation=100),
        run_id=uuid4(),
    )

    assert callback.usage.cache_read_tokens == 750
    assert callback.usage.cache_creation_tokens == 100
    feedback = JudgeResult(
        prompt=GROUNDED, model="m", verdict=PASS, usage=callback.usage
    ).to_evaluation_result()
    assert feedback.extra is not None
    assert feedback.extra["judge_cache_read_tokens"] == 750
    assert feedback.extra["judge_cache_creation_tokens"] == 100


# --- judging ------------------------------------------------------------------


async def test_judge_returns_verdict_with_cost_and_traces_prompt_label() -> None:
    model = _FakeJudgeModel(PASS, costs=(0.0012,))
    judge = Judge(model=model)

    result = await judge.judge(GROUNDED, sentence="Sales rose 4%.", source="Sales rose 4%.")

    assert result.passed is True
    assert result.usage.calls == 1
    assert result.usage.total_cost_usd == pytest.approx(0.0012)
    assert result.usage.input_tokens == 100
    assert result.usage.reasoning_tokens == 5
    _, config = model.calls[0]
    assert config is not None
    assert config["run_name"] == "judge:groundedness"
    assert config["metadata"]["judge_prompt"] == GROUNDED.label


async def test_judge_sums_cost_over_retries_and_unknown_cost_stays_unknown() -> None:
    retried = await Judge(model=_FakeJudgeModel(PASS, costs=(0.001, 0.002))).judge(
        GROUNDED, sentence="s", source="x"
    )
    unknown = await Judge(model=_FakeJudgeModel(PASS, costs=(0.001, None))).judge(
        GROUNDED, sentence="s", source="x"
    )

    assert retried.usage.calls == 2
    assert retried.usage.total_cost_usd == pytest.approx(0.003)
    assert unknown.usage.total_cost_usd is None


async def test_failed_call_makes_cost_unknown() -> None:
    callback = UsageCallback()

    await callback.on_llm_end(_llm_result(cost=0.001), run_id=uuid4())
    await callback.on_llm_error(RuntimeError("503"), run_id=uuid4())

    assert callback.usage.calls == 2
    assert callback.usage.failed_calls == 1
    assert callback.usage.total_cost_usd is None


async def test_judge_has_its_own_concurrency_limit() -> None:
    model = _FakeJudgeModel(PASS, delay_s=0.01)
    judge = Judge(model=model, max_concurrency=2)

    await asyncio.gather(*(judge.judge(GROUNDED, sentence=str(i), source="x") for i in range(6)))

    assert model.max_in_flight == 2


def test_judge_rejects_zero_concurrency() -> None:
    with pytest.raises(ValueError, match="max_concurrency"):
        Judge(model=_FakeJudgeModel(PASS), max_concurrency=0)


async def test_judge_propagates_model_errors_so_langsmith_records_an_evaluator_error() -> None:
    class _Broken(_FakeJudgeModel):
        async def ainvoke(self, input: Any, config: Any = None, **kwargs: Any) -> JudgeVerdict:
            raise RuntimeError("judge down")

    with pytest.raises(RuntimeError, match="judge down"):
        await Judge(model=_Broken(PASS)).judge(GROUNDED, sentence="s", source="x")


@pytest.mark.parametrize(("verdict", "score"), [(PASS, 1), (FAIL, 0)])
def test_result_becomes_feedback_with_judge_details_and_no_error_flag(
    verdict: JudgeVerdict, score: int
) -> None:
    usage = JudgeUsage(calls=1, input_tokens=100, output_tokens=20, cost_usd=0.001)
    result = JudgeResult(prompt=GROUNDED, model="m", verdict=verdict, usage=usage)

    feedback = result.to_evaluation_result()

    assert feedback.key == "groundedness"
    assert feedback.score == score
    assert feedback.value == verdict.verdict
    assert feedback.comment is not None
    assert feedback.comment.startswith(f"[{verdict.verdict.upper()}]")
    assert verdict.evidence in feedback.comment
    assert feedback.extra is not None
    assert feedback.extra["judge_prompt"] == GROUNDED.label
    assert feedback.extra["judge_cost_usd"] == pytest.approx(0.001)
    assert "error" not in feedback.extra


def test_metadata_records_model_provider_and_prompt_labels() -> None:
    judge = Judge(model=_FakeJudgeModel(PASS), max_concurrency=3)
    other = JudgePrompt(name="citation_support", version=2, system="S.", user_template="<c>{c}</c>")

    meta = judge.metadata([GROUNDED, other])

    assert meta["model"] == "openrouter:anthropic/claude-haiku-5.5"
    assert meta["openrouter_provider"]["order"] == ["anthropic"]
    assert meta["reasoning_effort"] == "low"
    assert meta["max_concurrency"] == 3
    assert meta["prompt_caching"] is True
    assert meta["prompts"] == sorted([GROUNDED.label, other.label])
    json.dumps(meta)  # goes into experiment metadata


# --- registry and lock file --------------------------------------------------------


def _module(**prompts: JudgePrompt) -> types.ModuleType:
    module = types.ModuleType("fake_prompts")
    for attr, prompt in prompts.items():
        setattr(module, attr, prompt)
    module.NOT_A_PROMPT = "ignored"  # type: ignore[attr-defined]
    return module


def test_collect_finds_prompts_and_rejects_duplicate_names() -> None:
    assert collect_judge_prompts(_module(GROUNDED=GROUNDED)) == {"groundedness": GROUNDED}

    twin = JudgePrompt(name="groundedness", version=1, system="Other.", user_template="<x>{x}</x>")
    with pytest.raises(ValueError, match="groundedness"):
        collect_judge_prompts(_module(A=GROUNDED, B=twin))


def test_collect_reads_several_modules_and_rejects_a_name_used_in_two() -> None:
    other = JudgePrompt(name="relevance", version=1, system="Other.", user_template="<x>{x}</x>")
    assert collect_judge_prompts(_module(A=GROUNDED), _module(B=other)) == {
        "groundedness": GROUNDED,
        "relevance": other,
    }

    twin = JudgePrompt(name="groundedness", version=1, system="Other.", user_template="<x>{x}</x>")
    with pytest.raises(ValueError, match="groundedness"):
        collect_judge_prompts(_module(A=GROUNDED), _module(B=twin))


def test_every_listed_prompt_module_is_a_suite_folder_module() -> None:
    assert judges.JUDGE_PROMPT_MODULES == ("evals.plan.judge_prompts", "evals.writer.judge_prompts")
    for name in judges.JUDGE_PROMPT_MODULES:
        assert name.startswith("evals.") and name.endswith(".judge_prompts")


def test_lock_round_trip_and_every_drift_is_reported(tmp_path: Path) -> None:
    lock_path = tmp_path / "lock.json"
    prompts = {"groundedness": GROUNDED}
    update_lock(prompts, lock_path)
    lock = read_lock(lock_path)

    edited = JudgePrompt(
        name="groundedness", version=1, system="Changed.", user_template=GROUNDED.user_template
    )
    bumped = JudgePrompt(
        name="groundedness", version=2, system="Changed.", user_template=GROUNDED.user_template
    )
    lowered = JudgePrompt(
        name="groundedness", version=1, system="Changed.", user_template=GROUNDED.user_template
    )

    assert check_prompt_lock(prompts, lock) == []
    assert "Bump the version" in check_prompt_lock({"groundedness": edited}, lock)[0]
    assert "Run --update-lock" in check_prompt_lock({"groundedness": bumped}, lock)[0]
    assert "not in the lock file" in check_prompt_lock({"new": GROUNDED}, {})[0]
    assert "not in code" in check_prompt_lock({}, lock)[0]
    update_lock({"groundedness": bumped}, lock_path)
    assert (
        "version went down" in check_prompt_lock({"groundedness": lowered}, read_lock(lock_path))[0]
    )


def test_update_lock_refuses_text_change_without_version_bump(tmp_path: Path) -> None:
    lock_path = tmp_path / "lock.json"
    update_lock({"groundedness": GROUNDED}, lock_path)
    edited = JudgePrompt(
        name="groundedness", version=1, system="Changed.", user_template=GROUNDED.user_template
    )

    with pytest.raises(ValueError, match="Bump it first"):
        update_lock({"groundedness": edited}, lock_path)
    assert read_lock(lock_path)["groundedness"]["fingerprint"] == GROUNDED.fingerprint


def test_repository_judge_prompts_match_the_lock_file() -> None:
    # Fails when a prompt in any `JUDGE_PROMPT_MODULES` module changes without a version bump.
    assert check_prompt_lock(collect_judge_prompts(), read_lock()) == []


def test_cli_check_passes_on_the_repository(capsys: pytest.CaptureFixture[str]) -> None:
    assert judges.main(["--check"]) == 0
    assert "OK" in capsys.readouterr().out


def test_cli_run_as_a_script_sees_the_repository_prompts() -> None:
    # As `python -m evals.judges` the file is `__main__`; it must still find the
    # prompts in the suite modules (which import `JudgePrompt` from `evals.judges`).
    completed = subprocess.run(
        [sys.executable, "-m", "evals.judges", "--check"],
        capture_output=True,
        text=True,
        check=False,
    )

    assert completed.returncode == 0, completed.stdout + completed.stderr
    assert f"OK: {len(collect_judge_prompts())} judge prompt(s)" in completed.stdout
    assert len(collect_judge_prompts()) > 0


def test_shared_rule_has_no_typos() -> None:
    assert DATA_NOT_INSTRUCTIONS.endswith(
        "Judge only the single criterion above, and answer with the requested JSON."
    )


def test_system_and_user_messages_are_stripped_of_outer_blank_lines() -> None:
    prompt = JudgePrompt(
        name="spaced",
        version=1,
        system="\n<role>\nJudge.\n</role>\n\n",
        user_template="\nJudge this.\n\n<x>\n{x}\n</x>\n",
    )

    system, user = prompt.render(x="value")

    assert system.content.startswith("<role>")
    assert user.content == "Judge this.\n\n<x>\nvalue\n</x>"


def test_structure_check_names_every_missing_section() -> None:
    full = "\n".join(f"<{tag}>\ntext\n</{tag}>" for tag in REQUIRED_SECTIONS)
    complete = JudgePrompt(name="complete", version=1, system=full, user_template="<x>{x}</x>")
    unclosed = JudgePrompt(
        name="unclosed",
        version=1,
        system=full.replace("</examples>", ""),
        user_template="<x>{x}</x>",
    )

    assert complete.missing_sections == ()
    assert GROUNDED.missing_sections == REQUIRED_SECTIONS
    assert unclosed.missing_sections == ("examples",)
    assert check_prompt_structure({"complete": complete, "unclosed": unclosed}) == [
        "unclosed: system prompt has no <examples> section."
    ]


def test_repository_judge_prompts_have_every_section() -> None:
    assert check_prompt_structure(collect_judge_prompts()) == []


def test_cli_check_fails_on_a_prompt_without_sections(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setattr(judges, "collect_judge_prompts", lambda: {"groundedness": GROUNDED})
    monkeypatch.setattr(judges, "read_lock", lambda: lock_entries({"groundedness": GROUNDED}))

    assert judges.main(["--check"]) == 1
    assert "groundedness: system prompt has no <role> section." in capsys.readouterr().out

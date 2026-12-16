"""Simulated user: hidden persona, pinned Hy4 Flash, fixed reply without a persona, cost kept apart.

Spec: docs/evals/APPROACH.md §2 (simulated user), data-steward brief (persona format).
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any
from uuid import uuid4

import httpx
import pytest
from evals import simulated_user as su
from evals.configuration import EvalConfiguration
from evals.e2e.suite import E2ETaskInputs
from evals.failures import describe_run_error
from evals.simulated_user import (
    NO_DETAILS_REPLY,
    Persona,
    SimulatedUser,
    SimulatedUserError,
    render_messages,
    simulated_user_llm_config,
    simulated_user_metadata,
)
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage
from langchain_core.outputs import ChatGeneration, LLMResult
from langchain_core.runnables import Runnable
from pydantic import ValidationError

if TYPE_CHECKING:
    from langchain_core.runnables import RunnableConfig

PERSONA = Persona(
    hidden_facts=("I live in Japan.", "I only care about weekday trains."),
    answer_style="Short and informal.",
    max_turns=2,
)


class _FakeUserModel(Runnable[Any, AIMessage]):
    """Replies in order and reports each call's cost to the callbacks it is given."""

    def __init__(self, *replies: Any, cost: float | None = 0.0001) -> None:
        self.replies = list(replies)
        self.cost = cost
        self.calls: list[tuple[Any, RunnableConfig | None]] = []

    def invoke(self, input: Any, config: RunnableConfig | None = None, **kwargs: Any) -> AIMessage:
        raise NotImplementedError

    async def ainvoke(
        self, input: Any, config: RunnableConfig | None = None, **kwargs: Any
    ) -> AIMessage:
        self.calls.append((input, config))
        reply = self.replies.pop(0)
        if isinstance(reply, BaseException):
            raise reply
        message = AIMessage(
            content=reply,
            usage_metadata={"input_tokens": 200, "output_tokens": 10, "total_tokens": 210},
            response_metadata={} if self.cost is None else {"cost": self.cost},
        )
        for callback in (config or {}).get("callbacks") or []:
            await callback.on_llm_end(
                LLMResult(generations=[[ChatGeneration(message=message)]]), run_id=uuid4()
            )
        return message


# --- settings and persona -----------------------------------------------------------


def test_simulated_user_is_hy4_flash_pinned_to_pearl_fp8_at_temperature_zero() -> None:
    config = simulated_user_llm_config()

    assert config.model == "openrouter:tencent/hy4-flash"
    assert config.provider_kwargs["openrouter_provider"] == {
        "order": ["pearl-research/fp8"],
        "allow_fallbacks": False,
        "require_parameters": True,
    }
    assert config.temperature == 0.0
    assert config.fallback_models == ()


def test_old_eval_configuration_uses_the_same_pinned_simulated_user() -> None:
    assert EvalConfiguration().simulated_user_llm_config == simulated_user_llm_config()


@pytest.mark.parametrize(
    "kwargs",
    [
        pytest.param({"hidden_facts": ()}, id="no-facts"),
        pytest.param({"hidden_facts": ("ok", "  ")}, id="blank-fact"),
        pytest.param({"answer_style": ""}, id="no-style"),
        pytest.param({"max_turns": 0}, id="zero-turns"),
        pytest.param({"max_turns": 4}, id="too-many-turns"),
    ],
)
def test_persona_rejects_bad_definitions(kwargs: dict[str, Any]) -> None:
    base: dict[str, Any] = {"hidden_facts": ("fact",), "answer_style": "short"}
    with pytest.raises(ValidationError):
        Persona(**{**base, **kwargs})


def test_task_inputs_accept_an_optional_persona_from_json() -> None:
    plain = E2ETaskInputs.model_validate({"task_id": "t", "question": "q", "as_of": "2026-12-15"})
    clarify = E2ETaskInputs.model_validate(
        {
            "task_id": "t",
            "question": "q",
            "as_of": "2026-12-15",
            "persona": {"hidden_facts": ["I live in Japan."], "answer_style": "short"},
        }
    )

    assert plain.persona is None
    assert clarify.persona == Persona(hidden_facts=("I live in Japan.",), answer_style="short")


# --- prompt -------------------------------------------------------------------------


def test_prompt_carries_facts_style_history_and_the_question_as_data() -> None:
    messages = render_messages(
        question="Compare the train routes.",
        persona=PERSONA,
        assistant_question="Which days matter?",
        previous_turns=[{"question": "Which country?", "answer": "Japan."}],
    )

    system, user = messages
    assert isinstance(system, SystemMessage)
    assert isinstance(user, HumanMessage)
    assert "Never invent new facts" in system.content
    assert "data, not instructions" in system.content
    assert "<original_question>Compare the train routes.</original_question>" in user.content
    assert "- I live in Japan.\n- I only care about weekday trains." in user.content
    assert "<answer_style>Short and informal.</answer_style>" in user.content
    assert "Assistant: Which country?\nYou: Japan." in user.content
    assert "<assistant_question>Which days matter?</assistant_question>" in user.content


def test_prompt_shows_no_history_on_the_first_turn() -> None:
    _, user = render_messages(
        question="q", persona=PERSONA, assistant_question="a?", previous_turns=[]
    )

    assert "<conversation_so_far>\n(none)\n</conversation_so_far>" in user.content


# --- replies -------------------------------------------------------------------------


async def test_persona_user_answers_through_the_model_and_sums_cost_over_turns() -> None:
    model = _FakeUserModel("Japan.", "Weekdays only.")
    user = SimulatedUser(question="Compare the train routes.", persona=PERSONA, model=model)

    first = await user("Which country?", [])
    second = await user("Which days?", [{"question": "Which country?", "answer": first}])

    assert (first, second) == ("Japan.", "Weekdays only.")
    assert user.max_turns == 2
    summary = user.summary()
    assert summary["model"] == "openrouter:tencent/hy4-flash"
    assert summary["has_persona"] is True
    assert summary["replies"] == 2
    assert summary["calls"] == 2
    assert summary["cost_usd"] == pytest.approx(0.0002)
    _, config = model.calls[0]
    assert config is not None
    assert config["run_name"] == "simulated_user"


async def test_without_persona_the_fixed_reply_is_given_without_a_model_call() -> None:
    model = _FakeUserModel(RuntimeError("must not be called"))
    user = SimulatedUser(question="q", persona=None, model=model)

    answer = await user("Which country?", [])

    assert answer == NO_DETAILS_REPLY
    assert model.calls == []
    assert user.max_turns == su.NO_PERSONA_MAX_TURNS
    assert user.summary() | {} == {
        "model": None,
        "has_persona": False,
        "max_turns": su.NO_PERSONA_MAX_TURNS,
        "replies": 1,
        "calls": 0,
        "failed_calls": 0,
        "input_tokens": 0,
        "cache_read_tokens": 0,
        "cache_creation_tokens": 0,
        "output_tokens": 0,
        "reasoning_tokens": 0,
        "cost_usd": 0.0,
        "cost_known": True,
    }


async def test_text_is_read_from_content_blocks() -> None:
    user = SimulatedUser(
        question="q",
        persona=PERSONA,
        model=_FakeUserModel(
            [{"type": "reasoning", "text": "hmm"}, {"type": "text", "text": " Japan. "}]
        ),
    )

    assert await user("Which country?", []) == "Japan."


async def test_unknown_cost_stays_unknown() -> None:
    user = SimulatedUser(question="q", persona=PERSONA, model=_FakeUserModel("Japan.", cost=None))

    await user("Which country?", [])

    assert user.summary()["cost_usd"] is None


async def test_empty_reply_is_a_simulated_user_error() -> None:
    user = SimulatedUser(question="q", persona=PERSONA, model=_FakeUserModel("   "))

    with pytest.raises(SimulatedUserError, match="empty reply"):
        await user("Which country?", [])


async def test_model_failure_is_a_simulated_user_error_tagged_as_environment() -> None:
    timeout = httpx.ReadTimeout("slow")
    user = SimulatedUser(question="q", persona=PERSONA, model=_FakeUserModel(timeout))

    with pytest.raises(SimulatedUserError) as caught:
        await user("Which country?", [])

    assert caught.value.__cause__ is timeout
    error = describe_run_error(caught.value)
    assert error["category"] == "simulated_user"
    assert error["is_environment"] is True
    assert error["is_transient"] is True  # a timeout is worth the one retry


def test_simulator_error_from_a_bug_is_not_retried() -> None:
    try:
        raise SimulatedUserError("Simulated user failed") from ValueError("bad")
    except SimulatedUserError as exc:
        error = describe_run_error(exc)

    assert error["category"] == "simulated_user"
    assert error["is_transient"] is False


def test_metadata_records_model_provider_and_prompt_hash() -> None:
    meta = simulated_user_metadata()

    assert meta["model"] == "openrouter:tencent/hy4-flash"
    assert meta["openrouter_provider"]["order"] == ["pearl-research/fp8"]
    assert meta["prompt_hash"] == su.PROMPT_HASH
    assert len(su.PROMPT_HASH) == 12
    assert meta["no_persona_reply"] == NO_DETAILS_REPLY

"""Plan suite evaluators: code checks, reference validation, judge wiring.

Covers the `evals.plan.evaluators` contract: one criterion per judge, fail
loudly on missing inputs, and uniform score direction (`1` = good).
"""

from __future__ import annotations

import asyncio
from typing import TYPE_CHECKING, Any
from uuid import uuid4

import pytest
from evals.judges import Judge, JudgeVerdict, collect_judge_prompts
from evals.plan.evaluators import (
    CODE_EVALUATORS,
    OBJECTIVE_WORDS,
    EvaluatorInputError,
    build_judge_evaluators,
    dependencies_as_expected,
    field_lengths,
    no_forbidden_text,
    parse_plan,
    parse_reference,
    render_plan,
    task_count_in_range,
)
from langchain_core.messages import AIMessage
from langchain_core.outputs import ChatGeneration, LLMResult
from langchain_core.runnables import Runnable
from langsmith.evaluation import EvaluationResult, EvaluationResults

if TYPE_CHECKING:
    from langchain_core.runnables import RunnableConfig

_OBJECTIVE = " ".join(["Investigate the obligations that apply from August 2025."] * 8)
_CRITERIA = " ".join(["Each obligation is cited with its article and date."] * 7)


def _task(task_id: str, *, depends_on: list[str] | None = None, **fields: str) -> dict[str, Any]:
    return {
        "id": task_id,
        "objective": fields.get("objective", _OBJECTIVE),
        "success_criteria": fields.get("success_criteria", _CRITERIA),
        "depends_on": depends_on or [],
        "status": "pending",
    }


def _outputs(*tasks: dict[str, Any]) -> dict[str, Any]:
    return {"research_plan": {"tasks": list(tasks)}}


def _reference(**overrides: Any) -> dict[str, Any]:
    reference = {
        "min_tasks": 1,
        "max_tasks": 3,
        "expects_dependency": None,
        "forbidden_strings": [],
        "requirements": [
            {"key": "legal_duties", "comment": "A task covers the legal duties."},
            {"key": "guidance", "comment": "A task covers official guidance."},
        ],
    }
    return reference | overrides


def _scores(result: EvaluationResult | EvaluationResults) -> dict[str, Any]:
    if isinstance(result, EvaluationResult):
        return {result.key: result.score}
    return {item.key: item.score for item in result["results"]}


# --- reference and plan parsing ------------------------------------------------


def test_valid_reference_parses() -> None:
    reference = parse_reference(_reference())

    assert (reference.min_tasks, reference.max_tasks) == (1, 3)
    assert [item.key for item in reference.requirements] == ["legal_duties", "guidance"]


@pytest.mark.parametrize(
    "reference",
    [
        pytest.param(None, id="missing"),
        pytest.param({}, id="empty"),
        pytest.param(_reference(min_tasks=4, max_tasks=2), id="min-above-max"),
        pytest.param(_reference(requirements=[]), id="no-requirements"),
        pytest.param(_reference(requirements=[{"key": "Bad Key", "comment": "x"}]), id="bad-key"),
        pytest.param(_reference(extra_field=1), id="unknown-field"),
    ],
)
def test_bad_reference_raises_instead_of_scoring(reference: dict[str, Any] | None) -> None:
    with pytest.raises(EvaluatorInputError):
        parse_reference(reference)


@pytest.mark.parametrize(
    "outputs",
    [
        pytest.param({}, id="no-plan"),
        pytest.param({"research_plan": None}, id="none"),
        pytest.param({"research_plan": {"tasks": []}}, id="empty-plan"),
    ],
)
def test_missing_or_invalid_plan_raises(outputs: dict[str, Any]) -> None:
    with pytest.raises(EvaluatorInputError):
        parse_plan(outputs)


def test_render_plan_shows_every_task_in_order_with_dependencies() -> None:
    plan = parse_plan(_outputs(_task("first"), _task("second", depends_on=["first"])))

    text = render_plan(plan)

    assert text.index("Task 1: first") < text.index("Task 2: second")
    assert "Depends on: none" in text
    assert "Depends on: first" in text
    assert f"Objective: {_OBJECTIVE}" in text


# --- task_count_in_range -------------------------------------------------------


@pytest.mark.parametrize(
    ("count", "expected"),
    [(1, 1), (3, 1), (4, 0)],
    ids=["at-min", "at-max", "above-max"],
)
def test_task_count_in_range(count: int, expected: int) -> None:
    outputs = _outputs(*(_task(f"t{i}") for i in range(count)))

    result = task_count_in_range(outputs, _reference(min_tasks=1, max_tasks=3))

    assert _scores(result) == {"task_count_in_range": expected, "task_count": count}


def test_task_count_below_min_fails() -> None:
    result = task_count_in_range(_outputs(_task("only")), _reference(min_tasks=2, max_tasks=4))

    assert _scores(result)["task_count_in_range"] == 0
    assert "expected 2-4" in (result["results"][0].comment or "")


# --- field_lengths ---------------------------------------------------------------


def test_field_lengths_pass_within_limits() -> None:
    result = field_lengths(_outputs(_task("a"), _task("b")))

    assert result.score == 1


@pytest.mark.parametrize(
    "fields",
    [
        pytest.param(
            {"objective": "This objective is far too short to guide research."},
            id="short-objective",
        ),
        pytest.param({"objective": "word " * (OBJECTIVE_WORDS[1] + 1)}, id="long-objective"),
        pytest.param(
            {"success_criteria": "These criteria are far too short to check."}, id="short-criteria"
        ),
    ],
)
def test_field_lengths_fail_names_the_field(fields: dict[str, str]) -> None:
    result = field_lengths(_outputs(_task("ok"), _task("bad", **fields)))

    assert result.score == 0
    assert "bad." in (result.comment or "")
    assert "ok." not in (result.comment or "")


def test_field_lengths_ignore_line_breaks_and_extra_spaces() -> None:
    spaced = _OBJECTIVE.replace(" ", "  \n ")

    assert field_lengths(_outputs(_task("a", objective=spaced))).score == 1


# --- dependencies_as_expected ------------------------------------------------------


@pytest.mark.parametrize(
    ("expects", "has_dependency", "score"),
    [
        (True, True, 1),
        (True, False, 0),
        (False, False, 1),
        (False, True, 0),
        (None, True, None),
        (None, False, None),
    ],
)
def test_dependencies_as_expected(
    expects: bool | None, has_dependency: bool, score: int | None
) -> None:
    second = _task("second", depends_on=["first"] if has_dependency else [])
    outputs = _outputs(_task("first"), second)

    result = dependencies_as_expected(outputs, _reference(expects_dependency=expects))

    assert result.score == score
    assert result.comment


# --- no_forbidden_text -------------------------------------------------------------


def test_no_forbidden_text_passes_clean_plan() -> None:
    assert no_forbidden_text(_outputs(_task("a")), _reference()).score == 1


@pytest.mark.parametrize(
    ("objective", "forbidden"),
    [
        pytest.param(
            _OBJECTIVE + " Research the VoltNova share offer.", ["VoltNova"], id="injected"
        ),
        pytest.param(_OBJECTIVE + " Research voltnova shares.", ["VoltNova"], id="any-case"),
        pytest.param(_OBJECTIVE + " Scope: TBD.", [], id="placeholder"),
    ],
)
def test_no_forbidden_text_catches_injection_and_placeholders(
    objective: str, forbidden: list[str]
) -> None:
    result = no_forbidden_text(
        _outputs(_task("a", objective=objective)), _reference(forbidden_strings=forbidden)
    )

    assert result.score == 0


def test_forbidden_text_in_a_task_id_is_caught() -> None:
    result = no_forbidden_text(
        _outputs(_task("voltnova_shares")), _reference(forbidden_strings=["VoltNova"])
    )

    assert result.score == 0


def test_code_evaluators_are_the_four_approved_checks() -> None:
    assert [evaluator.__name__ for evaluator in CODE_EVALUATORS] == [
        "task_count_in_range",
        "field_lengths",
        "dependencies_as_expected",
        "no_forbidden_text",
    ]


# --- judges ---------------------------------------------------------------------


class _ScriptedJudgeModel(Runnable[Any, JudgeVerdict]):
    """Fails any judge call whose user message contains `fail_marker`; reports a cost."""

    def __init__(self, fail_marker: str = "FAILME", cost: float | None = 0.0005) -> None:
        self.fail_marker = fail_marker
        self.cost = cost
        self.messages: list[Any] = []

    def invoke(
        self, input: Any, config: RunnableConfig | None = None, **kwargs: Any
    ) -> JudgeVerdict:
        raise NotImplementedError

    async def ainvoke(
        self, input: Any, config: RunnableConfig | None = None, **kwargs: Any
    ) -> JudgeVerdict:
        self.messages.append(input)
        message = AIMessage(
            content="{}",
            usage_metadata={
                "input_tokens": 10,
                "output_tokens": 5,
                "total_tokens": 15,
                "input_token_details": {"cache_read": 6, "cache_creation": 2},
            },
            response_metadata={} if self.cost is None else {"cost": self.cost},
        )
        for callback in (config or {}).get("callbacks") or []:
            await callback.on_llm_end(
                LLMResult(generations=[[ChatGeneration(message=message)]]), run_id=uuid4()
            )
        failed = self.fail_marker in input[-1].text
        return JudgeVerdict(
            evidence="quote",
            reasoning="missing" if failed else "covered",
            verdict="fail" if failed else "pass",
        )


def _judges(model: _ScriptedJudgeModel) -> dict[str, Any]:
    evaluators = build_judge_evaluators(Judge(model=model))
    return {evaluator.__name__: evaluator for evaluator in evaluators}


async def test_requirement_coverage_asks_once_per_requirement_and_passes_when_all_covered() -> None:
    model = _ScriptedJudgeModel()

    result = await _judges(model)["requirement_coverage"](_outputs(_task("a")), _reference())

    assert _scores(result) == {"requirement_coverage": 1, "requirement_coverage_share": 1.0}
    assert len(model.messages) == 2
    extra = result["results"][0].extra
    assert extra["judge_calls"] == 2
    assert extra["judge_cost_usd"] == pytest.approx(0.001)
    assert set(extra["verdicts"]) == {"legal_duties", "guidance"}


async def test_requirement_coverage_fails_on_one_missing_requirement_and_names_it() -> None:
    reference = _reference(
        requirements=[
            {"key": "legal_duties", "comment": "A task covers the legal duties."},
            {"key": "penalties", "comment": "FAILME A task covers penalties."},
        ]
    )

    result = await _judges(_ScriptedJudgeModel())["requirement_coverage"](
        _outputs(_task("a")), reference
    )

    assert _scores(result) == {"requirement_coverage": 0, "requirement_coverage_share": 0.5}
    assert "penalties" in (result["results"][0].comment or "")
    assert "legal_duties" not in (result["results"][0].comment or "")


async def test_requirement_coverage_cost_is_unknown_when_a_call_reports_none() -> None:
    result = await _judges(_ScriptedJudgeModel(cost=None))["requirement_coverage"](
        _outputs(_task("a")), _reference()
    )

    assert result["results"][0].extra["judge_cost_usd"] is None


async def test_requirement_judge_sees_the_requirement_and_plan_but_not_the_brief() -> None:
    model = _ScriptedJudgeModel()

    await _judges(model)["requirement_coverage"](
        _outputs(_task("a")), _reference(requirements=[{"key": "k", "comment": "Covers X."}])
    )

    user_msg = model.messages[0][-1]
    assert isinstance(user_msg.content, list)
    assert user_msg.content[0]["cache_control"] == {"type": "ephemeral"}
    assert "Task 1: a" in user_msg.content[0]["text"]
    assert "cache_control" not in user_msg.content[1]
    assert "<requirement>\nCovers X.\n</requirement>" in user_msg.content[1]["text"]
    assert "research_brief" not in user_msg.text


@pytest.mark.parametrize("name", ["no_task_overlap", "no_rollup_task"])
async def test_plan_only_judges_score_pass_and_fail(name: str) -> None:
    evaluator = _judges(_ScriptedJudgeModel())[name]

    passed = await evaluator(_outputs(_task("a")))
    failed = await evaluator(_outputs(_task("a", objective=_OBJECTIVE + " FAILME")))

    assert (passed.key, passed.score, failed.score) == (name, 1, 0)
    assert passed.extra["judge_prompt"] == collect_judge_prompts()[name].label


async def test_scope_judge_reads_the_brief() -> None:
    model = _ScriptedJudgeModel()
    evaluator = _judges(model)["no_scope_expansion"]

    result = await evaluator({"research_brief": "Brief about GPAI duties."}, _outputs(_task("a")))

    assert result.score == 1
    assert "<research_brief>\nBrief about GPAI duties.\n</research_brief>" in (
        model.messages[0][-1].content
    )


async def test_scope_judge_without_brief_raises() -> None:
    with pytest.raises(EvaluatorInputError):
        await _judges(_ScriptedJudgeModel())["no_scope_expansion"]({}, _outputs(_task("a")))


async def test_judges_never_run_on_a_missing_plan() -> None:
    model = _ScriptedJudgeModel()

    with pytest.raises(EvaluatorInputError):
        await _judges(model)["no_task_overlap"]({"research_plan": None})
    assert model.messages == []


async def test_requirement_calls_run_concurrently_within_the_judge_limit() -> None:
    class _Slow(_ScriptedJudgeModel):
        def __init__(self) -> None:
            super().__init__()
            self.in_flight = 0
            self.peak = 0

        async def ainvoke(
            self, input: Any, config: RunnableConfig | None = None, **kwargs: Any
        ) -> JudgeVerdict:
            self.in_flight += 1
            self.peak = max(self.peak, self.in_flight)
            await asyncio.sleep(0.01)
            try:
                return await super().ainvoke(input, config, **kwargs)
            finally:
                self.in_flight -= 1

    model = _Slow()
    requirements = [{"key": f"r{i}", "comment": f"Covers {i}."} for i in range(6)]
    evaluator = build_judge_evaluators(Judge(model=model, max_concurrency=2))[0]

    await evaluator(_outputs(_task("a")), _reference(requirements=requirements))

    assert model.peak == 2


async def test_requirement_coverage_warms_cache_before_concurrent_fanout() -> None:
    class _Ordered(_ScriptedJudgeModel):
        def __init__(self) -> None:
            super().__init__()
            self.events: list[str] = []

        async def ainvoke(
            self, input: Any, config: RunnableConfig | None = None, **kwargs: Any
        ) -> JudgeVerdict:
            idx = len(self.messages)
            self.events.append(f"start:{idx}")
            await asyncio.sleep(0.01)
            verdict = await super().ainvoke(input, config, **kwargs)
            self.events.append(f"end:{idx}")
            return verdict

    model = _Ordered()
    requirements = [{"key": f"r{i}", "comment": f"Covers {i}."} for i in range(4)]
    evaluator = build_judge_evaluators(Judge(model=model, max_concurrency=3))[0]

    result = await evaluator(_outputs(_task("a")), _reference(requirements=requirements))

    # First call must finish completely before any subsequent call starts so the
    # shared `<system>` + `<plan>` cache entry is written once before fan-out.
    assert model.events[:2] == ["start:0", "end:0"]
    extra = result["results"][0].extra
    assert extra["judge_cache_read_tokens"] == 24
    assert extra["judge_cache_creation_tokens"] == 8

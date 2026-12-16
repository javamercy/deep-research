"""Writer evaluators: duplicate sources, gap statements, judge wiring, sampling, cost estimate."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any
from uuid import uuid4

import pytest
from evals.judges import Judge, JudgeVerdict, collect_judge_prompts
from evals.writer.evaluators import (
    EvaluatorInputError,
    build_code_evaluators,
    build_judge_evaluators,
    build_suite_code_evaluators,
    duplicate_groups,
    e2e_view,
    gap_statements,
    headings_match,
    normalize_title,
    normalize_url,
    render_not_found,
    report_words,
    seeded_sample,
    share_comment,
    suite_view,
)
from evals.writer.report_view import WriterView
from evals.writer.score_stored import estimate_view
from langchain_core.messages import AIMessage
from langchain_core.outputs import ChatGeneration, LLMResult
from langchain_core.runnables import Runnable

if TYPE_CHECKING:
    from collections.abc import Mapping

    from langchain_core.runnables import RunnableConfig
    from langsmith.evaluation import EvaluationResult, EvaluationResults

_FINDINGS = """## Fully Comprehensive Findings

- Price A is EUR 10. [aaaaaaa1]
- Price B is EUR 20. [bbbbbbb2]

### Not Found in Searched Sources

- Price C for 2026
"""

_SOURCES = (
    "## Sources\n\n"
    "- [1] [Intermittent fasting strategies and their effects](<https://www.bmj.com/content/389>)\n"
    "- [2] [Intermittent fasting strategies and their effects](<https://pmc.ncbi.nlm.nih.gov/PMC1>)\n"
    "- [3] [Pricing](<https://aws.amazon.com/dynamodb/pricing/>)\n"
    "- [4] [Pricing](<https://aws.amazon.com/rds/pricing>)\n"
    "- [5] [Some other page title here](<http://aws.amazon.com/dynamodb/pricing?utm_source=x>)\n"
)


def _view(
    *,
    draft: dict[str, Any] | None = None,
    findings: str = _FINDINGS,
    report_body: str = "Body [1].",
) -> WriterView:
    return WriterView(
        research_brief="We live in Utrecht.",
        findings=(("task", findings),),
        draft=draft
        or {
            "title": "T",
            "lead": "Price A is EUR 10 [aaaaaaa1].",
            "sections": [
                {
                    "heading": "Prices",
                    "body": "Price B is EUR 20 FAILME [bbbbbbb2].\n\nNo cite here.",
                },
                {"heading": "Ghost", "body": "Made-up claim [deadbeef]."},
            ],
        },
        draft_before_review=None,
        final_report=f"# T\n\n{report_body}\n\n{_SOURCES}",
    )


def _view_of(view: WriterView) -> Any:
    def view_of(_inputs: Mapping[str, Any], _outputs: Mapping[str, Any]) -> WriterView:
        return view

    return view_of


def _scores(result: EvaluationResult | EvaluationResults) -> dict[str, Any]:
    items = result["results"] if isinstance(result, dict) else [result]
    return {item.key: item.score for item in items}


# --- code check ------------------------------------------------------------------


def test_normalize_url_ignores_scheme_www_slash_and_tracking() -> None:
    assert normalize_url("https://www.a.com/x/?utm_source=y&b=2") == "a.com/x?b=2"
    assert normalize_url("http://a.com/x") == normalize_url("https://www.a.com/x/")


def test_short_titles_do_not_identify_a_document() -> None:
    assert normalize_title("Pricing") is None
    assert normalize_title("Intermittent  Fasting strategies and\\ effects") == (
        "intermittent fasting strategies and effects"
    )


def test_duplicate_groups_find_mirrors_and_same_url_but_not_short_titles() -> None:
    groups = duplicate_groups(f"# T\n\nBody.\n\n{_SOURCES}")

    assert groups == [[1, 2], [3, 5]]


def test_no_duplicate_sources_scores_and_counts() -> None:
    (evaluator,) = build_code_evaluators(_view_of(_view()))

    scores = _scores(evaluator({}, {}))

    assert scores == {"no_duplicate_sources": 0, "duplicate_source_groups": 2}


def test_e2e_view_turns_a_missing_run_file_into_an_evaluator_error() -> None:
    with pytest.raises(EvaluatorInputError):
        e2e_view({}, {})


# --- judges ----------------------------------------------------------------------


class _ScriptedJudgeModel(Runnable[Any, JudgeVerdict]):
    """Fails any judge call whose uncached user text contains `FAILME`; reports a cost."""

    def __init__(self) -> None:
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
            usage_metadata={"input_tokens": 10, "output_tokens": 5, "total_tokens": 15},
            response_metadata={"cost": 0.001},
        )
        for callback in (config or {}).get("callbacks") or []:
            await callback.on_llm_end(
                LLMResult(generations=[[ChatGeneration(message=message)]]), run_id=uuid4()
            )
        # Only the uncached tail decides: the cached block (brief, or the whole report) is context.
        content = input[-1].content
        tail = content[-1]["text"] if isinstance(content, list) else content
        failed = "FAILME" in tail
        return JudgeVerdict(
            evidence="quote",
            reasoning="bad" if failed else "ok",
            verdict="fail" if failed else "pass",
        )


def _judges(view: WriterView, model: _ScriptedJudgeModel, **kwargs: Any) -> dict[str, Any]:
    evaluators = build_judge_evaluators(Judge(model=model), _view_of(view), **kwargs)
    return {evaluator.__name__: evaluator for evaluator in evaluators}


async def test_claims_supported_judges_each_cited_paragraph_with_its_evidence() -> None:
    model = _ScriptedJudgeModel()
    evaluator = _judges(_view(), model, sample_size=None)["claims_supported"]

    result = await evaluator({}, {})
    scores = _scores(result)

    # Lead passes, "Prices" paragraph fails, "Ghost" has no evidence and fails without a call.
    assert scores == {
        "claims_supported": pytest.approx(1 / 3, abs=1e-4),
        "paragraphs_judged": 3,
        "unsupported_paragraphs": 2,
    }
    assert len(model.messages) == 2
    prices_call = model.messages[1][-1].text
    assert "<paragraph>\nPrice B is EUR 20 FAILME [bbbbbbb2].\n</paragraph>" in prices_call
    assert "- Price B is EUR 20. [bbbbbbb2]" in prices_call
    assert "Price A is EUR 10. [aaaaaaa1]" not in prices_call
    assert "<brief>\nWe live in Utrecht.\n</brief>" in prices_call
    claims = result["results"][0]
    assert "no finding lines" in claims.comment
    assert claims.extra["judge_cost_usd"] == pytest.approx(0.002)
    assert claims.extra["failed_positions"] == [1, 3]
    assert "verdicts" not in claims.extra


async def test_claims_supported_uses_the_fixed_sample() -> None:
    model = _ScriptedJudgeModel()
    evaluator = _judges(_view(), model, sample_size=1)["claims_supported"]

    scores = _scores(await evaluator({}, {}))

    assert scores["paragraphs_judged"] == 1


async def test_claims_supported_raises_when_nothing_is_cited() -> None:
    draft = {"title": "T", "lead": "No citations.", "sections": []}
    evaluator = _judges(_view(draft=draft), _ScriptedJudgeModel())["claims_supported"]

    with pytest.raises(EvaluatorInputError):
        await evaluator({}, {})


async def test_conflicts_use_their_own_judge_and_read_the_body_without_sources() -> None:
    model, conflict_model = _ScriptedJudgeModel(), _ScriptedJudgeModel()
    evaluators = build_judge_evaluators(
        Judge(model=model), _view_of(_view()), conflict_judge=Judge(model=conflict_model)
    )
    conflicts = {e.__name__: e for e in evaluators}["no_conflicting_claims"]

    result = await conflicts({}, {})

    assert result.key == "no_conflicting_claims"
    assert result.score == 1
    assert model.messages == []
    conflict_text = conflict_model.messages[0][-1].text
    assert "<report>\n# T\n\nBody [1].\n</report>" in conflict_text
    assert "## Sources" not in conflict_text


async def test_limitations_judge_each_gap_statement_against_the_report() -> None:
    body = (
        "Price A is EUR 10 [1]. No figure for price C was identified [2].\n\n"
        "FAILME no study of price D was found."
    )
    model = _ScriptedJudgeModel()
    evaluator = _judges(_view(report_body=body), model, gap_sample_size=None)[
        "limitations_accurate"
    ]

    result = await evaluator({}, {})

    assert _scores(result) == {
        "limitations_accurate": 0.5,
        "gap_statements_judged": 2,
        "inaccurate_gap_statements": 1,
    }
    first = model.messages[0][-1].text
    assert "<statement>\nNo figure for price C was identified [2].\n</statement>" in first
    assert "Research task 1:\n- Price C for 2026" in first
    assert "Price A is EUR 10 [1]." in first  # the whole report is context
    limits = result["results"][0]
    assert limits.comment.startswith("1/2 gap statements accurate (all). Failed: FAILME")


async def test_limitations_pass_without_a_call_when_the_report_states_no_gap() -> None:
    model = _ScriptedJudgeModel()
    evaluator = _judges(_view(), model)["limitations_accurate"]

    result = await evaluator({}, {})

    assert _scores(result)["limitations_accurate"] == 1
    assert _scores(result)["gap_statements_judged"] == 0
    assert model.messages == []


# --- gap statements, sampling, comments ----------------------------------------


@pytest.mark.parametrize(
    "sentence",
    [
        "No measured occupational exposure data was identified [3].",
        "T+2 settlement was not documented in the retrieved sources.",
        "The sources do not state a holding period.",
        "No source quantifies small-herd adoption.",
        "The retrieved sources contain no PostgreSQL-specific guidance.",
        "Whether partial bans work — no controlled comparison was identified.",
        "The long-term effect remains unknown.",
    ],
)
def test_gap_statements_find_statements_about_missing_evidence(sentence: str) -> None:
    assert gap_statements(f"Intro sentence here. {sentence}") == [sentence]


def test_gap_statements_skip_plain_claims_headings_tables_and_repeats() -> None:
    body = (
        "## Not found in this heading\n"
        "| Feature | Not available |\n"
        "Prices rose 5% [1]. No study was found.\n"
        "- No study was found."
    )

    assert gap_statements(body) == ["No study was found."]


def test_seeded_sample_is_fixed_and_keeps_order() -> None:
    items = list(range(20))

    first = seeded_sample(items, 5, "Report title")

    assert first == seeded_sample(items, 5, "Report title")
    assert first == sorted(first)
    assert len(first) == 5
    assert seeded_sample(items, None, "x") == items
    assert seeded_sample(items[:3], 5, "x") == [0, 1, 2]


def testshare_comment_lists_at_most_five_shortened_failures() -> None:
    failures = [f"fail {n} " + "x" * 400 for n in range(7)]

    comment = share_comment(3, 10, "things ok", "all", failures)

    assert comment.startswith("3/10 things ok (all). Failed: fail 0 ")
    assert comment.endswith("|| (+2 more)")
    assert "fail 5" not in comment
    assert len(comment) < 5 * 300 + 200


def test_render_not_found_says_none_when_no_task_has_a_list() -> None:
    assert render_not_found(_view(findings="- Price A. [aaaaaaa1]")) == "none"


def test_writer_prompts_are_registered_and_locked() -> None:
    names = set(collect_judge_prompts())

    assert {"paragraph_supported", "no_conflicting_claims", "limitations_accurate"} <= names


def test_estimate_counts_paragraphs_conflicts_and_each_gap_statement() -> None:
    calls, cost = estimate_view(_view(), sample_size=None)
    gap_calls, gap_cost = estimate_view(
        _view(report_body="No study was found. The data remain unknown."), sample_size=None
    )

    assert calls == 3  # 2 paragraphs with evidence + conflicts, no gap statement
    assert gap_calls == 5
    assert 0 < cost < gap_cost


def test_score_stored_loads_the_env_file_before_anything_else(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Any
) -> None:
    from evals.writer import score_stored

    calls: list[str] = []
    monkeypatch.setattr(score_stored, "load_env", lambda: calls.append("env"))
    monkeypatch.setattr(score_stored, "RUNS_DIR", tmp_path)

    score_stored.main(["some-experiment", "--estimate"])

    assert calls == ["env"]


# --- Suite view and suite-only code checks ----------------------------------

_SUITE_REPORT = (
    "# Rail and ferry\n\nLead with 4,000 trips [1].\n\n"
    "## Who it applies to\n\nEveryone [2].\n\n"
    "## Next steps\n\nBook early [1].\n\n"
    "## Sources\n\n- [1] [Rail](<https://rail.example>)\n- [2] [Ferry](<https://ferry.example>)"
)
_SUITE_SOURCES = [
    {"id": "aaaaaaa1", "url": "https://rail.example", "title": "Rail"},
    {"id": "bbbbbbb2", "url": "https://ferry.example", "title": "Ferry"},
]


def _suite_io(
    report: str = _SUITE_REPORT, draft_body: str = "Fact [aaaaaaa1]."
) -> tuple[dict[str, Any], dict[str, Any]]:
    inputs = {
        "research_brief": "Brief.",
        "compressed_researches": [["Task", _FINDINGS]],
        "sources": _SUITE_SOURCES,
    }
    draft = {
        "title": "T",
        "lead": "",
        "sections": [{"id": "s1", "heading": "H", "body": draft_body}],
    }
    outputs = {
        "final_report": report,
        "draft_report_after_review": draft,
        "draft_report_before_review": draft,
    }
    return inputs, outputs


def test_suite_view_reads_brief_and_findings_from_the_example() -> None:
    inputs, outputs = _suite_io()

    view = suite_view(inputs, outputs)

    assert view.research_brief == "Brief."
    assert view.findings == (("Task", _FINDINGS),)
    assert view.final_report == _SUITE_REPORT


def test_suite_view_prefers_the_compacted_findings_the_writer_read() -> None:
    inputs, outputs = _suite_io()
    outputs["compacted_findings"] = [["Task", "- Short [aaaaaaa1]."]]

    assert suite_view(inputs, outputs).findings == (("Task", "- Short [aaaaaaa1]."),)


def test_suite_view_without_a_reviewed_draft_is_an_evaluator_error() -> None:
    inputs, outputs = _suite_io()
    outputs["draft_report_after_review"] = None

    with pytest.raises(EvaluatorInputError, match="no reviewed draft"):
        suite_view(inputs, outputs)


def test_citation_integrity_passes_a_clean_report() -> None:
    citation_integrity = build_suite_code_evaluators()[0]
    inputs, outputs = _suite_io()

    result = citation_integrity(inputs, outputs)

    assert (result.score, result.comment) == (
        1,
        "All 2 cited sources are listed, cited and from the example.",
    )


@pytest.mark.parametrize(
    ("report", "draft_body", "problem"),
    [
        (
            _SUITE_REPORT.replace("Everyone [2]", "Everyone [3]"),
            "Fact [aaaaaaa1].",
            "citations not in Sources: 3",
        ),
        (
            _SUITE_REPORT.replace("https://ferry.example", "https://other.example"),
            "Fact [aaaaaaa1].",
            "not an example source: 2",
        ),
        (_SUITE_REPORT, "Fact [ccccccc3].", "draft cites source IDs not in the findings: ccccccc3"),
        (_SUITE_REPORT.split("## Sources")[0], "Fact [aaaaaaa1].", "no `## Sources` list"),
    ],
    ids=["dangling", "foreign-url", "invented-id", "no-sources"],
)
def test_citation_integrity_names_each_problem(report: str, draft_body: str, problem: str) -> None:
    citation_integrity = build_suite_code_evaluators()[0]
    inputs, outputs = _suite_io(report, draft_body)

    result = citation_integrity(inputs, outputs)

    assert result.score == 0
    assert problem in str(result.comment)


@pytest.mark.parametrize(
    ("expected", "ok"),
    [
        (("Who it applies to", "Next steps"), True),
        (("'who it applies to'", "NEXT STEPS"), True),
        (("Rail and ferry", "Who it applies to", "Next steps"), True),
        (("Next steps", "Who it applies to"), False),
        (("Who it applies to",), False),
    ],
    ids=["exact", "case-and-quotes", "title-as-first", "wrong-order", "extra-heading"],
)
def test_headings_match_the_request_in_order(expected: tuple[str, ...], ok: bool) -> None:
    assert headings_match(_SUITE_REPORT, expected) is ok


def test_reference_checks_score_only_what_the_brief_sets() -> None:
    _, _, headings_as_requested, length_in_range = build_suite_code_evaluators()
    _, outputs = _suite_io()

    assert headings_as_requested(outputs, {}).score is None
    assert (
        headings_as_requested(
            outputs, {"expected_headings": ["Who it applies to", "Next steps"]}
        ).score
        == 1
    )
    unchecked, words = _scores_of(length_in_range(outputs, {}))
    assert unchecked is None
    assert words == report_words(_SUITE_REPORT)
    assert _scores_of(length_in_range(outputs, {"max_words": words}))[0] == 1
    assert _scores_of(length_in_range(outputs, {"max_words": words - 1}))[0] == 0


def _scores_of(results: Any) -> list[Any]:
    items = results["results"] if isinstance(results, dict) else results.results
    return [item.score for item in items]


def test_report_words_skip_citations_and_the_sources_list() -> None:
    # "Rail and ferry Lead with 4,000 trips Who it applies to Everyone Next steps Book early"
    assert report_words(_SUITE_REPORT) == 16

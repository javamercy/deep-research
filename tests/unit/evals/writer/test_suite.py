"""The writer suite: registration, evaluators, judge prompt lock, and dataset rules.

Covers the `writer` suite contract: 2 repetitions, code checks plus three
judges, paragraph sample 15, gap sample 10, and conflicts on their own
medium-effort judge.
"""

from __future__ import annotations

import json
from typing import TYPE_CHECKING, Any

from evals.datasets import load_examples_from_jsonl
from evals.judges import Judge, JudgeVerdict, collect_judge_prompts
from evals.lint import lint_file
from evals.suites import SUITES
from evals.writer.dataset import WriterInputs, parse_reference
from evals.writer.evaluators import CONFLICT_MAX_OUTPUT_TOKENS, CONFLICT_REASONING_EFFORT
from evals.writer.judge_prompts import WRITER_NO_CONFLICTING_CLAIMS
from evals.writer.suite import WRITER_JUDGE_PROMPTS, build_writer_spec, conflict_judge_llm_config
from langchain_core.runnables import Runnable

if TYPE_CHECKING:
    from pathlib import Path


class _NeverCalled(Runnable[Any, JudgeVerdict]):
    def invoke(self, input: Any, config: Any = None, **kwargs: Any) -> JudgeVerdict:
        raise AssertionError("the judge must not be called while building the spec")


def _spec() -> Any:
    return build_writer_spec(
        judge=Judge(model=_NeverCalled()), conflict_judge=Judge(model=_NeverCalled())
    )


def test_writer_suite_is_registered() -> None:
    assert "writer" in SUITES


def test_spec_runs_two_reps_with_the_approved_evaluators() -> None:
    spec = _spec()

    assert spec.name == "writer"
    assert spec.repetitions == 2
    assert spec.rules.splits == ("dev", "test")
    assert [evaluator.__name__ for evaluator in spec.evaluators] == [
        "citation_integrity",
        "uncited_numbers",
        "headings_as_requested",
        "length_in_range",
        "no_duplicate_sources",
        "claims_supported",
        "no_conflicting_claims",
        "limitations_accurate",
    ]


def test_judge_metadata_records_both_judges_and_the_samples() -> None:
    judge = _spec().judge

    assert sorted(judge["prompts"]) == sorted(p.label for p in WRITER_JUDGE_PROMPTS)
    assert judge["conflict_judge"]["prompts"] == [WRITER_NO_CONFLICTING_CLAIMS.label]
    assert (judge["claims_sample_size"], judge["gap_sample_size"]) == (15, 10)


def test_conflict_judge_runs_at_medium_effort_with_room_for_its_reasoning() -> None:
    config = conflict_judge_llm_config()

    assert config.reasoning_effort == CONFLICT_REASONING_EFFORT
    assert config.max_output_tokens == CONFLICT_MAX_OUTPUT_TOKENS


def test_judge_prompts_are_registered_for_the_lock_file() -> None:
    registered = collect_judge_prompts()

    for prompt in (*WRITER_JUDGE_PROMPTS, WRITER_NO_CONFLICTING_CLAIMS):
        assert registered[prompt.name] is prompt


def test_writer_dataset_rules_accept_valid_jsonl(tmp_path: Path) -> None:
    dataset = tmp_path / "examples.jsonl"
    row = {
        "id": "writer-sample-report",
        "inputs": {
            "research_brief": "Summarize option A with a brief overview.",
            "target_language": "English",
            "compressed_researches": [
                [
                    "Option A overview",
                    "## Fully Comprehensive Findings\n\n"
                    "- Option A reduced latency by 30% [aaaaaaaa].\n\n"
                    "### Sources\n- [aaaaaaaa] Benchmark: https://example.com/a",
                ]
            ],
            "sources": [{"id": "aaaaaaaa", "url": "https://example.com/a", "title": "Benchmark"}],
            "as_of": "2026-12-16",
        },
        "reference_outputs": {"expected_headings": ["Overview"], "max_words": 500},
        "metadata": {"origin": "harvested", "slice": "overview", "as_of": "2026-12-16"},
        "split": "dev",
    }
    dataset.write_text(json.dumps(row) + "\n", encoding="utf-8")

    report = lint_file(dataset, _spec().rules)
    examples = load_examples_from_jsonl(dataset)

    assert report.errors == []
    assert len(examples) == 1
    WriterInputs.model_validate(examples[0].inputs)
    reference = parse_reference(examples[0].reference_outputs)
    assert reference.expected_headings == ("Overview",)
    assert reference.max_words == 500

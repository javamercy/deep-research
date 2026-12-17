"""The writer dataset: input contract, reference schema, and example builder.

Covers the writer dataset contract: harvested inputs and targeted fixtures over
`dev` / `test`; fixtures are cut from real inputs in code, stay in their run's
split, and keep the case they stress (anchors).
"""

from __future__ import annotations

import json
from typing import TYPE_CHECKING, Any

import pytest
from evals.writer.build_examples import (
    BuildError,
    Fixture,
    Harvest,
    build_examples,
    fixture_example,
    writer_inputs,
)
from evals.writer.dataset import (
    WriterInputs,
    parse_reference,
)
from pydantic import ValidationError

if TYPE_CHECKING:
    from pathlib import Path

_A, _B, _C = "aaaaaaaa", "bbbbbbbb", "cccccccc"


def _body(*lines: str, sources: str = "") -> str:
    return "## Fully Comprehensive Findings\n\n" + "\n".join(lines) + f"\n\n### Sources\n{sources}"


# Any: run records are JSON dicts.
def _run(**artefacts: Any) -> dict[str, Any]:
    findings = [
        ["Task one", _body(f"- Fact one [{_A}].", sources=f"- [{_A}] A: https://a")],
        ["Task two", _body(f"- Fact two [{_B}][{_A}].", sources=f"- [{_B}] B: https://b")],
        ["Task three", _body(f"- Fact three [{_C}].", sources=f"- [{_C}] C: https://c")],
    ]
    return {
        "thread_id": "e2e-test",
        "as_of": "2026-12-16",
        "sources": [
            {
                "id": sid,
                "url": f"https://{sid[0]}",
                "title": sid[0].upper(),
                "extractions": {"q": {}},
            }
            for sid in (_A, _B, _C, "dddddddd")
        ],
        "artefacts": {
            "research_brief": "Real brief.",
            "target_language": "English",
            "compressed_researches": findings,
            "writer_compacted_findings": False,
        }
        | artefacts,
    }


def _inputs(**overrides: Any) -> dict[str, Any]:
    return {
        "research_brief": "Brief.",
        "compressed_researches": [["Task", _body(f"- X [{_A}]. Y [{_B}].")]],
        "sources": [
            {"id": _A, "url": "https://a", "title": "A"},
            {"id": _B, "url": "https://b", "title": "B"},
        ],
        "as_of": "2026-12-16",
    } | overrides


# --- Input contract ---------------------------------------------------------


def test_inputs_accept_exactly_the_cited_sources_in_first_use_order() -> None:
    inputs = WriterInputs.model_validate(_inputs())

    assert [source.id for source in inputs.sources] == [_A, _B]
    assert inputs.target_language == "English"


@pytest.mark.parametrize(
    "sources",
    [
        [{"id": _A, "url": "https://a", "title": "A"}],
        [
            {"id": _A, "url": "https://a", "title": "A"},
            {"id": _B, "url": "https://b", "title": "B"},
            {"id": _C, "url": "https://c", "title": "C"},
        ],
        [
            {"id": _B, "url": "https://b", "title": "B"},
            {"id": _A, "url": "https://a", "title": "A"},
        ],
    ],
    ids=["missing", "not-cited", "out-of-order"],
)
def test_inputs_reject_sources_that_differ_from_the_citations(sources: list[Any]) -> None:
    with pytest.raises(ValidationError, match="exactly the cited source IDs"):
        WriterInputs.model_validate(_inputs(sources=sources))


def test_inputs_ignore_ids_listed_only_under_sources() -> None:
    findings = [["Task", _body(f"- X [{_A}].", sources=f"- [{_B}] B: https://b")]]

    inputs = WriterInputs.model_validate(
        _inputs(
            compressed_researches=findings, sources=[{"id": _A, "url": "https://a", "title": "A"}]
        )
    )

    assert [source.id for source in inputs.sources] == [_A]


def test_reference_is_empty_when_missing_and_strict_otherwise() -> None:
    assert parse_reference(None).model_dump(exclude_none=True) == {}
    with pytest.raises(ValidationError):
        parse_reference({"max_words": 0})
    with pytest.raises(ValidationError):
        parse_reference({"rubric": "x"})


# --- Builder ----------------------------------------------------------------


def test_harvest_keeps_every_task_and_only_cited_sources() -> None:
    inputs = writer_inputs(_run())

    assert inputs.research_brief == "Real brief."
    assert [task for task, _ in inputs.compressed_researches] == [
        "Task one",
        "Task two",
        "Task three",
    ]
    assert [(s.id, s.url, s.title) for s in inputs.sources] == [
        (_A, "https://a", "A"),
        (_B, "https://b", "B"),
        (_C, "https://c", "C"),
    ]


def test_cut_keeps_the_chosen_tasks_verbatim_with_their_sources() -> None:
    run = _run()

    inputs = writer_inputs(run, task_numbers=(2, 3), research_brief="Cut brief.")

    assert inputs.research_brief == "Cut brief."
    assert inputs.compressed_researches == [
        tuple(run["artefacts"]["compressed_researches"][1]),
        tuple(run["artefacts"]["compressed_researches"][2]),
    ]
    assert [source.id for source in inputs.sources] == [_B, _A, _C]


@pytest.mark.parametrize("numbers", [(), (0, 1), (3, 4), (2, 1), (1, 1)])
def test_cut_rejects_task_numbers_out_of_range_or_order(numbers: tuple[int, ...]) -> None:
    with pytest.raises(BuildError, match="ascending"):
        writer_inputs(_run(), task_numbers=numbers)


def test_builder_rejects_compacted_findings_and_unstored_sources() -> None:
    with pytest.raises(BuildError, match="compacted"):
        writer_inputs(_run(writer_compacted_findings=True))

    run = _run()
    run["sources"] = run["sources"][1:]
    with pytest.raises(BuildError, match="not stored"):
        writer_inputs(run)


def _fixture(**overrides: Any) -> Fixture:
    fields: dict[str, Any] = {
        "id": "writer-fx-test",
        "source_task": "task",
        "task_numbers": (1, 2),
        "split": "dev",
        "stress": "conflict",
        "note": "Planted case.",
        "research_brief": "Cut brief.",
        "anchors": ("Fact two",),
    } | overrides
    return Fixture(**fields)


def test_fixture_records_its_cut_and_stress() -> None:
    example = fixture_example(_fixture(), _run(), "survey")

    assert example.split == "dev"
    assert example.metadata is not None
    assert example.metadata["origin"] == "targeted"
    assert example.metadata["slice"] == "conflict"
    assert example.metadata["source_task_numbers"] == [1, 2]
    assert example.metadata["kind"] == "survey"
    assert example.reference_outputs is None


def test_fixture_fails_when_the_cut_loses_an_anchor() -> None:
    with pytest.raises(BuildError, match="anchors not in the cut"):
        fixture_example(_fixture(anchors=("Fact three",)), _run(), "survey")


def _write_run(runs_dir: Path, task: str) -> None:
    (runs_dir / f"{task}__e2e-1.json").write_text(json.dumps(_run()), encoding="utf-8")


def test_build_puts_harvests_first_and_keeps_fixtures_in_their_runs_split(tmp_path: Path) -> None:
    _write_run(tmp_path, "task")
    harvests = (Harvest("task", "dev", "survey"),)

    examples = build_examples(tmp_path, harvests=harvests, fixtures=(_fixture(),))

    assert [example.id for example in examples] == ["writer-task", "writer-fx-test"]
    with pytest.raises(BuildError, match="dev split"):
        build_examples(
            tmp_path, harvests=(Harvest("task", "test", "survey"),), fixtures=(_fixture(),)
        )


def test_build_needs_exactly_one_run_file_per_task(tmp_path: Path) -> None:
    with pytest.raises(BuildError, match="found 0"):
        build_examples(tmp_path, harvests=(Harvest("task", "dev", "survey"),), fixtures=())

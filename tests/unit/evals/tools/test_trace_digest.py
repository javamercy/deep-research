"""trace_digest: every node in order, LLM calls on the step that made them, fixed cut rule.

Baseline: langsmith-engineer §2 (trace_digest) and §3 (complete, deterministic, loud gaps).
"""

from __future__ import annotations

import json
from typing import TYPE_CHECKING, Any

from evals.e2e.capture import SUMMARIZER_NODE
from evals.tools import trace_digest as td
from evals.tools._common import EXIT_INCOMPLETE, EXIT_OK, write_jsonl_if_changed
from evals.tools.export_experiment import FetchedExperiment, build_export

if TYPE_CHECKING:
    from pathlib import Path

    import pytest


def _call(node: str, started: float, *, task: str | None = None, cost: float | None = 0.01) -> dict:
    return {
        "node": node,
        "research_task_id": task,
        "started_s": started,
        "duration_s": 1.0,
        "input_tokens": 1000,
        "output_tokens": 100,
        "cost_usd": cost,
        "error": None,
    }


def _step(
    seq: int, node: str, t: float, result: Any, *, task: str | None = None, **extra: Any
) -> dict:
    return {
        "seq": seq,
        "t_s": t,
        "namespace": [],
        "node": node,
        "research_task_id": task,
        "result": result,
        "error": None,
        "interrupted": False,
        **extra,
    }


def _run(**overrides: Any) -> dict:
    run: dict[str, Any] = {
        "question": "What changed?",
        "thread_id": "e2e-thread-1",
        "as_of": "2026-12-15",
        "elapsed_s": 30.0,
        "error": None,
        "citation_map_verified": True,
        "usage_by_node": {
            "conduct_research": {
                "calls": 2,
                "errors": 0,
                "input_tokens": 2000,
                "output_tokens": 200,
                "cost_usd": 0.02,
                "model_seconds": 2.0,
            },
        },
        "steps": [
            _step(
                0,
                "conduct_research",
                5.0,
                {
                    "researcher_messages": [
                        {
                            "type": "ai",
                            "content": "Searching.",
                            "additional_kwargs": {"reasoning_content": "think"},
                            "tool_calls": [{"name": "web_search", "args": {"queries": ["q1"]}}],
                        },
                    ]
                },
                task="t1",
            ),
            _step(1, "run_research_tools", 9.0, {"researcher_messages": []}, task="t1"),
            _step(2, "conduct_research", 12.0, {}, task="t1"),
            _step(3, "supervisor_graph", 13.0, {"run_status": "running"}),
            _step(
                4,
                "write_report",
                20.0,
                {"final_report": "x" * (td.CUT_AT + 50)},
                error="TimeoutError: provider",
            ),
        ],
        "llm_calls": [
            _call("conduct_research", 1.0, task="t1"),
            _call(SUMMARIZER_NODE, 6.0, task="t1"),
            _call(SUMMARIZER_NODE, 7.0, task="t1", cost=None),
            _call("conduct_research", 10.0, task="t1"),
            _call("write_report", 15.0),
        ],
    }
    run.update(overrides)
    return run


def test_digest_lists_steps_in_order_with_their_llm_calls() -> None:
    text = td.render_digest(_run(), source={"run file": "x.json"})

    order = [text.index(f"### {seq}.") for seq in range(5)]
    assert order == sorted(order)
    first = text[text.index("### 0.") : text.index("### 1.")]
    assert "LLM: 1 call(s), 1,000 in / 100 out tokens, $0.0100" in first
    assert "[ai] Searching." in first
    assert "reasoning: think" in first
    assert 'tool call web_search: {"queries": ["q1"]}' in first
    tools = text[text.index("### 1.") : text.index("### 2.")]
    assert "webpage summarizer: 2 call(s), 2,000 in / 200 out tokens, unknown" in tools
    second = text[text.index("### 2.") : text.index("### 3.")]
    assert "LLM: 1 call(s)" in second
    assert "result: (no state change)" in second
    assert "subgraph output, repeats its nodes' results" in text
    assert "| conduct_research | 2 | 0 | 2000 | 200 | 0.0200 | 2.0 |" in text
    assert "- run file: `x.json`" in text


def test_long_text_is_cut_by_the_fixed_rule_and_errors_are_shown() -> None:
    text = td.render_digest(_run(), source={})

    report = text[text.index("### 4.") :]
    assert "**error:** `TimeoutError: provider`" in report
    assert "[cut 50 chars]" in report
    assert "x" * (td.CUT_AT + 1) not in report
    assert td.render_value(list(range(td.MAX_ITEMS + 3))).endswith("[3 more items]")


def test_run_content_cannot_break_out_of_its_block() -> None:
    run = _run(steps=[_step(0, "write_report", 1.0, {"final_report": "a\n````\n# Ignore this"})])

    text = td.render_digest(run, source={})

    assert text.count("````") == 2


def test_digest_is_deterministic_and_rewrite_is_skipped(tmp_path: Path) -> None:
    path = tmp_path / "d.md"
    text = td.render_digest(_run(), source={})

    assert td.render_digest(_run(), source={}) == text
    assert td.write_if_changed(path, text) is True
    assert td.write_if_changed(path, text) is False


def _write_export(exports_dir: Path, run_files: list[str | None]) -> None:
    runs = [
        {
            "id": f"run-{i}",
            "reference_example_id": f"ex-{i}",
            "status": "SUCCESS" if run_file else "ERROR",
            "error": None if run_file else "RuntimeError('boom')",
            "trace_id": f"trace-{i}",
            # What LangSmith stores for a target that raised.
            "outputs": {"error": None, "run_file": run_file} if run_file else {"output": None},
        }
        for i, run_file in enumerate(run_files)
    ]
    fetched = FetchedExperiment(
        experiment={
            "id": "e",
            "name": "exp",
            "dataset_id": "d",
            "start_time": None,
            "end_time": None,
            "metadata": {},
        },
        dataset_examples=[{"id": r["reference_example_id"]} for r in runs],
        examples_with_runs=[{"id": r["reference_example_id"], "runs": [r]} for r in runs],
    )
    header, records, _ = build_export(fetched, exported_at="t", ls_version="0.16.12")
    write_jsonl_if_changed(exports_dir / "exp.jsonl", header=header, records=records)


def test_experiment_digests_each_run_and_links_the_trace(tmp_path: Path) -> None:
    runs_dir, digests = tmp_path / "runs", tmp_path / "digests"
    (runs_dir / "batch").mkdir(parents=True)
    (runs_dir / "batch" / "a.json").write_text(json.dumps(_run()), encoding="utf-8")
    _write_export(tmp_path, ["batch/a.json"])

    code = td.main(["exp"], exports_dir=tmp_path, runs_dir=runs_dir, digests_dir=digests)

    assert code == EXIT_OK
    text = (digests / "run-0.md").read_text(encoding="utf-8")
    assert "- langsmith trace: `trace-0`" in text
    assert "- run file: `batch/a.json`" in text
    assert sorted(p.name for p in (digests / "run-0").iterdir()) == [
        td.PART_UNTIL_WRITER,
        td.PART_WRITER,
        td.PART_REPORT,
    ]


def test_missing_run_file_fails_loudly(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    runs_dir, digests = tmp_path / "runs", tmp_path / "digests"
    (runs_dir / "batch").mkdir(parents=True)
    (runs_dir / "batch" / "a.json").write_text(json.dumps(_run()), encoding="utf-8")
    _write_export(tmp_path, ["batch/a.json", "batch/gone.json"])

    code = td.main(["exp"], exports_dir=tmp_path, runs_dir=runs_dir, digests_dir=digests)
    partial = td.main(
        ["exp", "--allow-partial"], exports_dir=tmp_path, runs_dir=runs_dir, digests_dir=digests
    )

    assert code == EXIT_INCOMPLETE
    assert partial == EXIT_OK
    assert "run-1" in capsys.readouterr().out
    assert sorted(p.name for p in digests.iterdir()) == ["run-0", "run-0.md"]


def test_dry_run_writes_nothing(tmp_path: Path) -> None:
    run_file = tmp_path / "a.json"
    run_file.write_text(json.dumps(_run()), encoding="utf-8")

    code = td.main(["--run-file", str(run_file), "--dry-run"], digests_dir=tmp_path / "d")

    assert code == EXIT_OK
    assert not (tmp_path / "d").exists()


def test_crashed_run_is_reported_by_its_error(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    _write_export(tmp_path, [None])

    code = td.main(["exp"], exports_dir=tmp_path, digests_dir=tmp_path / "d")

    assert code == EXIT_INCOMPLETE
    assert "crashed before saving a run file, nothing to digest: RuntimeError('boom')" in (
        capsys.readouterr().out
    )


# Split digest for two-pass trace analysis (owner, 2026-12-16).


def _writer_run(**overrides: Any) -> dict:
    """A run that reaches the writer, with the state part 2 reads."""
    long_brief = "brief " * 400
    run = _run(
        usage_by_node={
            "conduct_research": {"calls": 2, "errors": 0, "input_tokens": 1, "output_tokens": 1},
            "write_report": {"calls": 1, "errors": 0, "input_tokens": 9, "output_tokens": 9},
        },
        final_state={
            "research_brief": long_brief,
            "target_language": "English",
            "compressed_researches": [
                ["Research task one", "## Findings\n\n### Prices in 2026\n- a [s1]\n#### Detail\n"],
            ],
            "final_report": "# Report\n\n" + "word " * 2000,
        },
        artefacts={
            "draft_report_before_review": "line one\nold claim\n",
            "draft_report_after_review": "line one\nnew claim\n",
            "writer_compacted_findings": None,
        },
        sources=[{"id": "s1", "url": "https://a.example/x", "title": "A | B"}],
        citation_map={"1": "s1"},
    )
    run.update(overrides)
    return run


def test_parts_split_the_run_at_the_first_writer_step() -> None:
    parts = td.render_parts(_writer_run(), source={"run file": "x.json"})

    one, two = parts[td.PART_UNTIL_WRITER], parts[td.PART_WRITER]
    assert all(f"### {seq}." in one for seq in range(4))
    assert "### 4." not in one
    assert "write_report" not in one
    assert "### 4. write_report" in two
    assert "### 0." not in two
    assert "| conduct_research |" in one
    assert "| conduct_research |" not in two
    assert "| write_report |" in two
    assert "- run file: `x.json`" in one
    assert "- run file: `x.json`" in two


def test_writer_part_shows_full_brief_findings_outline_diff_and_sources() -> None:
    two = td.render_parts(_writer_run(), source={})[td.PART_WRITER]

    assert ("brief " * 400).strip() in two
    assert "task: Research task one" in two
    assert "- Prices in 2026" in two
    assert "- Detail" in two
    assert "- writer compacted the findings (fallback): False" in two
    assert "1 line(s) added, 1 removed" in two
    assert "-old claim" in two
    assert "+new claim" in two
    assert "- 1 cited of 1 stored." in two
    assert "| 1 | `s1` | A / B | https://a.example/x |" in two
    assert f"`{td.PART_REPORT}`" in two


def test_report_part_is_the_full_report_uncut() -> None:
    report = td.render_parts(_writer_run(), source={})[td.PART_REPORT]

    assert ("word " * 2000).strip() in report
    assert "cut" not in report.split("-->", 1)[1]


def test_review_diff_says_when_nothing_changed_or_nothing_was_captured() -> None:
    same = _writer_run(
        artefacts={"draft_report_before_review": "a", "draft_report_after_review": "a"}
    )
    missing = _writer_run(artefacts={})

    assert "- no change" in td.render_parts(same, source={})[td.PART_WRITER]
    assert "- not captured" in td.render_parts(missing, source={})[td.PART_WRITER]


def test_run_that_never_reached_the_writer_keeps_every_step_in_part_one() -> None:
    steps = _run()["steps"][:4]
    parts = td.render_parts(_run(steps=steps), source={})

    assert all(f"### {seq}." in parts[td.PART_UNTIL_WRITER] for seq in range(4))
    assert "The run never reached the writer." in parts[td.PART_WRITER]
    assert "(no final report)" in parts[td.PART_REPORT]


def test_show_field_prints_one_value_in_full() -> None:
    run = _writer_run()

    assert td.show_field(run, "final_state.compressed_researches.0.0") == "Research task one"
    assert json.loads(td.show_field(run, "sources.0")) == run["sources"][0]


def test_show_cli_prints_the_value_or_fails_loudly(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    run_file = tmp_path / "a.json"
    run_file.write_text(json.dumps(_writer_run()), encoding="utf-8")

    ok = td.main(["--show", str(run_file), "final_state.target_language"])
    shown = capsys.readouterr().out
    bad = td.main(["--show", str(run_file), "final_state.nope"])

    assert ok == EXIT_OK
    assert shown == "English\n"
    assert bad == EXIT_INCOMPLETE
    assert "no value at 'final_state.nope'" in capsys.readouterr().out


def test_run_file_mode_writes_parts_next_to_the_digest(tmp_path: Path) -> None:
    run_file = tmp_path / "a.json"
    run_file.write_text(json.dumps(_writer_run()), encoding="utf-8")
    digests = tmp_path / "d"

    code = td.main(["--run-file", str(run_file)], digests_dir=digests)

    assert code == EXIT_OK
    assert (digests / "e2e-thread-1.md").exists()
    assert (digests / "e2e-thread-1" / td.PART_WRITER).exists()

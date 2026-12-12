"""End-to-end CLI acceptance scenarios covering subcommands, streaming, output, and exit codes.

Spec: docs/cli/SPEC.md §3-§9, §11 (Scenarios C1-C12).
"""

from __future__ import annotations

import io
import json
import os
import subprocess
import sys
from typing import TYPE_CHECKING

import httpx
from langchain_core.messages import AIMessage
from tests.builders.configuration import build_configuration
from tests.doubles.chat_model import build_tool_response

from deep_research.cli.app import run_cli
from deep_research.schemas.research_plan import ResearchPlan, ResearchTask
from deep_research.schemas.researcher import (
    ResearchFinding,
    ResearchSection,
    ResearchSynthesisOutput,
)
from deep_research.schemas.scoping import (
    ClarificationDecision,
    ReconQueries,
    ResearchQuestion,
)
from deep_research.schemas.writer import ReportReview
from deep_research.tools.supervisor import ConductResearch, ResearchComplete

if TYPE_CHECKING:
    from pathlib import Path

    import pytest
    from tests.doubles.chat_model import ScriptedChatModels
    from tests.doubles.tavily import ScriptedTavilyClient


def _write_scripted_config(path: Path, **overrides: object) -> Path:
    """Write a JSON config file whose 11 roles map to `ScriptedChatModels` IDs."""
    config = build_configuration(max_researcher_tool_calls=1, **overrides)
    path.write_text(json.dumps(config.model_dump(mode="json")), encoding="utf-8")
    return path


def _script_full_run(
    chat_models: ScriptedChatModels,
    tavily_client: ScriptedTavilyClient,
) -> None:
    chat_models.script(
        "research_brief",
        build_tool_response(
            ResearchQuestion(
                research_brief=(
                    "I want to compare rail routes between the two cities across departure times, "
                    "service frequency, travel duration, and published fares against the official "
                    "timetable. Note service restrictions, seasonal variations, and any gaps in the available data."
                ),
                target_language="English",
            )
        ),
    )
    chat_models.script("recon_queries", build_tool_response(ReconQueries(queries=[])))
    chat_models.script(
        "research_plan",
        build_tool_response(
            ResearchPlan(
                tasks=[
                    ResearchTask(
                        id="east",
                        objective="Check east route timetable.",
                        success_criteria="Identify daily departures.",
                        depends_on=[],
                    )
                ]
            )
        ),
    )
    chat_models.script(
        "supervisor",
        build_tool_response(
            ConductResearch(
                task_id="east",
                research_topic="Check the timetable for route east.",
            )
        ),
        build_tool_response(ResearchComplete()),
    )
    chat_models.script(
        "researcher",
        AIMessage(
            content="",
            tool_calls=[{"id": "q1", "name": "tavily_search", "args": {"query": "rail east"}}],
        ),
    )
    tavily_client.script(
        "rail east",
        [
            {
                "url": "https://example.org/a",
                "title": "Timetable",
                "content": "Daily departures at 08:00.",
                "score": 0.9,
            }
        ],
    )
    chat_models.script("summarization")
    chat_models.script(
        "compression",
        build_tool_response(
            ResearchSynthesisOutput(
                sections=[
                    ResearchSection(
                        heading="Schedule",
                        findings=[
                            ResearchFinding(
                                statement="Departure runs daily at 08:00.",
                                source_ids=["3c3fa584"],
                            )
                        ],
                    )
                ],
                updates=None,
            )
        ),
    )
    chat_models.script(
        "research_reviewer",
        build_tool_response(ResearchSynthesisOutput(sections=None, updates=[])),
    )
    chat_models.script(
        "writer",
        AIMessage(content="# Rail Schedule\n\nDepartures run daily at 08:00 [3c3fa584]."),
    )
    chat_models.script(
        "report_reviewer",
        build_tool_response(
            ReportReview(title=None, lead=None, updates=[], removals=[], insertions=[])
        ),
    )


def _invoke_cli(
    argv: list[str],
    *,
    cwd: Path,
    stdin_text: str = "",
    stdin_isatty: bool = False,
    stdout_isatty: bool = False,
    stderr_isatty: bool = False,
) -> tuple[int, str, str]:
    stdout = io.StringIO()
    stderr = io.StringIO()
    code = run_cli(
        argv,
        cwd=cwd,
        stdin=io.StringIO(stdin_text),
        stdout=stdout,
        stderr=stderr,
        stdin_isatty=stdin_isatty,
        stdout_isatty=stdout_isatty,
        stderr_isatty=stderr_isatty,
    )
    return code, stdout.getvalue(), stderr.getvalue()


def test_c4_config_init_show_and_path_subcommands(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Scenario C4: `config init`, `config show`, and `config path`."""
    xdg_dir = tmp_path / "xdg"
    cwd = tmp_path / "project"
    cwd.mkdir()
    monkeypatch.setenv("XDG_CONFIG_HOME", str(xdg_dir))

    init_code, init_out, init_err = _invoke_cli(
        ["config", "init", "--model", "openai:gpt-5.4"],
        cwd=cwd,
    )
    expected_user_config = xdg_dir / "deep-research" / "config.json"
    assert init_code == 0
    assert init_out == ""
    assert expected_user_config.is_file()
    assert str(expected_user_config) in init_err
    assert json.loads(expected_user_config.read_text(encoding="utf-8"))["as_of"] is None

    refuse_code, _, refuse_err = _invoke_cli(
        ["config", "init", "--model", "anthropic:claude-sonnet-4-6"],
        cwd=cwd,
    )
    assert refuse_code == 2
    assert "--force" in refuse_err

    show_code, show_out, _ = _invoke_cli(["config", "show", "--raw"], cwd=cwd)
    assert show_code == 0
    shown = json.loads(show_out)
    assert shown["default_model"] == "openai:gpt-5.4"
    assert shown["writer_llm_config"]["model"] == "openai:gpt-5.4"

    path_code, path_out, _ = _invoke_cli(["config", "path"], cwd=cwd)
    assert path_code == 0
    assert str(expected_user_config) in path_out
    assert "exists" in path_out


def test_c5_doctor_reports_healthy_warnings_and_required_failures(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Scenario C5: offline `doctor` diagnostics exit codes."""
    xdg_dir = tmp_path / "xdg"
    cwd = tmp_path / "project"
    cwd.mkdir()
    monkeypatch.setenv("XDG_CONFIG_HOME", str(xdg_dir))
    (cwd / "deep-research.json").write_text(
        json.dumps(
            {
                "default_model": "openai:gpt-5.4",
                "writer_llm_config": {
                    "model": "openai:gpt-5.4",
                    "fallback_models": [{"model": "anthropic:claude-sonnet-4-6"}],
                },
            }
        ),
        encoding="utf-8",
    )

    fail_code, fail_out, _ = _invoke_cli(["doctor"], cwd=cwd)
    assert fail_code == 1
    assert "TAVILY_API_KEY" in fail_out
    assert "OPENAI_API_KEY" in fail_out

    monkeypatch.setenv("TAVILY_API_KEY", "tvly-test")
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test")
    ok_code, ok_out, _ = _invoke_cli(["doctor"], cwd=cwd)
    assert ok_code == 0
    assert "ANTHROPIC_API_KEY" in ok_out
    assert "warning" in ok_out.lower()


def test_c3_run_fails_fast_on_missing_primary_keys_and_warns_on_missing_fallback(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    chat_models: ScriptedChatModels,
    tavily_client: ScriptedTavilyClient,
) -> None:
    """Scenario C3: fail-fast exit 2 on primary keys, non-blocking warning on fallback keys."""
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "xdg"))
    cwd = tmp_path / "project"
    cwd.mkdir()

    missing_code, _, missing_err = _invoke_cli(
        ["run", "--model", "openai:gpt-5.4", "Compare rail routes."],
        cwd=cwd,
    )
    assert missing_code == 2
    assert "OPENAI_API_KEY" in missing_err

    config_file = _write_scripted_config(
        cwd / "deep-research.json",
        allow_clarification=False,
        writer_llm_config={
            "model": "scripted:writer",
            "max_retries": 1,
            "fallback_models": [{"model": "anthropic:claude-sonnet-4-6"}],
        },
    )
    _script_full_run(chat_models, tavily_client)
    # `_build_candidates` instantiates fallback runnables eagerly even when unused.
    chat_models.script("claude-sonnet-4-6")
    code, out, err = _invoke_cli(
        ["run", "--config", str(config_file), "Compare rail routes."],
        cwd=cwd,
    )
    assert code == 0
    assert "# Rail Schedule" in out
    assert "ANTHROPIC_API_KEY" in err


def test_c6_question_resolution_and_config_stdin_conflict(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    chat_models: ScriptedChatModels,
    tavily_client: ScriptedTavilyClient,
) -> None:
    """Scenario C6: piped question, `--config -` conflict, and blank question."""
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "xdg"))
    cwd = tmp_path / "project"
    cwd.mkdir()

    conflict_code, _, conflict_err = _invoke_cli(
        ["run", "--config", "-"],
        cwd=cwd,
        stdin_text="{}",
    )
    assert conflict_code == 2
    assert "stdin" in conflict_err.lower()

    blank_code, _, blank_err = _invoke_cli(["run", "   "], cwd=cwd)
    assert blank_code == 2
    assert "empty" in blank_err.lower()

    _write_scripted_config(cwd / "deep-research.json", allow_clarification=False)
    _script_full_run(chat_models, tavily_client)
    piped_code, piped_out, _ = _invoke_cli(
        ["run"],
        cwd=cwd,
        stdin_text="Compare the rail routes.\n",
        stdin_isatty=False,
    )
    assert piped_code == 0
    assert "# Rail Schedule" in piped_out


def test_c7_clarification_prompt_and_blank_skip_on_tty(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    chat_models: ScriptedChatModels,
    tavily_client: ScriptedTavilyClient,
) -> None:
    """Scenario C7: TTY clarification prompt + blank Enter skip resumes cleanly."""
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "xdg"))
    cwd = tmp_path / "project"
    cwd.mkdir()
    _write_scripted_config(cwd / "deep-research.json", allow_clarification=True)
    clarification_model = chat_models.script(
        "clarification",
        build_tool_response(
            ClarificationDecision(
                need_clarification=True,
                question="Which country?",
                verification="",
            )
        ),
        build_tool_response(
            ClarificationDecision(
                need_clarification=False,
                question="",
                verification="Proceeding.",
            )
        ),
    )
    _script_full_run(chat_models, tavily_client)

    code, out, err = _invoke_cli(
        ["run", "Compare rail routes."],
        cwd=cwd,
        stdin_text="\n",
        stdin_isatty=True,
    )

    assert code == 0
    assert "Which country?" in err
    assert "# Rail Schedule" in out
    assert "No additional clarification; proceed with reasonable assumptions." in str(
        clarification_model.received_prompts[-1]
    )


def test_c8_c9_output_file_suppresses_stdout_and_quiet_silences_stderr(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    chat_models: ScriptedChatModels,
    tavily_client: ScriptedTavilyClient,
) -> None:
    """Scenarios C8 & C9: `-o` writes raw Markdown & suppresses stdout; `-q` silences stderr."""
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "xdg"))
    cwd = tmp_path / "project"
    cwd.mkdir()
    _write_scripted_config(cwd / "deep-research.json", allow_clarification=False)
    _script_full_run(chat_models, tavily_client)
    report_path = tmp_path / "artifacts" / "final.md"

    code, out, err = _invoke_cli(
        ["run", "-q", "-o", str(report_path), "Compare rail routes."],
        cwd=cwd,
        stdout_isatty=True,
    )

    assert code == 0
    assert out == ""
    assert err == ""
    assert "# Rail Schedule" in report_path.read_text(encoding="utf-8")


def test_c10_partial_exits_zero_and_failed_writes_only_to_stderr(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    chat_models: ScriptedChatModels,
    tavily_client: ScriptedTavilyClient,
) -> None:
    """Scenario C10: `partial` exits 0 with report; `failed` exits 1 without touching `-o`/`stdout`."""
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "xdg"))
    cwd = tmp_path / "project"
    cwd.mkdir()
    _write_scripted_config(cwd / "deep-research.json", allow_clarification=False)
    request = httpx.Request("POST", "https://provider.example")
    outage = httpx.HTTPStatusError(
        "Service unavailable",
        request=request,
        response=httpx.Response(503, request=request),
    )

    # Partial run: report_reviewer fails, grounded report still delivered.
    _script_full_run(chat_models, tavily_client)
    chat_models.script("report_reviewer", outage)
    partial_code, partial_out, partial_err = _invoke_cli(
        ["run", "Compare rail routes."],
        cwd=cwd,
    )
    assert partial_code == 0
    assert "> **Limitations and recovery**" in partial_out
    assert "partial" in partial_err

    # Failed run: scoping research_brief fails; stdout and -o stay untouched.
    chat_models.script("research_brief", outage)
    failed_output = tmp_path / "must_not_exist.md"
    failed_code, failed_out, failed_err = _invoke_cli(
        ["run", "-o", str(failed_output), "Compare rail routes."],
        cwd=cwd,
    )
    assert failed_code == 1
    assert failed_out == ""
    assert not failed_output.exists()
    assert "Research Could Not Be Completed" in failed_err


def test_c11_eof_at_interactive_prompt_exits_130(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Scenario C11: Ctrl+D / EOF at interactive prompt exits 130 cleanly."""
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "xdg"))
    cwd = tmp_path / "project"
    cwd.mkdir()

    code, out, err = _invoke_cli(
        ["run"],
        cwd=cwd,
        stdin_text="",
        stdin_isatty=True,
    )

    assert code == 130
    assert out == ""
    assert "Interrupted." in err


def test_c12_python_module_entrypoint_help_and_version() -> None:
    """Scenario C12: `python -m deep_research --help` and `--version` succeed cleanly."""
    help_proc = subprocess.run(
        [sys.executable, "-m", "deep_research", "--help"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert help_proc.returncode == 0
    assert "run" in help_proc.stdout
    assert "config" in help_proc.stdout
    assert "doctor" in help_proc.stdout

    version_proc = subprocess.run(
        [sys.executable, "-m", "deep_research", "--version"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert version_proc.returncode == 0
    assert "deep-research" in version_proc.stdout


def test_piped_output_is_utf8_under_legacy_code_page(tmp_path: Path) -> None:
    """Redirected output stays UTF-8 when the platform default cannot encode it."""
    cwd = tmp_path / "proje\u015f"
    cwd.mkdir()

    process = subprocess.run(
        [sys.executable, "-m", "deep_research", "config", "path"],
        cwd=cwd,
        env={**os.environ, "PYTHONIOENCODING": "cp1252", "XDG_CONFIG_HOME": str(tmp_path / "xdg")},
        capture_output=True,
        check=False,
    )

    assert process.returncode == 0, process.stderr
    assert "\u015f" in process.stdout.decode("utf-8")


def test_piped_input_is_utf8_under_legacy_code_page(tmp_path: Path) -> None:
    """Piped config JSON is decoded as UTF-8, with or without a byte order mark."""
    config_json = '{"default_model": "openai:\u015fehir"}'

    for encoding in ("utf-8", "utf-8-sig"):
        process = subprocess.run(
            [sys.executable, "-m", "deep_research", "config", "show", "--raw", "--config", "-"],
            cwd=tmp_path,
            env={
                **os.environ,
                "PYTHONIOENCODING": "cp1252",
                "XDG_CONFIG_HOME": str(tmp_path / "xdg"),
            },
            input=config_json.encode(encoding),
            capture_output=True,
            check=False,
        )

        assert process.returncode == 0, process.stderr
        assert json.loads(process.stdout)["default_model"] == "openai:\u015fehir"

"""Unit tests for Rich progress rendering, logging hygiene, and report delivery."""

from __future__ import annotations

import io
import logging
import warnings
from typing import TYPE_CHECKING

from rich.console import Console

from delve_anything.cli.rendering import (
    ProgressDisplay,
    configure_cli_logging,
    deliver_report,
    prompt_clarification_answer,
    render_config_json,
    render_config_paths,
    render_diagnostic_report,
    render_error,
    render_telemetry_summary,
)
from delve_anything.cli.runner import RunEvent, RunOutcome, UsageSummary
from delve_anything.cli.settings import DiagnosticCheck, DiagnosticReport, DiscoveredPath
from delve_anything.schemas.recovery import RecoveryEvent, RunStatus

if TYPE_CHECKING:
    from pathlib import Path


def _build_console(buffer: io.StringIO, *, is_terminal: bool) -> Console:
    return Console(
        file=buffer,
        force_terminal=is_terminal,
        no_color=not is_terminal,
        width=100,
    )


def _build_outcome(
    *,
    final_report: str = "# Final Report\n\nGrounded findings [1].\n",
    run_status: RunStatus = "completed",
    cost: float | None = 0.0123,
    recovery_events: tuple[RecoveryEvent, ...] = (),
) -> RunOutcome:
    return RunOutcome(
        thread_id="cli-test1234",
        final_report=final_report,
        run_status=run_status,
        recovery_events=recovery_events,
        usage=UsageSummary(
            llm_calls=5,
            input_tokens=2000,
            cache_read_tokens=1000,
            output_tokens=400,
            reasoning_tokens=120,
            total_cost_usd=cost,
        ),
        elapsed_seconds=4.2,
    )


def test_configure_cli_logging_silences_non_critical_by_default_and_routes_verbose_to_stderr() -> (
    None
):
    stderr_buffer = io.StringIO()
    stderr_console = _build_console(stderr_buffer, is_terminal=False)
    app_logger = logging.getLogger("delve_anything.cli.test_probe")

    configure_cli_logging(verbose=False, stderr_console=stderr_console)
    app_logger.warning("should stay silent")
    assert "should stay silent" not in stderr_buffer.getvalue()

    configure_cli_logging(verbose=True, stderr_console=stderr_console)
    app_logger.warning("visible in verbose")
    assert "visible in verbose" in stderr_buffer.getvalue()

    # Restore silent root logging after test.
    configure_cli_logging(verbose=False, stderr_console=stderr_console)


def test_library_warnings_are_shown_only_in_verbose_mode() -> None:
    stderr_buffer = io.StringIO()
    stderr_console = _build_console(stderr_buffer, is_terminal=False)

    try:
        with warnings.catch_warnings(record=True) as shown_directly:
            # Earlier CLI tests may have left capturing on with a stale hook.
            logging.captureWarnings(False)
            configure_cli_logging(verbose=False, stderr_console=stderr_console)
            warnings.warn("library noise", stacklevel=1)
            assert shown_directly == []
            assert "library noise" not in stderr_buffer.getvalue()

            configure_cli_logging(verbose=True, stderr_console=stderr_console)
            warnings.warn("useful detail", stacklevel=1)
            assert "useful detail" in stderr_buffer.getvalue()
    finally:
        logging.captureWarnings(False)
        configure_cli_logging(verbose=False, stderr_console=stderr_console)


def test_progress_display_filters_verbose_and_quiet_modes() -> None:
    default_buf = io.StringIO()
    default_console = _build_console(default_buf, is_terminal=False)
    events = (
        RunEvent(
            kind="milestone", stage="scoping", message="Created research plan with 2 task(s)."
        ),
        RunEvent(kind="verbose", stage="scoping", message="Plan task t1: inspect docs"),
        RunEvent(
            kind="recovery",
            stage="research",
            message="Switched to fallback model.",
            severity="warning",
            detail="conduct_research · fallback_model_used (rate_limit, absorbed)",
        ),
    )

    with ProgressDisplay(default_console, quiet=False, verbose=False) as display:
        for event in events:
            display.emit(event)

    default_out = default_buf.getvalue()
    assert "Created research plan with 2 task(s)." in default_out
    assert "Switched to fallback model." in default_out
    assert "Plan task t1: inspect docs" not in default_out
    assert "fallback_model_used" not in default_out

    verbose_buf = io.StringIO()
    verbose_console = _build_console(verbose_buf, is_terminal=False)
    with ProgressDisplay(verbose_console, quiet=False, verbose=True) as display:
        for event in events:
            display.emit(event)

    verbose_out = verbose_buf.getvalue()
    assert "Plan task t1: inspect docs" in verbose_out
    assert "fallback_model_used" in verbose_out

    quiet_buf = io.StringIO()
    quiet_console = _build_console(quiet_buf, is_terminal=False)
    with ProgressDisplay(quiet_console, quiet=True, verbose=False) as display:
        for event in events:
            display.emit(event)
        display.warn("fallback key missing")
        display.notice("non-interactive stdin")

    assert quiet_buf.getvalue() == ""


def test_prompt_clarification_answer_prints_question_on_stderr_and_returns_input() -> None:
    stderr_buf = io.StringIO()
    stderr_console = _build_console(stderr_buf, is_terminal=False)

    with ProgressDisplay(stderr_console, quiet=False, verbose=False) as progress:
        answer = prompt_clarification_answer(
            "Which region should I focus on?",
            progress=progress,
            stderr_console=stderr_console,
            input_fn=lambda: "Europe",
        )

    assert answer == "Europe"
    assert "Which region should I focus on?" in stderr_buf.getvalue()


def test_deliver_report_writes_output_file_and_suppresses_stdout(tmp_path: Path) -> None:
    stdout_buf = io.StringIO()
    stderr_buf = io.StringIO()
    output_file = tmp_path / "reports" / "out.md"
    outcome = _build_outcome(final_report="# Title\n\nBody text.\n")

    delivered = deliver_report(
        outcome,
        stdout_console=_build_console(stdout_buf, is_terminal=True),
        stderr_console=_build_console(stderr_buf, is_terminal=False),
        stdout_stream=stdout_buf,
        raw=False,
        output_path=output_file,
    )

    assert delivered is True
    assert output_file.read_text(encoding="utf-8") == "# Title\n\nBody text.\n"
    assert stdout_buf.getvalue() == ""


def test_deliver_report_output_file_is_utf8_with_lf_line_endings(tmp_path: Path) -> None:
    output_path = tmp_path / "report.md"
    report = "# \u0130stanbul\n\nBody\n"

    deliver_report(
        _build_outcome(final_report=report),
        stdout_console=Console(file=io.StringIO()),
        stderr_console=Console(file=io.StringIO()),
        stdout_stream=io.StringIO(),
        raw=False,
        output_path=output_path,
    )

    assert output_path.read_bytes() == report.encode("utf-8")


def test_deliver_report_writes_raw_markdown_when_piped_or_raw_flag() -> None:
    stdout_buf = io.StringIO()
    stderr_buf = io.StringIO()
    outcome = _build_outcome(final_report="# Raw Report\n\nExact **markdown**.")

    delivered = deliver_report(
        outcome,
        stdout_console=_build_console(stdout_buf, is_terminal=True),
        stderr_console=_build_console(stderr_buf, is_terminal=False),
        stdout_stream=stdout_buf,
        raw=True,
        output_path=None,
    )

    assert delivered is True
    assert stdout_buf.getvalue() == "# Raw Report\n\nExact **markdown**.\n"
    assert "\x1b[" not in stdout_buf.getvalue()


def test_deliver_report_renders_rich_markdown_on_tty_when_not_raw() -> None:
    stdout_buf = io.StringIO()
    stderr_buf = io.StringIO()
    outcome = _build_outcome(final_report="# Rich Heading\n\nBody paragraph.")

    delivered = deliver_report(
        outcome,
        stdout_console=_build_console(stdout_buf, is_terminal=True),
        stderr_console=_build_console(stderr_buf, is_terminal=False),
        stdout_stream=stdout_buf,
        raw=False,
        output_path=None,
    )

    assert delivered is True
    assert "Rich Heading" in stdout_buf.getvalue()
    assert "Body paragraph." in stdout_buf.getvalue()


def test_deliver_report_on_failed_status_writes_only_to_stderr_and_skips_output_file(
    tmp_path: Path,
) -> None:
    stdout_buf = io.StringIO()
    stderr_buf = io.StringIO()
    output_file = tmp_path / "should_not_exist.md"
    outcome = _build_outcome(
        final_report="# Research Could Not Be Completed\n\nThe scoping phase could not finish.",
        run_status="failed",
    )

    delivered = deliver_report(
        outcome,
        stdout_console=_build_console(stdout_buf, is_terminal=False),
        stderr_console=_build_console(stderr_buf, is_terminal=False),
        stdout_stream=stdout_buf,
        raw=False,
        output_path=output_file,
    )

    assert delivered is False
    assert stdout_buf.getvalue() == ""
    assert not output_file.exists()
    assert "Research Could Not Be Completed" in stderr_buf.getvalue()


def test_render_telemetry_summary_displays_metrics_status_cost_and_saved_path(
    tmp_path: Path,
) -> None:
    stderr_buf = io.StringIO()
    stderr_console = _build_console(stderr_buf, is_terminal=False)
    output_file = tmp_path / "report.md"
    outcome = _build_outcome(
        run_status="partial",
        cost=0.0456,
        recovery_events=(
            RecoveryEvent(
                stage="writing",
                node="review_report",
                severity="warning",
                impact="material",
                error_category="provider_5xx",
                action_taken="bypass_report_review",
                message="Review unavailable.",
            ),
        ),
    )

    render_telemetry_summary(outcome, stderr_console=stderr_console, output_path=output_file)

    text = stderr_buf.getvalue()
    assert "Partial in 4.2s" in text
    assert "5 calls" in text
    assert "2.0K in (50.0% cached)" in text
    assert "400 out" in text
    assert "$0.0456" in text
    assert str(output_file) in text

    verbose_buf = io.StringIO()
    verbose_console = _build_console(verbose_buf, is_terminal=False)
    render_telemetry_summary(
        outcome,
        stderr_console=verbose_console,
        output_path=output_file,
        verbose=True,
    )
    verbose_text = verbose_buf.getvalue()
    assert "Partial in 4.2s" in verbose_text
    assert "calls=5" in verbose_text
    assert "in=2,000" in verbose_text
    assert "cached=1,000 (50.0%)" in verbose_text
    assert "out=400" in verbose_text
    assert "reasoning=120" in verbose_text
    assert "cost=$0.0456" in verbose_text


def test_progress_display_groups_stages_and_preserves_bracketed_task_ids() -> None:
    buf = io.StringIO()
    console = _build_console(buf, is_terminal=False)
    events = (
        RunEvent(kind="milestone", stage="scoping", message="Brief ready"),
        RunEvent(
            kind="milestone",
            stage="supervision",
            message="Round 1 · sent 1 sub-agent (red)",
            symbol="→",
        ),
        RunEvent(
            kind="verbose",
            stage="research",
            message='searching: "example"',
            task_id="red",
        ),
        RunEvent(
            kind="recovery",
            stage="research",
            message="Retrying search",
            severity="warning",
            task_id="red",
        ),
        RunEvent(kind="milestone", stage="research", message="red checked in (1/1)"),
        RunEvent(kind="milestone", stage="writing", message="First draft written (2 sources)"),
    )

    with ProgressDisplay(console, quiet=False, verbose=True) as display:
        for event in events:
            display.emit(event)

    output = buf.getvalue()
    assert output.count("Scoping\n") == 1
    assert output.count("Supervisor\n") == 1
    assert output.count("Writer\n") == 1
    assert "[red]" in output
    assert "! Recovery [red]" in output
    assert "→ Round 1 · sent 1 sub-agent (red)" in output
    assert "✓ red checked in (1/1)" in output


def test_progress_display_truncates_long_spinner_status_to_single_line() -> None:
    buf = io.StringIO()
    console = Console(file=buf, force_terminal=True, no_color=True, width=60)
    captured_statuses: list[str] = []

    with ProgressDisplay(console, quiet=False, verbose=False) as display:
        assert display._status is not None
        original_update = display._status.update

        def record_update(status: object = None, **kwargs: object) -> None:
            if isinstance(status, str):
                captured_statuses.append(status)
            original_update(status, **kwargs)  # type: ignore[arg-type]

        display._status.update = record_update  # type: ignore[method-assign]
        display.emit(
            RunEvent(
                kind="progress",
                stage="research",
                task_id="very_long_research_task_identifier_name",
                message="Verifying claims against sources...",
            )
        )

    assert len(captured_statuses) == 1
    rendered_plain = console.render_str(captured_statuses[0]).plain
    assert rendered_plain.endswith("...")
    assert len(rendered_plain) + 2 < console.width


def test_render_config_and_diagnostic_views_write_clean_output(tmp_path: Path) -> None:
    json_buf = io.StringIO()
    raw_json = '{\n  "default_model": "openai:gpt-6-luna"\n}\n'
    render_config_json(
        raw_json,
        stdout_console=_build_console(json_buf, is_terminal=False),
        stdout_stream=json_buf,
        raw=False,
    )
    assert json_buf.getvalue() == raw_json

    paths_buf = io.StringIO()
    paths = (
        DiscoveredPath(
            label="Project config",
            path=tmp_path / "delve-anything.json",
            exists=True,
            kind="config",
        ),
        DiscoveredPath(label="Project .env", path=tmp_path / ".env", exists=False, kind="env"),
    )
    render_config_paths(paths, stdout_console=_build_console(paths_buf, is_terminal=False))
    assert "delve-anything.json" in paths_buf.getvalue()
    assert ".env" in paths_buf.getvalue()

    doctor_buf = io.StringIO()
    report = DiagnosticReport(
        paths=paths,
        checks=(
            DiagnosticCheck(
                name="Search provider (tavily)",
                status="ok",
                detail="TAVILY_API_KEY is set.",
                is_required=True,
            ),
            DiagnosticCheck(
                name="Fallback LLM provider (anthropic)",
                status="warning",
                detail="Missing ANTHROPIC_API_KEY.",
                is_required=False,
            ),
        ),
    )
    render_diagnostic_report(report, stdout_console=_build_console(doctor_buf, is_terminal=False))
    assert "TAVILY_API_KEY is set." in doctor_buf.getvalue()
    assert "Missing ANTHROPIC_API_KEY." in doctor_buf.getvalue()

    err_buf = io.StringIO()
    render_error("Bad bracket [value]", stderr_console=_build_console(err_buf, is_terminal=False))
    assert "Bad bracket [value]" in err_buf.getvalue()


def test_render_error_does_not_hard_wrap_long_messages() -> None:
    err_buf = io.StringIO()
    long_path = (
        "/tmp/pytest-of-runner/pytest-0/test_failed_save_prints_report_and_exits_1/report.md"
    )
    message = (
        f"Could not save the report to {long_path}: No space left on device. Printing it instead."
    )

    render_error(message, stderr_console=_build_console(err_buf, is_terminal=False))

    assert err_buf.getvalue() == f"Error: {message}\n"

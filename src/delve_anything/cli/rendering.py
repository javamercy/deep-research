"""Rich terminal rendering, hybrid progress spinner, logging hygiene, and output delivery."""

from __future__ import annotations

import logging
import time
from contextlib import contextmanager
from typing import TYPE_CHECKING, Final, Self

from rich.logging import RichHandler
from rich.markdown import Markdown
from rich.markup import escape
from rich.table import Table
from rich.traceback import Traceback

if TYPE_CHECKING:
    from collections.abc import Callable, Generator, Sequence
    from pathlib import Path
    from types import TracebackType
    from typing import TextIO

    from rich.console import Console
    from rich.status import Status

    from delve_anything.cli.runner import RunEvent, RunOutcome
    from delve_anything.cli.settings import DiagnosticReport, DiscoveredPath

_STAGE_LABELS: Final[dict[str, str]] = {
    "scoping": "Scoping",
    "supervision": "Supervision",
    "research": "Research",
    "writing": "Writing",
}
_STATUS_STYLES: Final[dict[str, str]] = {
    "completed": "bold green",
    "partial": "bold yellow",
    "failed": "bold red",
}
_CHECK_BADGES: Final[dict[str, str]] = {
    "ok": "[bold green]OK[/bold green]",
    "warning": "[bold yellow]WARN[/bold yellow]",
    "error": "[bold red]FAIL[/bold red]",
    "info": "[dim]INFO[/dim]",
}
_SEVERITY_STYLES: Final[dict[str, str]] = {
    "info": "dim",
    "warning": "yellow",
    "error": "bold red",
}


def _format_elapsed(started_at: float) -> str:
    elapsed = max(0, int(time.monotonic() - started_at))
    minutes, seconds = divmod(elapsed, 60)
    return f"{minutes:02d}:{seconds:02d}"


def _format_stage(stage: str) -> str:
    return _STAGE_LABELS.get(stage, stage.capitalize())


def _format_duration_seconds(seconds: float) -> str:
    if seconds >= 60.0:
        minutes, remainder = divmod(seconds, 60.0)
        return f"{int(minutes)}m {remainder:.1f}s"
    return f"{seconds:.1f}s"


def _ensure_trailing_newline(text: str) -> str:
    return text if text.endswith("\n") else f"{text}\n"


def configure_cli_logging(*, verbose: bool, stderr_console: Console) -> None:
    """Silence library logs and warnings by default, or route them to `stderr` in verbose mode."""
    logging.captureWarnings(True)
    root_logger = logging.getLogger()
    root_logger.handlers.clear()
    app_logger = logging.getLogger("delve_anything")

    if not verbose:
        root_logger.setLevel(logging.CRITICAL)
        app_logger.setLevel(logging.CRITICAL)
        root_logger.addHandler(logging.NullHandler())
        return

    rich_handler = RichHandler(
        console=stderr_console,
        show_path=False,
        rich_tracebacks=False,
        markup=False,
    )
    root_logger.setLevel(logging.WARNING)
    app_logger.setLevel(logging.INFO)
    root_logger.addHandler(rich_handler)


class ProgressDisplay:
    """Hybrid `Rich.Status` spinner and timestamped milestone log on `stderr`.

    Uses a live spinner only when `stderr` is an interactive TTY and `quiet` is
    false; degrades to append-only timestamped lines on non-TTY streams.
    """

    def __init__(
        self,
        stderr_console: Console,
        *,
        quiet: bool = False,
        verbose: bool = False,
        started_at: float | None = None,
    ) -> None:
        self._console = stderr_console
        self._quiet = quiet
        self._verbose = verbose
        self._started_at = time.monotonic() if started_at is None else started_at
        self._status: Status | None = None
        self._is_active = False

    def __enter__(self) -> Self:
        self._is_active = True
        if not self._quiet and self._console.is_terminal:
            self._status = self._console.status(
                "[bold cyan]Starting deep research...[/bold cyan]",
                spinner="dots",
            )
            self._status.start()
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc_val: BaseException | None,
        exc_tb: TracebackType | None,
    ) -> None:
        del exc_type, exc_val, exc_tb
        self._is_active = False
        if self._status is not None:
            self._status.stop()
            self._status = None

    @contextmanager
    def pause_for_prompt(self) -> Generator[None]:
        """Pause the active spinner cleanly around an interactive terminal prompt."""
        was_running = self._status is not None
        if self._status is not None:
            self._status.stop()
        try:
            yield
        finally:
            if was_running and self._is_active and self._status is not None:
                self._status.start()

    def warn(self, message: str) -> None:
        """Emit a non-blocking yellow warning line unless `quiet` is enabled."""
        if self._quiet:
            return
        self._console.print(f"[yellow]Warning:[/yellow] {escape(message)}")

    def notice(self, message: str) -> None:
        """Emit a dim informational notice unless `quiet` is enabled."""
        if self._quiet:
            return
        self._console.print(f"[dim]Note: {escape(message)}[/dim]")

    def emit(self, event: RunEvent) -> None:
        """Render a normalized `RunEvent` to `stderr` according to verbosity and TTY state."""
        if self._quiet:
            return
        if event.kind == "verbose" and not self._verbose:
            return

        timestamp = _format_elapsed(self._started_at)
        stage_label = _format_stage(event.stage)
        task_prefix = f"[{escape(event.task_id)}] " if event.task_id else ""
        safe_message = escape(event.message)

        if event.kind == "progress":
            if self._status is not None:
                self._status.update(
                    f"[bold cyan]{stage_label}[/bold cyan] · {task_prefix}{safe_message}"
                )
            if self._status is None or self._verbose:
                self._console.print(
                    f"[dim][{timestamp}][/dim] [cyan]{stage_label}[/cyan] · "
                    f"[dim]{task_prefix}{safe_message}[/dim]"
                )
            return

        if event.kind == "milestone":
            self._console.print(
                f"[dim][{timestamp}][/dim] [bold cyan]{stage_label}[/bold cyan] · "
                f"{task_prefix}{safe_message}"
            )
            return

        if event.kind == "recovery":
            style = _SEVERITY_STYLES.get(event.severity, "yellow")
            detail_suffix = (
                f" [dim]({escape(event.detail)})[/dim]" if self._verbose and event.detail else ""
            )
            self._console.print(
                f"[dim][{timestamp}][/dim] [{style}]{stage_label} recovery[/{style}] · "
                f"{task_prefix}{safe_message}{detail_suffix}"
            )
            return

        self._console.print(f"[dim][{timestamp}] {stage_label} · {task_prefix}{safe_message}[/dim]")


def prompt_research_question(
    stderr_console: Console,
    *,
    input_fn: Callable[[], str] = input,
) -> str:
    """Prompt interactively on `stderr` for a research question and read one line."""
    stderr_console.print("[bold]Research question:[/bold] ", end="", highlight=False)
    stderr_console.file.flush()
    return input_fn()


def prompt_clarification_answer(
    question: str,
    *,
    progress: ProgressDisplay,
    stderr_console: Console,
    input_fn: Callable[[], str] = input,
) -> str:
    """Pause progress, show a scoping clarification question on `stderr`, and read the reply."""
    with progress.pause_for_prompt():
        stderr_console.print()
        stderr_console.print("[bold yellow]Clarification needed:[/bold yellow]")
        stderr_console.print(escape(question))
        stderr_console.print(
            "[dim](Press Enter to skip and proceed with assumptions)[/dim]",
        )
        stderr_console.print("[bold]Your answer:[/bold] ", end="", highlight=False)
        stderr_console.file.flush()
        return input_fn()


def render_telemetry_summary(
    outcome: RunOutcome,
    *,
    stderr_console: Console,
    output_path: Path | None = None,
) -> None:
    """Render a concise end-of-run status, token, cache, cost, and file summary on `stderr`."""
    status_style = _STATUS_STYLES.get(outcome.run_status, "bold")
    duration = _format_duration_seconds(outcome.elapsed_seconds)
    usage = outcome.usage

    metrics: list[str] = [
        f"calls={usage.llm_calls}",
        f"in={usage.input_tokens:,}",
    ]
    if usage.cache_read_tokens > 0:
        metrics.append(f"cached={usage.cache_read_tokens:,} ({usage.cache_hit_rate * 100:.1f}%)")
    metrics.append(f"out={usage.output_tokens:,}")
    if usage.reasoning_tokens > 0:
        metrics.append(f"reasoning={usage.reasoning_tokens:,}")
    if usage.total_cost_usd is not None:
        metrics.append(f"cost=${usage.total_cost_usd:.4f}")

    stderr_console.print()
    stderr_console.print(
        f"[{status_style}]Run {outcome.run_status}[/{status_style}] "
        f"[dim]({duration})[/dim] · {' | '.join(metrics)}"
    )

    significant_events = [
        event for event in outcome.recovery_events if event.impact in ("material", "fatal")
    ]
    if significant_events:
        stderr_console.print(
            f"[yellow]Recovery notices:[/yellow] {len(significant_events)} "
            f"material/fatal event(s) recorded."
        )

    if output_path is not None and outcome.run_status != "failed":
        stderr_console.print(
            f"[green]Saved report:[/green] {escape(str(output_path))}",
            soft_wrap=True,
        )


def deliver_report(
    outcome: RunOutcome,
    *,
    stdout_console: Console,
    stderr_console: Console,
    stdout_stream: TextIO,
    raw: bool,
    output_path: Path | None,
) -> bool:
    """Deliver `outcome.final_report` to file or `stdout`, or render failure summary to `stderr`.

    If `output_path` cannot be written, the raw report goes to `stdout` instead
    so that finished research is never lost.

    Returns:
        `True` when a grounded report (`completed` or `partial`) was delivered
        as requested. `False` when it could not be saved to `output_path`, or
        when the run failed (in which case neither `stdout` nor `output_path`
        is written).
    """
    if outcome.run_status == "failed" or not outcome.final_report.strip():
        failure_text = outcome.final_report.strip() or "Research failed without producing a report."
        stderr_console.print()
        if stderr_console.is_terminal:
            stderr_console.print(Markdown(failure_text))
        else:
            stderr_console.print(escape(failure_text))
        return False

    if output_path is not None:
        try:
            output_path.parent.mkdir(parents=True, exist_ok=True)
            output_path.write_text(outcome.final_report, encoding="utf-8", newline="\n")
        except OSError as exc:
            render_error(
                f"Could not save the report to {output_path}: {exc}. Printing it instead.",
                stderr_console=stderr_console,
            )
            stdout_stream.write(_ensure_trailing_newline(outcome.final_report))
            stdout_stream.flush()
            return False
        return True

    if stdout_console.is_terminal and not raw:
        stdout_console.print(Markdown(outcome.final_report))
    else:
        stdout_stream.write(_ensure_trailing_newline(outcome.final_report))
        stdout_stream.flush()
    return True


def render_config_json(
    json_text: str,
    *,
    stdout_console: Console,
    stdout_stream: TextIO,
    raw: bool,
) -> None:
    """Write resolved configuration JSON to `stdout` (styled on TTY unless `raw` is true)."""
    if stdout_console.is_terminal and not raw:
        stdout_console.print_json(json_text)
        return

    stdout_stream.write(_ensure_trailing_newline(json_text))
    stdout_stream.flush()


def render_config_paths(
    paths: Sequence[DiscoveredPath],
    *,
    stdout_console: Console,
) -> None:
    """Render discovered config and `.env` paths in precedence order to `stdout`."""
    if not stdout_console.is_terminal:
        for entry in paths:
            status = "exists" if entry.exists else "missing"
            stdout_console.print(
                f"{entry.kind} | {entry.label} | {escape(str(entry.path))} | {status}",
                soft_wrap=True,
            )
        return

    table = Table(title="Configuration & Environment Paths (highest precedence first)")
    table.add_column("Type", style="cyan", no_wrap=True)
    table.add_column("Source", no_wrap=True)
    table.add_column("Path", overflow="fold")
    table.add_column("Status", no_wrap=True)

    for entry in paths:
        status = "[green]exists[/green]" if entry.exists else "[dim]missing[/dim]"
        table.add_row(entry.kind, entry.label, escape(str(entry.path)), status)

    stdout_console.print(table)


def render_diagnostic_report(
    report: DiagnosticReport,
    *,
    stdout_console: Console,
) -> None:
    """Render the `doctor` offline diagnostic report to `stdout`."""
    if report.paths:
        render_config_paths(report.paths, stdout_console=stdout_console)
        stdout_console.print()

    table = Table(title="Environment Diagnostics")
    table.add_column("Status", no_wrap=True)
    table.add_column("Check")
    table.add_column("Details", overflow="fold")

    for check in report.checks:
        badge = _CHECK_BADGES.get(check.status, check.status)
        table.add_row(badge, escape(check.name), escape(check.detail))

    stdout_console.print(table)
    if report.has_required_failures:
        stdout_console.print(
            f"[bold red]Doctor found {len(report.required_failures)} required issue(s).[/bold red]"
        )
    elif report.warnings:
        stdout_console.print(
            f"[bold yellow]Doctor passed with {len(report.warnings)} warning(s).[/bold yellow]"
        )
    else:
        stdout_console.print("[bold green]All required checks passed.[/bold green]")


def render_error(
    message: str,
    *,
    stderr_console: Console,
    exc: BaseException | None = None,
    show_traceback: bool = False,
) -> None:
    """Render a concise error message (and optional Rich traceback) to `stderr`."""
    stderr_console.print(f"[bold red]Error:[/bold red] {escape(message)}", soft_wrap=True)
    if show_traceback and exc is not None:
        traceback_renderable = Traceback.from_exception(type(exc), exc, exc.__traceback__)
        stderr_console.print(traceback_renderable)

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
    "supervision": "Supervisor",
    "research": "Supervisor",
    "writing": "Writer",
}
_STATUS_DISPLAY: Final[dict[str, tuple[str, str]]] = {
    "completed": ("Completed", "bold green"),
    "partial": ("Partial", "bold yellow"),
    "failed": ("Failed", "bold red"),
}
_MILESTONE_SYMBOL_STYLES: Final[dict[str, str]] = {
    "✓": "green",
    "→": "cyan",
    "+": "magenta",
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


def _format_compact_tokens(count: int) -> str:
    if count >= 1_000_000:
        return f"{count / 1_000_000:.2f}M"
    if count >= 1_000:
        return f"{count / 1_000:.1f}K"
    return str(count)


def _ensure_trailing_newline(text: str) -> str:
    return text if text.endswith("\n") else f"{text}\n"


def _truncate_single_line(text: str, *, max_width: int) -> str:
    """Clamp plain text to a single terminal line so Rich spinners never wrap."""
    single_line = " ".join(text.split())
    if len(single_line) <= max_width:
        return single_line
    if max_width <= 3:
        return single_line[: max(0, max_width)]
    return f"{single_line[: max_width - 3].rstrip()}..."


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
    """Hybrid `Rich.Status` spinner and stage-grouped timestamped log on `stderr`.

    Groups output under `Scoping`, `Supervisor`, and `Writer` stage headers.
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
        self._current_stage_label: str | None = None

    def __enter__(self) -> Self:
        self._is_active = True
        if not self._quiet and self._console.is_terminal:
            self._status = self._console.status(
                "[bold cyan]Warming up...[/bold cyan]",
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

    def ensure_stage(self, stage: str) -> str:
        """Print a bold stage header once when entering a new top-level stage."""
        stage_label = _format_stage(stage)
        if not self._quiet and self._current_stage_label != stage_label:
            self._console.print()
            self._console.print(f"[bold cyan]{stage_label}[/bold cyan]")
            self._current_stage_label = stage_label
        return stage_label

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

        stage_label = self.ensure_stage(event.stage)
        escaped_timestamp = escape(f"[{_format_elapsed(self._started_at)}]")
        task_prefix = escape(f"[{event.task_id}] ") if event.task_id else ""
        safe_message = escape(event.message)

        if event.kind == "progress":
            if self._status is not None:
                # Spinner dots + space take 2 columns; `stage_label · ` takes len + 3.
                prefix_width = 2 + len(stage_label) + 3
                available_body_width = max(16, self._console.width - prefix_width - 1)
                plain_body = (
                    f"[{event.task_id}] {event.message}" if event.task_id else event.message
                )
                truncated_body = _truncate_single_line(plain_body, max_width=available_body_width)
                self._status.update(
                    f"[bold cyan]{stage_label}[/bold cyan] [dim]·[/dim] {escape(truncated_body)}"
                )
            if self._status is None or self._verbose:
                self._console.print(
                    f"  [dim]{escaped_timestamp}   {task_prefix}{safe_message}[/dim]"
                )
            return

        if event.kind == "milestone":
            symbol_style = _MILESTONE_SYMBOL_STYLES.get(event.symbol, "green")
            self._console.print(
                f"  [dim]{escaped_timestamp}[/dim] [{symbol_style}]{event.symbol}[/{symbol_style}] "
                f"{task_prefix}{safe_message}"
            )
            return

        if event.kind == "recovery":
            style = _SEVERITY_STYLES.get(event.severity, "yellow")
            task_scope = escape(f" [{event.task_id}]") if event.task_id else ""
            detail_suffix = (
                f" [dim]({escape(event.detail)})[/dim]" if self._verbose and event.detail else ""
            )
            self._console.print(
                f"  [dim]{escaped_timestamp}[/dim] [{style}]! Recovery{task_scope}[/{style}] · "
                f"{safe_message}{detail_suffix}"
            )
            return

        self._console.print(f"  [dim]{escaped_timestamp}   {task_prefix}{safe_message}[/dim]")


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
        progress.ensure_stage("scoping")
        stderr_console.print("  [bold yellow]Clarification needed[/bold yellow]")
        stderr_console.print(f"  {escape(question)}")
        stderr_console.print(
            "  [dim](Press Enter to skip and proceed with assumptions)[/dim]",
        )
        stderr_console.print("  [bold]Your answer:[/bold] ", end="", highlight=False)
        stderr_console.file.flush()
        return input_fn()


def render_telemetry_summary(
    outcome: RunOutcome,
    *,
    stderr_console: Console,
    output_path: Path | None = None,
    verbose: bool = False,
) -> None:
    """Render an end-of-run status, token, cache, cost, and file summary on `stderr`.

    Uses compact token counts (`1.25M`, `184.2K`) by default and exact raw
    counts (including reasoning tokens) when `verbose` is true.
    """
    status_label, status_style = _STATUS_DISPLAY.get(
        outcome.run_status, (outcome.run_status.capitalize(), "bold")
    )
    duration = _format_duration_seconds(outcome.elapsed_seconds)
    usage = outcome.usage

    if verbose:
        verbose_metrics: list[str] = [
            f"calls={usage.llm_calls}",
            f"in={usage.input_tokens:,}",
        ]
        if usage.cache_read_tokens > 0:
            verbose_metrics.append(
                f"cached={usage.cache_read_tokens:,} ({usage.cache_hit_rate * 100:.1f}%)"
            )
        verbose_metrics.append(f"out={usage.output_tokens:,}")
        if usage.reasoning_tokens > 0:
            verbose_metrics.append(f"reasoning={usage.reasoning_tokens:,}")
        if usage.total_cost_usd is not None:
            verbose_metrics.append(f"cost=${usage.total_cost_usd:.4f}")
        metrics_text = " | ".join(verbose_metrics)
    else:
        call_word = "call" if usage.llm_calls == 1 else "calls"
        in_metric = f"{_format_compact_tokens(usage.input_tokens)} in"
        if usage.cache_read_tokens > 0:
            in_metric = f"{in_metric} ({usage.cache_hit_rate * 100:.1f}% cached)"
        compact_metrics: list[str] = [
            f"{usage.llm_calls} {call_word}",
            in_metric,
            f"{_format_compact_tokens(usage.output_tokens)} out",
        ]
        if usage.total_cost_usd is not None:
            compact_metrics.append(f"${usage.total_cost_usd:.4f}")
        metrics_text = " · ".join(compact_metrics)

    stderr_console.print()
    stderr_console.print(
        f"[{status_style}]{status_label} in {duration}[/{status_style}] [dim]·[/dim] {metrics_text}"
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

"""Top-level `delve-anything` CLI subcommands, argument parsing, and exit-code mapping."""

from __future__ import annotations

import argparse
import asyncio
import importlib.metadata
import io
import sys
from contextlib import ExitStack, redirect_stderr, redirect_stdout
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Final

from rich.console import Console

from delve_anything.cli.rendering import (
    ProgressDisplay,
    configure_cli_logging,
    deliver_report,
    prompt_clarification_answer,
    prompt_research_question,
    render_config_json,
    render_config_paths,
    render_diagnostic_report,
    render_error,
    render_telemetry_summary,
)
from delve_anything.cli.runner import run_research_session
from delve_anything.cli.settings import (
    CliUsageError,
    DiagnosticCheck,
    DiagnosticReport,
    diagnose_configuration,
    discover_config_paths,
    ensure_output_path_usable,
    ensure_required_checks,
    format_configuration_json,
    load_configuration,
    load_layered_env,
    resolve_user_config_dir,
    write_init_config_file,
)

if TYPE_CHECKING:
    from collections.abc import Sequence
    from typing import TextIO

_PACKAGE_NAME: Final[str] = "delve-anything"
_FALLBACK_VERSION: Final[str] = "0.0.0"
_STDIN_SENTINEL: Final[str] = "-"
_USER_CONFIG_FILENAME: Final[str] = "config.json"
_PROJECT_CONFIG_FILENAME: Final[str] = "delve-anything.json"

_EXIT_SUCCESS: Final[int] = 0
_EXIT_FAILURE: Final[int] = 1
_EXIT_USAGE_ERROR: Final[int] = 2
_EXIT_INTERRUPTED: Final[int] = 130


@dataclass(frozen=True, slots=True)
class _RunOptions:
    question: str | None
    model: str | None
    config: str | None
    env_file: Path | None
    output: Path | None
    no_clarify: bool
    raw: bool
    quiet: bool
    verbose: bool


@dataclass(frozen=True, slots=True)
class _ConfigInitOptions:
    model: str | None
    local: bool
    output: Path | None
    force: bool


@dataclass(frozen=True, slots=True)
class _ConfigShowOptions:
    model: str | None
    config: str | None
    env_file: Path | None
    raw: bool


@dataclass(frozen=True, slots=True)
class _ConfigPathOptions:
    config: Path | None
    env_file: Path | None


@dataclass(frozen=True, slots=True)
class _DoctorOptions:
    config: str | None
    env_file: Path | None


type _CommandOptions = (
    _RunOptions | _ConfigInitOptions | _ConfigShowOptions | _ConfigPathOptions | _DoctorOptions
)


def _resolve_package_version() -> str:
    try:
        return importlib.metadata.version(_PACKAGE_NAME)
    except importlib.metadata.PackageNotFoundError:
        return _FALLBACK_VERSION


def _build_argument_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog=_PACKAGE_NAME,
        description="Run multi-agent deep research, manage JSON configuration, and verify setup.",
    )
    parser.add_argument(
        "--version",
        action="version",
        version=f"%(prog)s {_resolve_package_version()}",
    )

    subparsers = parser.add_subparsers(dest="command", required=True)

    run_parser = subparsers.add_parser(
        "run",
        help="Run a full end-to-end deep research job.",
        description="Execute deep_research_graph for a question and write the Markdown report.",
    )
    run_parser.add_argument(
        "question",
        nargs="?",
        default=None,
        help="Research question (omit to read from piped stdin or an interactive prompt).",
    )
    run_parser.add_argument(
        "--model",
        default=None,
        metavar="PROVIDER:MODEL",
        help="Override all 11 LLM roles for this run using clean provider defaults.",
    )
    run_parser.add_argument(
        "--config",
        default=None,
        metavar="PATH",
        help="Path to a Configuration JSON file, or '-' to read config JSON from stdin.",
    )
    run_parser.add_argument(
        "--env-file",
        type=Path,
        default=None,
        metavar="PATH",
        help="Explicit .env file loaded ahead of project and user .env files.",
    )
    run_parser.add_argument(
        "-o",
        "--output",
        type=Path,
        default=None,
        metavar="PATH",
        help="Write raw UTF-8 Markdown report to PATH and suppress stdout output.",
    )
    run_parser.add_argument(
        "--no-clarify",
        action="store_true",
        help="Disable interactive scoping clarification questions.",
    )
    run_parser.add_argument(
        "--raw",
        action="store_true",
        help="Write raw Markdown to stdout even when connected to an interactive TTY.",
    )
    verbosity_group = run_parser.add_mutually_exclusive_group()
    verbosity_group.add_argument(
        "-q",
        "--quiet",
        action="store_true",
        help="Suppress progress, warnings, notices, and telemetry on stderr.",
    )
    verbosity_group.add_argument(
        "-v",
        "--verbose",
        action="store_true",
        help="Show detailed queries, plan updates, recovery metadata, and structured logs on stderr.",
    )

    config_parser = subparsers.add_parser(
        "config",
        help="Initialize, inspect, or locate configuration files.",
    )
    config_subparsers = config_parser.add_subparsers(dest="config_command", required=True)

    init_parser = config_subparsers.add_parser(
        "init",
        help="Write a complete editable Configuration JSON file.",
    )
    init_parser.add_argument(
        "--model",
        default=None,
        metavar="PROVIDER:MODEL",
        help="Populate default_model and all 11 roles with clean provider defaults for this model.",
    )
    init_target_group = init_parser.add_mutually_exclusive_group()
    init_target_group.add_argument(
        "--local",
        action="store_true",
        help="Write to ./delve-anything.json instead of the user config directory.",
    )
    init_target_group.add_argument(
        "-o",
        "--output",
        type=Path,
        default=None,
        metavar="PATH",
        help="Explicit destination path for the generated config JSON file.",
    )
    init_parser.add_argument(
        "--force",
        action="store_true",
        help="Overwrite the destination file if it already exists.",
    )

    show_parser = config_subparsers.add_parser(
        "show",
        help="Print the effective merged Configuration as JSON.",
    )
    show_parser.add_argument(
        "--model",
        default=None,
        metavar="PROVIDER:MODEL",
        help="Preview with a single-model override across all 11 roles.",
    )
    show_parser.add_argument(
        "--config",
        default=None,
        metavar="PATH",
        help="Path to a Configuration JSON file, or '-' to read config JSON from stdin.",
    )
    show_parser.add_argument(
        "--env-file",
        type=Path,
        default=None,
        metavar="PATH",
        help="Explicit .env file loaded before resolving Configuration.",
    )
    show_parser.add_argument(
        "--raw",
        action="store_true",
        help="Print plain JSON without syntax highlighting.",
    )

    path_parser = config_subparsers.add_parser(
        "path",
        help="Show discovered config and .env paths in precedence order.",
    )
    path_parser.add_argument(
        "--config",
        type=Path,
        default=None,
        metavar="PATH",
        help="Optional explicit config file path to include in the listing.",
    )
    path_parser.add_argument(
        "--env-file",
        type=Path,
        default=None,
        metavar="PATH",
        help="Optional explicit .env file path to include in the listing.",
    )

    doctor_parser = subparsers.add_parser(
        "doctor",
        help="Run offline environment, config, API key, and tracing diagnostics.",
    )
    doctor_parser.add_argument(
        "--config",
        default=None,
        metavar="PATH",
        help="Path to a Configuration JSON file, or '-' to read config JSON from stdin.",
    )
    doctor_parser.add_argument(
        "--env-file",
        type=Path,
        default=None,
        metavar="PATH",
        help="Explicit .env file loaded before running diagnostics.",
    )

    return parser


def _parse_options(argv: Sequence[str] | None) -> _CommandOptions:
    parser = _build_argument_parser()
    namespace = parser.parse_args(list(argv) if argv is not None else None)

    if namespace.command == "run":
        return _RunOptions(
            question=namespace.question,
            model=namespace.model,
            config=namespace.config,
            env_file=namespace.env_file,
            output=namespace.output,
            no_clarify=bool(namespace.no_clarify),
            raw=bool(namespace.raw),
            quiet=bool(namespace.quiet),
            verbose=bool(namespace.verbose),
        )

    if namespace.command == "config":
        if namespace.config_command == "init":
            return _ConfigInitOptions(
                model=namespace.model,
                local=bool(namespace.local),
                output=namespace.output,
                force=bool(namespace.force),
            )
        if namespace.config_command == "show":
            return _ConfigShowOptions(
                model=namespace.model,
                config=namespace.config,
                env_file=namespace.env_file,
                raw=bool(namespace.raw),
            )
        return _ConfigPathOptions(
            config=namespace.config,
            env_file=namespace.env_file,
        )

    return _DoctorOptions(
        config=namespace.config,
        env_file=namespace.env_file,
    )


def _read_interactive_line(stdin_stream: TextIO) -> str:
    if stdin_stream is sys.stdin:
        return input()
    line = stdin_stream.readline()
    if line == "":
        raise EOFError
    return line.rstrip("\r\n")


def _resolve_question(
    options: _RunOptions,
    *,
    stdin_stream: TextIO,
    is_stdin_tty: bool,
    stderr_console: Console,
) -> str:
    if options.config == _STDIN_SENTINEL and not (options.question and options.question.strip()):
        raise CliUsageError(
            "`--config -` reads configuration JSON from stdin and requires `question` "
            "as a positional argument."
        )

    if options.question is not None:
        raw_question = options.question
    elif not is_stdin_tty:
        raw_question = stdin_stream.read()
    else:
        raw_question = prompt_research_question(
            stderr_console,
            input_fn=lambda: _read_interactive_line(stdin_stream),
        )

    cleaned = raw_question.strip()
    if not cleaned:
        raise CliUsageError("Research question must not be empty.")
    return cleaned


def _execute_run(
    options: _RunOptions,
    *,
    cwd: Path,
    user_config_dir: Path,
    stdin_stream: TextIO,
    stdout_stream: TextIO,
    is_stdin_tty: bool,
    stdout_console: Console,
    stderr_console: Console,
) -> int:
    configure_cli_logging(verbose=options.verbose, stderr_console=stderr_console)

    if options.config == _STDIN_SENTINEL and not (options.question and options.question.strip()):
        raise CliUsageError(
            "`--config -` reads configuration JSON from stdin and requires `question` "
            "as a positional argument."
        )

    if options.output is not None:
        ensure_output_path_usable(options.output)

    load_layered_env(
        cwd=cwd,
        user_config_dir=user_config_dir,
        explicit_env_file=options.env_file,
    )

    stdin_config_text = stdin_stream.read() if options.config == _STDIN_SENTINEL else None
    question = _resolve_question(
        options,
        stdin_stream=stdin_stream,
        is_stdin_tty=is_stdin_tty,
        stderr_console=stderr_console,
    )

    configuration = load_configuration(
        cwd=cwd,
        user_config_dir=user_config_dir,
        explicit_config=options.config,
        stdin_text=stdin_config_text,
        model_override=options.model,
        allow_clarification_override=False if options.no_clarify else None,
    )
    auto_disabled_clarification = False
    if configuration.allow_clarification and (
        not is_stdin_tty or options.config == _STDIN_SENTINEL
    ):
        configuration = configuration.with_updates(allow_clarification=False)
        auto_disabled_clarification = True

    explicit_config_path = (
        Path(options.config)
        if options.config is not None and options.config != _STDIN_SENTINEL
        else None
    )
    paths = discover_config_paths(
        cwd=cwd,
        user_config_dir=user_config_dir,
        explicit_config=explicit_config_path,
        explicit_env_file=options.env_file,
    )
    diagnostic_report = diagnose_configuration(configuration, paths=paths)
    ensure_required_checks(diagnostic_report, user_config_dir=user_config_dir)

    with ProgressDisplay(
        stderr_console,
        quiet=options.quiet,
        verbose=options.verbose,
    ) as progress:
        for warning in diagnostic_report.warnings:
            progress.warn(f"{warning.name}: {warning.detail}")
        if auto_disabled_clarification:
            progress.notice(
                "Clarification disabled automatically because stdin is not interactive."
            )

        outcome = asyncio.run(
            run_research_session(
                question=question,
                configuration=configuration,
                on_event=progress.emit,
                prompt_clarification=lambda prompt_text: prompt_clarification_answer(
                    prompt_text,
                    progress=progress,
                    stderr_console=stderr_console,
                    input_fn=lambda: _read_interactive_line(stdin_stream),
                ),
            )
        )

    is_delivered = deliver_report(
        outcome,
        stdout_console=stdout_console,
        stderr_console=stderr_console,
        stdout_stream=stdout_stream,
        raw=options.raw,
        output_path=options.output,
    )
    if not options.quiet:
        render_telemetry_summary(
            outcome,
            stderr_console=stderr_console,
            output_path=options.output if is_delivered else None,
            verbose=options.verbose,
        )

    return _EXIT_SUCCESS if is_delivered else _EXIT_FAILURE


def _execute_config_init(
    options: _ConfigInitOptions,
    *,
    cwd: Path,
    user_config_dir: Path,
    stderr_console: Console,
) -> int:
    if options.output is not None:
        target = options.output
    elif options.local:
        target = cwd / _PROJECT_CONFIG_FILENAME
    else:
        target = user_config_dir / _USER_CONFIG_FILENAME

    written_path = write_init_config_file(
        target,
        model=options.model,
        force=options.force,
    )
    stderr_console.print(f"[green]Wrote config file:[/green] {written_path}", soft_wrap=True)
    return _EXIT_SUCCESS


def _execute_config_show(
    options: _ConfigShowOptions,
    *,
    cwd: Path,
    user_config_dir: Path,
    stdin_stream: TextIO,
    stdout_stream: TextIO,
    stdout_console: Console,
) -> int:
    load_layered_env(
        cwd=cwd,
        user_config_dir=user_config_dir,
        explicit_env_file=options.env_file,
    )
    stdin_config_text = stdin_stream.read() if options.config == _STDIN_SENTINEL else None
    configuration = load_configuration(
        cwd=cwd,
        user_config_dir=user_config_dir,
        explicit_config=options.config,
        stdin_text=stdin_config_text,
        model_override=options.model,
    )
    render_config_json(
        format_configuration_json(configuration),
        stdout_console=stdout_console,
        stdout_stream=stdout_stream,
        raw=options.raw,
    )
    return _EXIT_SUCCESS


def _execute_config_path(
    options: _ConfigPathOptions,
    *,
    cwd: Path,
    user_config_dir: Path,
    stdout_console: Console,
) -> int:
    paths = discover_config_paths(
        cwd=cwd,
        user_config_dir=user_config_dir,
        explicit_config=options.config,
        explicit_env_file=options.env_file,
    )
    render_config_paths(paths, stdout_console=stdout_console)
    return _EXIT_SUCCESS


def _execute_doctor(
    options: _DoctorOptions,
    *,
    cwd: Path,
    user_config_dir: Path,
    stdin_stream: TextIO,
    stdout_console: Console,
) -> int:
    explicit_config_path = (
        Path(options.config)
        if options.config is not None and options.config != _STDIN_SENTINEL
        else None
    )
    paths = discover_config_paths(
        cwd=cwd,
        user_config_dir=user_config_dir,
        explicit_config=explicit_config_path,
        explicit_env_file=options.env_file,
    )
    try:
        load_layered_env(
            cwd=cwd,
            user_config_dir=user_config_dir,
            explicit_env_file=options.env_file,
        )
        stdin_config_text = stdin_stream.read() if options.config == _STDIN_SENTINEL else None
        configuration = load_configuration(
            cwd=cwd,
            user_config_dir=user_config_dir,
            explicit_config=options.config,
            stdin_text=stdin_config_text,
        )
    except CliUsageError as exc:
        failure_report = DiagnosticReport(
            paths=paths,
            checks=(
                DiagnosticCheck(
                    name="Configuration & environment",
                    status="error",
                    detail=str(exc),
                    is_required=True,
                ),
            ),
        )
        render_diagnostic_report(failure_report, stdout_console=stdout_console)
        return _EXIT_FAILURE

    diagnostic_report = diagnose_configuration(configuration, paths=paths)
    full_report = DiagnosticReport(
        paths=diagnostic_report.paths,
        checks=(
            DiagnosticCheck(
                name="Configuration schema",
                status="ok",
                detail="Valid Configuration JSON.",
                is_required=True,
            ),
            *diagnostic_report.checks,
        ),
    )
    render_diagnostic_report(full_report, stdout_console=stdout_console)
    return _EXIT_FAILURE if full_report.has_required_failures else _EXIT_SUCCESS


def run_cli(
    argv: Sequence[str] | None = None,
    *,
    cwd: Path | None = None,
    stdin: TextIO | None = None,
    stdout: TextIO | None = None,
    stderr: TextIO | None = None,
    stdin_isatty: bool | None = None,
    stdout_isatty: bool | None = None,
    stderr_isatty: bool | None = None,
) -> int:
    """Parse CLI arguments, execute the selected subcommand, and return an exit code.

    Accepts optional stream, working directory, and TTY overrides so the full
    CLI lifecycle can be tested deterministically without patching `sys`.
    """
    resolved_cwd = Path.cwd() if cwd is None else cwd
    stdin_stream = sys.stdin if stdin is None else stdin
    stdout_stream = sys.stdout if stdout is None else stdout
    stderr_stream = sys.stderr if stderr is None else stderr

    is_stdin_tty = stdin_stream.isatty() if stdin_isatty is None else stdin_isatty
    is_stdout_tty = stdout_stream.isatty() if stdout_isatty is None else stdout_isatty
    is_stderr_tty = stderr_stream.isatty() if stderr_isatty is None else stderr_isatty

    stdout_console = Console(
        file=stdout_stream,
        force_terminal=is_stdout_tty,
        no_color=not is_stdout_tty,
    )
    stderr_console = Console(
        file=stderr_stream,
        force_terminal=is_stderr_tty,
        no_color=not is_stderr_tty,
    )

    verbose_errors = False
    try:
        with ExitStack() as stack:
            if stdout is not None:
                stack.enter_context(redirect_stdout(stdout_stream))
            if stderr is not None:
                stack.enter_context(redirect_stderr(stderr_stream))
            options = _parse_options(argv)

        user_config_dir = resolve_user_config_dir()
        if isinstance(options, _RunOptions):
            verbose_errors = options.verbose
            return _execute_run(
                options,
                cwd=resolved_cwd,
                user_config_dir=user_config_dir,
                stdin_stream=stdin_stream,
                stdout_stream=stdout_stream,
                is_stdin_tty=is_stdin_tty,
                stdout_console=stdout_console,
                stderr_console=stderr_console,
            )

        if isinstance(options, _ConfigInitOptions):
            return _execute_config_init(
                options,
                cwd=resolved_cwd,
                user_config_dir=user_config_dir,
                stderr_console=stderr_console,
            )

        if isinstance(options, _ConfigShowOptions):
            return _execute_config_show(
                options,
                cwd=resolved_cwd,
                user_config_dir=user_config_dir,
                stdin_stream=stdin_stream,
                stdout_stream=stdout_stream,
                stdout_console=stdout_console,
            )

        if isinstance(options, _ConfigPathOptions):
            return _execute_config_path(
                options,
                cwd=resolved_cwd,
                user_config_dir=user_config_dir,
                stdout_console=stdout_console,
            )

        return _execute_doctor(
            options,
            cwd=resolved_cwd,
            user_config_dir=user_config_dir,
            stdin_stream=stdin_stream,
            stdout_console=stdout_console,
        )
    except SystemExit as exc:
        if isinstance(exc.code, int):
            return exc.code
        return _EXIT_FAILURE if exc.code else _EXIT_SUCCESS
    except CliUsageError as exc:
        render_error(str(exc), stderr_console=stderr_console)
        return _EXIT_USAGE_ERROR
    except (KeyboardInterrupt, EOFError):
        stderr_console.print("\nInterrupted.")
        return _EXIT_INTERRUPTED
    except Exception as exc:
        render_error(
            str(exc) or exc.__class__.__name__,
            stderr_console=stderr_console,
            exc=exc,
            show_traceback=verbose_errors,
        )
        return _EXIT_FAILURE


def _use_utf8_for_redirected_streams() -> None:
    """Make piped and redirected standard streams UTF-8 on every platform.

    Windows otherwise uses a legacy code page, which garbles non-ASCII input
    and can fail while writing a finished report. Interactive consoles already
    handle Unicode and are left unchanged.
    """
    if isinstance(sys.stdin, io.TextIOWrapper) and not sys.stdin.isatty():
        sys.stdin.reconfigure(encoding="utf-8-sig")
    if isinstance(sys.stdout, io.TextIOWrapper) and not sys.stdout.isatty():
        sys.stdout.reconfigure(encoding="utf-8", errors="backslashreplace", newline="\n")
    if isinstance(sys.stderr, io.TextIOWrapper) and not sys.stderr.isatty():
        sys.stderr.reconfigure(encoding="utf-8", errors="backslashreplace")


def main() -> None:
    """CLI entry point for `delve-anything` and `python -m delve_anything`."""
    _use_utf8_for_redirected_streams()
    raise SystemExit(run_cli())

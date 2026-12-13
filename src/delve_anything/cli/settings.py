"""Layered `.env` loading, JSON configuration resolution, and credential diagnostics."""

from __future__ import annotations

import importlib.util
import json
import os
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Final, Literal

from dotenv import load_dotenv
from pydantic import ValidationError

from delve_anything.configuration import (
    LLM_CONFIG_FIELD_NAMES,
    Configuration,
    LLMModelConfig,
)
from delve_anything.models import parse_model_spec

if TYPE_CHECKING:
    from collections.abc import Callable, Mapping, Sequence

_APP_DIR_NAME: Final[str] = "delve-anything"
_USER_CONFIG_FILENAME: Final[str] = "config.json"
_PROJECT_CONFIG_FILENAME: Final[str] = "delve-anything.json"
_DOTENV_FILENAME: Final[str] = ".env"
_STDIN_SENTINEL: Final[str] = "-"
_XDG_CONFIG_HOME_ENV: Final[str] = "XDG_CONFIG_HOME"
_TAVILY_API_KEY_ENV: Final[str] = "TAVILY_API_KEY"
_LANGSMITH_TRACING_ENV: Final[str] = "LANGSMITH_TRACING"
_LANGSMITH_API_KEY_ENV: Final[str] = "LANGSMITH_API_KEY"
_GOOGLE_GENAI_PACKAGE: Final[str] = "langchain_google_genai"

_PROVIDER_API_KEY_ENVS: Final[Mapping[str, tuple[str, ...]]] = {
    "openrouter": ("OPENROUTER_API_KEY",),
    "openai": ("OPENAI_API_KEY",),
    "anthropic": ("ANTHROPIC_API_KEY",),
    "google_genai": ("GOOGLE_API_KEY", "GEMINI_API_KEY"),
}
_KEYLESS_PROVIDERS: Final[frozenset[str]] = frozenset({"ollama"})
_TRUTHY_ENV_VALUES: Final[frozenset[str]] = frozenset({"1", "true", "yes", "on"})

PathKind = Literal["config", "env"]
CheckStatus = Literal["ok", "warning", "error", "info"]


class CliUsageError(Exception):
    """Raised for invalid CLI arguments, configuration errors, or missing setup."""


@dataclass(frozen=True, slots=True)
class DiscoveredPath:
    """Single candidate configuration or `.env` file path inspected by the CLI."""

    label: str
    path: Path
    exists: bool
    kind: PathKind


@dataclass(frozen=True, slots=True)
class DiagnosticCheck:
    """Result of one offline environment or credential check."""

    name: str
    status: CheckStatus
    detail: str
    is_required: bool


@dataclass(frozen=True, slots=True)
class DiagnosticReport:
    """Aggregated offline diagnostic report for `run` validation and `doctor`."""

    paths: tuple[DiscoveredPath, ...]
    checks: tuple[DiagnosticCheck, ...]

    @property
    def has_required_failures(self) -> bool:
        """Whether any required check failed."""
        return any(check.is_required and check.status == "error" for check in self.checks)

    @property
    def required_failures(self) -> tuple[DiagnosticCheck, ...]:
        """Required checks that failed with status `'error'`."""
        return tuple(
            check for check in self.checks if check.is_required and check.status == "error"
        )

    @property
    def warnings(self) -> tuple[DiagnosticCheck, ...]:
        """Non-blocking diagnostic warnings."""
        return tuple(check for check in self.checks if check.status == "warning")


def _default_is_package_installed(package_name: str) -> bool:
    return importlib.util.find_spec(package_name) is not None


def _has_non_blank_env(env: Mapping[str, str], variable_name: str) -> bool:
    raw = env.get(variable_name)
    return bool(raw and raw.strip())


def _normalize_model_spec(raw_model: str) -> str:
    try:
        provider, model_id = parse_model_spec(raw_model)
    except ValueError as exc:
        raise CliUsageError(str(exc)) from exc
    return f"{provider}:{model_id}"


def _parse_json_object(raw_text: str, *, source_label: str) -> dict[str, object]:
    try:
        parsed: object = json.loads(raw_text)
    except json.JSONDecodeError as exc:
        raise CliUsageError(
            f"Invalid JSON in {source_label} (line {exc.lineno}, column {exc.colno}): {exc.msg}"
        ) from exc

    if not isinstance(parsed, dict):
        raise CliUsageError(
            f"Configuration in {source_label} must be a JSON object, got {type(parsed).__name__}."
        )

    return {str(key): value for key, value in parsed.items()}


def _read_json_file(path: Path, *, required: bool) -> dict[str, object]:
    if not path.is_file():
        if required:
            raise CliUsageError(f"Configuration file not found: {path}")
        return {}

    try:
        raw_text = path.read_text(encoding="utf-8-sig")
    except (OSError, UnicodeDecodeError) as exc:
        raise CliUsageError(f"Could not read configuration file {path}: {exc}") from exc

    return _parse_json_object(raw_text, source_label=str(path))


def _format_validation_error(exc: ValidationError) -> str:
    lines: list[str] = ["Invalid Configuration:"]
    for error in exc.errors():
        location = ".".join(str(part) for part in error["loc"]) or "<root>"
        lines.append(f"  - {location}: {error['msg']}")
    return "\n".join(lines)


def _collect_role_providers(
    configuration: Configuration,
) -> tuple[tuple[str, ...], tuple[str, ...]]:
    """Return deduplicated `(primary_providers, fallback_only_providers)` in encounter order."""
    primary: dict[str, None] = {}
    fallbacks: dict[str, None] = {}

    for field_name in LLM_CONFIG_FIELD_NAMES:
        role_config: LLMModelConfig = getattr(configuration, field_name)
        primary_provider, _ = parse_model_spec(role_config.model)
        primary.setdefault(primary_provider, None)
        for fallback in role_config.fallback_models:
            fallback_provider, _ = parse_model_spec(fallback.model)
            fallbacks.setdefault(fallback_provider, None)

    fallback_only = tuple(provider for provider in fallbacks if provider not in primary)
    return tuple(primary), fallback_only


def _check_provider(
    provider: str,
    *,
    env: Mapping[str, str],
    is_required: bool,
    is_package_installed: Callable[[str], bool],
) -> tuple[DiagnosticCheck, ...]:
    tier = "Primary" if is_required else "Fallback"
    failure_status: CheckStatus = "error" if is_required else "warning"

    if provider in _KEYLESS_PROVIDERS:
        return (
            DiagnosticCheck(
                name=f"{tier} LLM provider ({provider})",
                status="ok",
                detail="No API key required (local Ollama server).",
                is_required=is_required,
            ),
        )

    expected_vars = _PROVIDER_API_KEY_ENVS.get(provider)
    if expected_vars is None:
        return (
            DiagnosticCheck(
                name=f"{tier} LLM provider ({provider})",
                status="info",
                detail="Custom LangChain provider; strict credential check skipped.",
                is_required=False,
            ),
        )

    checks: list[DiagnosticCheck] = []
    present_var = next((var for var in expected_vars if _has_non_blank_env(env, var)), None)
    if present_var is not None:
        checks.append(
            DiagnosticCheck(
                name=f"{tier} LLM provider ({provider})",
                status="ok",
                detail=f"{present_var} is set.",
                is_required=is_required,
            )
        )
    else:
        expected_label = " or ".join(expected_vars)
        checks.append(
            DiagnosticCheck(
                name=f"{tier} LLM provider ({provider})",
                status=failure_status,
                detail=f"Missing {expected_label}.",
                is_required=is_required,
            )
        )

    if provider == "google_genai":
        if is_package_installed(_GOOGLE_GENAI_PACKAGE):
            checks.append(
                DiagnosticCheck(
                    name=f"{tier} LLM package ({provider})",
                    status="ok",
                    detail=f"{_GOOGLE_GENAI_PACKAGE} is installed.",
                    is_required=is_required,
                )
            )
        else:
            checks.append(
                DiagnosticCheck(
                    name=f"{tier} LLM package ({provider})",
                    status=failure_status,
                    detail=(
                        f"Missing optional package {_GOOGLE_GENAI_PACKAGE}. "
                        'Install with `uvx --from ".[google]"` or `uv sync --extra google`.'
                    ),
                    is_required=is_required,
                )
            )

    return tuple(checks)


def _build_langsmith_check(env: Mapping[str, str]) -> DiagnosticCheck:
    raw_tracing = env.get(_LANGSMITH_TRACING_ENV, "").strip().lower()
    is_tracing_enabled = raw_tracing in _TRUTHY_ENV_VALUES
    has_key = _has_non_blank_env(env, _LANGSMITH_API_KEY_ENV)

    if is_tracing_enabled and has_key:
        return DiagnosticCheck(
            name="LangSmith tracing",
            status="ok",
            detail="Enabled (LANGSMITH_API_KEY is set).",
            is_required=False,
        )
    if is_tracing_enabled:
        return DiagnosticCheck(
            name="LangSmith tracing",
            status="warning",
            detail="LANGSMITH_TRACING is enabled, but LANGSMITH_API_KEY is missing.",
            is_required=False,
        )
    return DiagnosticCheck(
        name="LangSmith tracing",
        status="info",
        detail="Disabled (set LANGSMITH_TRACING=true and LANGSMITH_API_KEY to enable).",
        is_required=False,
    )


def resolve_user_config_dir(
    *,
    env: Mapping[str, str] | None = None,
    home: Path | None = None,
) -> Path:
    """Resolve the user-level config directory using `$XDG_CONFIG_HOME` or `~/.config`.

    Args:
        env: Optional environment mapping; defaults to `os.environ`.
        home: Optional home directory override; defaults to `Path.home()`.
    """
    source_env = os.environ if env is None else env
    raw_xdg = source_env.get(_XDG_CONFIG_HOME_ENV)
    if raw_xdg and raw_xdg.strip():
        return Path(raw_xdg.strip()).expanduser() / _APP_DIR_NAME

    base_home = Path.home() if home is None else home
    return base_home / ".config" / _APP_DIR_NAME


def discover_config_paths(
    *,
    cwd: Path,
    user_config_dir: Path,
    explicit_config: Path | None = None,
    explicit_env_file: Path | None = None,
) -> tuple[DiscoveredPath, ...]:
    """Return candidate config and `.env` paths in highest-to-lowest precedence order."""
    entries: list[DiscoveredPath] = []
    if explicit_config is not None:
        entries.append(
            DiscoveredPath(
                label="Explicit config (--config)",
                path=explicit_config,
                exists=explicit_config.is_file(),
                kind="config",
            )
        )

    project_config = cwd / _PROJECT_CONFIG_FILENAME
    user_config = user_config_dir / _USER_CONFIG_FILENAME
    entries.extend(
        (
            DiscoveredPath(
                label="Project config",
                path=project_config,
                exists=project_config.is_file(),
                kind="config",
            ),
            DiscoveredPath(
                label="User config",
                path=user_config,
                exists=user_config.is_file(),
                kind="config",
            ),
        )
    )

    if explicit_env_file is not None:
        entries.append(
            DiscoveredPath(
                label="Explicit env (--env-file)",
                path=explicit_env_file,
                exists=explicit_env_file.is_file(),
                kind="env",
            )
        )

    project_env = cwd / _DOTENV_FILENAME
    user_env = user_config_dir / _DOTENV_FILENAME
    entries.extend(
        (
            DiscoveredPath(
                label="Project .env",
                path=project_env,
                exists=project_env.is_file(),
                kind="env",
            ),
            DiscoveredPath(
                label="User .env",
                path=user_env,
                exists=user_env.is_file(),
                kind="env",
            ),
        )
    )
    return tuple(entries)


def load_layered_env(
    *,
    cwd: Path,
    user_config_dir: Path,
    explicit_env_file: Path | None = None,
) -> tuple[Path, ...]:
    """Load `.env` layers into `os.environ` without overwriting higher-precedence keys.

    Applies layers in strict precedence order: existing shell environment,
    `explicit_env_file` (required if passed), `./.env`, then
    `<user_config_dir>/.env`.

    Returns:
        Tuple of `.env` paths loaded, in precedence order.

    Raises:
        CliUsageError: If `explicit_env_file` does not exist or any candidate
            `.env` file cannot be read.
    """
    loaded: list[Path] = []
    seen_resolved: set[Path] = set()

    candidates: list[tuple[Path, bool]] = []
    if explicit_env_file is not None:
        candidates.append((explicit_env_file, True))
    candidates.append((cwd / _DOTENV_FILENAME, False))
    candidates.append((user_config_dir / _DOTENV_FILENAME, False))

    for candidate, is_required in candidates:
        if not candidate.is_file():
            if is_required:
                raise CliUsageError(f"Environment file not found: {candidate}")
            continue

        resolved = candidate.resolve()
        if resolved in seen_resolved:
            continue
        seen_resolved.add(resolved)

        try:
            candidate.read_text(encoding="utf-8")
        except (OSError, UnicodeDecodeError) as exc:
            raise CliUsageError(f"Could not read environment file {candidate}: {exc}") from exc

        load_dotenv(dotenv_path=candidate, override=False)
        loaded.append(candidate)

    return tuple(loaded)


def load_configuration(
    *,
    cwd: Path,
    user_config_dir: Path,
    explicit_config: str | Path | None = None,
    stdin_text: str | None = None,
    model_override: str | None = None,
    allow_clarification_override: bool | None = None,
) -> Configuration:
    """Merge layered JSON config files, env vars, and CLI overrides into `Configuration`.

    Precedence (highest to lowest): `allow_clarification_override` /
    `model_override`, `explicit_config` (path or `'-'` for `stdin_text`),
    `./delve-anything.json`, `<user_config_dir>/config.json`,
    `DELVE_ANYTHING_*` environment variables, and `Configuration` defaults.

    Raises:
        CliUsageError: If an explicit config file is missing, any config JSON
            is malformed or not an object, `model_override` is invalid, or
            Pydantic validation fails.
    """
    user_data = _read_json_file(user_config_dir / _USER_CONFIG_FILENAME, required=False)
    cwd_data = _read_json_file(cwd / _PROJECT_CONFIG_FILENAME, required=False)

    explicit_data: dict[str, object] = {}
    if explicit_config == _STDIN_SENTINEL:
        if stdin_text is None:
            raise CliUsageError("Expected configuration JSON on stdin for `--config -`.")
        explicit_data = _parse_json_object(stdin_text, source_label="stdin (`--config -`)")
    elif explicit_config is not None:
        explicit_data = _read_json_file(Path(explicit_config), required=True)

    merged: dict[str, object] = {**user_data, **cwd_data, **explicit_data}

    if model_override is not None:
        normalized_model = _normalize_model_spec(model_override)
        merged["default_model"] = normalized_model
        for role_field in LLM_CONFIG_FIELD_NAMES:
            merged[role_field] = LLMModelConfig(model=normalized_model)

    if allow_clarification_override is not None:
        merged["allow_clarification"] = allow_clarification_override

    try:
        return Configuration.model_validate(merged)
    except ValidationError as exc:
        raise CliUsageError(_format_validation_error(exc)) from exc


def build_init_config_json(*, model: str | None = None) -> str:
    """Serialize a full, editable `Configuration` JSON payload with `as_of: null`.

    Args:
        model: Optional `'provider:model'` identifier applied cleanly to
            `default_model` and all 11 `*_llm_config` roles.

    Raises:
        CliUsageError: If `model` is not a valid `'provider:model'` spec.
    """
    if model is not None:
        normalized_model = _normalize_model_spec(model)
        role_overrides: dict[str, object] = {
            "default_model": normalized_model,
            **{
                role_field: LLMModelConfig(model=normalized_model)
                for role_field in LLM_CONFIG_FIELD_NAMES
            },
        }
        configuration = Configuration.model_validate(role_overrides)
    else:
        configuration = Configuration()

    payload = configuration.model_dump(mode="json")
    payload["as_of"] = None
    return json.dumps(payload, indent=2) + "\n"


def ensure_output_path_usable(output_path: Path) -> None:
    """Reject an unusable report path before a run spends time and money.

    Leaves the filesystem unchanged, so a failed run never creates folders or
    touches an existing report.

    Raises:
        CliUsageError: If `output_path` is a directory or cannot be written.
    """
    message = f"Cannot write the report to {output_path}"
    try:
        if output_path.is_dir():
            raise CliUsageError(f"{message}: it is a folder. Include a file name.")
        if output_path.exists():
            # Append mode checks write access without changing the contents.
            with output_path.open("ab"):
                return

        existing_parent = next(
            parent for parent in output_path.absolute().parents if parent.exists()
        )
    except OSError as exc:
        raise CliUsageError(f"{message}: {exc.strerror or exc}") from exc

    if not existing_parent.is_dir():
        raise CliUsageError(f"{message}: {existing_parent} is not a folder.")
    if not os.access(existing_parent, os.W_OK | os.X_OK):
        raise CliUsageError(f"{message}: no permission to write in {existing_parent}.")


def write_init_config_file(
    target_path: Path,
    *,
    model: str | None = None,
    force: bool = False,
) -> Path:
    """Write a starter full `Configuration` JSON file to `target_path`.

    Raises:
        CliUsageError: If `target_path` exists and `force` is false, `model` is
            invalid, or the file cannot be written.
    """
    if target_path.exists() and not force:
        raise CliUsageError(
            f"Config file already exists: {target_path}. Pass --force to overwrite."
        )

    content = build_init_config_json(model=model)
    try:
        target_path.parent.mkdir(parents=True, exist_ok=True)
        target_path.write_text(content, encoding="utf-8", newline="\n")
    except OSError as exc:
        raise CliUsageError(f"Could not write configuration file {target_path}: {exc}") from exc

    return target_path


def format_configuration_json(configuration: Configuration) -> str:
    """Serialize a resolved `Configuration` instance as pretty-printed JSON."""
    return json.dumps(configuration.model_dump(mode="json"), indent=2) + "\n"


def diagnose_configuration(
    configuration: Configuration,
    *,
    env: Mapping[str, str] | None = None,
    paths: Sequence[DiscoveredPath] = (),
    is_package_installed: Callable[[str], bool] | None = None,
) -> DiagnosticReport:
    """Run offline credential, package, and tracing diagnostics for `configuration`.

    Checks `TAVILY_API_KEY` (required), every unique primary LLM provider across
    the 11 role configs (required), every unique fallback-only LLM provider
    across `fallback_models` (warning only), and LangSmith tracing status
    (informational).
    """
    source_env = os.environ if env is None else env
    package_checker = (
        _default_is_package_installed if is_package_installed is None else is_package_installed
    )

    checks: list[DiagnosticCheck] = []
    if _has_non_blank_env(source_env, _TAVILY_API_KEY_ENV):
        checks.append(
            DiagnosticCheck(
                name="Search provider (tavily)",
                status="ok",
                detail=f"{_TAVILY_API_KEY_ENV} is set.",
                is_required=True,
            )
        )
    else:
        checks.append(
            DiagnosticCheck(
                name="Search provider (tavily)",
                status="error",
                detail=f"Missing {_TAVILY_API_KEY_ENV}.",
                is_required=True,
            )
        )

    primary_providers, fallback_providers = _collect_role_providers(configuration)
    for provider in primary_providers:
        checks.extend(
            _check_provider(
                provider,
                env=source_env,
                is_required=True,
                is_package_installed=package_checker,
            )
        )

    for provider in fallback_providers:
        checks.extend(
            _check_provider(
                provider,
                env=source_env,
                is_required=False,
                is_package_installed=package_checker,
            )
        )

    checks.append(_build_langsmith_check(source_env))
    return DiagnosticReport(paths=tuple(paths), checks=tuple(checks))


def ensure_required_checks(
    report: DiagnosticReport,
    *,
    user_config_dir: Path,
) -> None:
    """Raise `CliUsageError` listing missing required credentials or packages."""
    failures = report.required_failures
    if not failures:
        return

    lines = ["Missing required credentials or dependencies:"]
    for check in failures:
        lines.append(f"  - {check.name}: {check.detail}")
    lines.append(
        "Set credentials in your shell environment, `./.env`, "
        f"`{user_config_dir / _DOTENV_FILENAME}`, or pass `--env-file PATH`."
    )
    lines.append("Run `delve-anything doctor` for a full local environment check.")
    raise CliUsageError("\n".join(lines))

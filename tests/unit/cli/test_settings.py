"""Layered `.env`, JSON configuration resolution, `config init`, and credential diagnostics."""

from __future__ import annotations

import json
import os
from typing import TYPE_CHECKING

import pytest

from delve_anything.cli.settings import (
    CliUsageError,
    build_init_config_json,
    diagnose_configuration,
    discover_config_paths,
    ensure_required_checks,
    format_configuration_json,
    load_configuration,
    load_layered_env,
    resolve_user_config_dir,
    write_init_config_file,
)
from delve_anything.configuration import Configuration, LLMModelConfig

if TYPE_CHECKING:
    from pathlib import Path

_ROLE_CONFIG_FIELDS: tuple[str, ...] = (
    "clarification_llm_config",
    "research_brief_llm_config",
    "recon_queries_llm_config",
    "research_plan_llm_config",
    "researcher_llm_config",
    "summarization_llm_config",
    "compression_llm_config",
    "research_reviewer_llm_config",
    "supervisor_llm_config",
    "writer_llm_config",
    "report_reviewer_llm_config",
)


def test_resolve_user_config_dir_prefers_xdg_config_home(tmp_path: Path) -> None:
    xdg_dir = tmp_path / "custom-xdg"

    resolved = resolve_user_config_dir(
        env={"XDG_CONFIG_HOME": str(xdg_dir)},
        home=tmp_path / "home",
    )

    assert resolved == xdg_dir / "delve-anything"


@pytest.mark.parametrize(
    "env_map",
    [
        pytest.param({}, id="unset"),
        pytest.param({"XDG_CONFIG_HOME": "   "}, id="blank"),
    ],
)
def test_resolve_user_config_dir_falls_back_to_dot_config(
    tmp_path: Path,
    env_map: dict[str, str],
) -> None:
    fake_home = tmp_path / "home"

    resolved = resolve_user_config_dir(env=env_map, home=fake_home)

    assert resolved == fake_home / ".config" / "delve-anything"


def test_discover_config_paths_orders_by_precedence_and_tracks_existence(tmp_path: Path) -> None:
    cwd = tmp_path / "project"
    user_dir = tmp_path / "xdg" / "delve-anything"
    cwd.mkdir()
    user_dir.mkdir(parents=True)
    explicit_config = tmp_path / "override.json"
    explicit_env = tmp_path / "override.env"
    explicit_config.write_text("{}", encoding="utf-8")
    (cwd / ".env").write_text("TAVILY_API_KEY=local\n", encoding="utf-8")

    paths = discover_config_paths(
        cwd=cwd,
        user_config_dir=user_dir,
        explicit_config=explicit_config,
        explicit_env_file=explicit_env,
    )

    config_paths = [entry for entry in paths if entry.kind == "config"]
    env_paths = [entry for entry in paths if entry.kind == "env"]
    assert [(entry.path, entry.exists) for entry in config_paths] == [
        (explicit_config, True),
        (cwd / "delve-anything.json", False),
        (user_dir / "config.json", False),
    ]
    assert [(entry.path, entry.exists) for entry in env_paths] == [
        (explicit_env, False),
        (cwd / ".env", True),
        (user_dir / ".env", False),
    ]


def test_load_layered_env_applies_shell_then_explicit_then_cwd_then_user(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    cwd = tmp_path / "project"
    user_dir = tmp_path / "xdg" / "delve-anything"
    cwd.mkdir()
    user_dir.mkdir(parents=True)
    explicit_env = tmp_path / "explicit.env"

    (user_dir / ".env").write_text(
        "DR_TEST_SHELL=user\nDR_TEST_EXPLICIT=user\nDR_TEST_CWD=user\nDR_TEST_USER=user\n",
        encoding="utf-8",
    )
    (cwd / ".env").write_text(
        "DR_TEST_SHELL=cwd\nDR_TEST_EXPLICIT=cwd\nDR_TEST_CWD=cwd\n",
        encoding="utf-8",
    )
    explicit_env.write_text(
        "DR_TEST_SHELL=explicit\nDR_TEST_EXPLICIT=explicit\n",
        encoding="utf-8",
    )
    monkeypatch.setenv("DR_TEST_SHELL", "shell")
    for var in ("DR_TEST_EXPLICIT", "DR_TEST_CWD", "DR_TEST_USER"):
        monkeypatch.delenv(var, raising=False)

    loaded = load_layered_env(cwd=cwd, user_config_dir=user_dir, explicit_env_file=explicit_env)

    assert loaded == (explicit_env, cwd / ".env", user_dir / ".env")
    assert os.environ["DR_TEST_SHELL"] == "shell"
    assert os.environ["DR_TEST_EXPLICIT"] == "explicit"
    assert os.environ["DR_TEST_CWD"] == "cwd"
    assert os.environ["DR_TEST_USER"] == "user"


def test_load_layered_env_rejects_missing_explicit_env_file(tmp_path: Path) -> None:
    missing = tmp_path / "does-not-exist.env"

    with pytest.raises(CliUsageError, match=r"does-not-exist\.env"):
        load_layered_env(
            cwd=tmp_path,
            user_config_dir=tmp_path / "xdg",
            explicit_env_file=missing,
        )


def test_load_configuration_merges_layers_with_whole_role_replacement(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    cwd = tmp_path / "project"
    user_dir = tmp_path / "xdg" / "delve-anything"
    cwd.mkdir()
    user_dir.mkdir(parents=True)
    explicit_config = tmp_path / "override.json"

    monkeypatch.setenv("DELVE_ANYTHING_MAX_ADDED_PLAN_TASKS", "4")
    (user_dir / "config.json").write_text(
        json.dumps(
            {
                "max_supervisor_iterations": 2,
                "max_concurrent_researchers": 3,
                "writer_llm_config": {
                    "model": "openrouter:deepseek/deepseek-v4.1-flash-1017:floor",
                    "provider_kwargs": {"openrouter_provider": {"allow_fallbacks": False}},
                    "reasoning_effort": "high",
                },
            }
        ),
        encoding="utf-8",
    )
    (cwd / "delve-anything.json").write_text(
        json.dumps(
            {
                "max_supervisor_iterations": 4,
                "writer_llm_config": {"model": "openai:gpt-6-luna"},
            }
        ),
        encoding="utf-8",
    )
    explicit_config.write_text(
        json.dumps({"max_supervisor_iterations": 6}),
        encoding="utf-8",
    )

    config = load_configuration(
        cwd=cwd,
        user_config_dir=user_dir,
        explicit_config=explicit_config,
        allow_clarification_override=False,
    )

    assert config.max_supervisor_iterations == 6
    assert config.max_concurrent_researchers == 3
    assert config.max_added_plan_tasks == 4
    assert config.allow_clarification is False
    assert config.writer_llm_config.model == "openai:gpt-6-luna"
    assert config.writer_llm_config.provider_kwargs == {}
    assert config.writer_llm_config.reasoning_effort is None


def test_load_configuration_model_override_replaces_all_eleven_roles(tmp_path: Path) -> None:
    cwd = tmp_path / "project"
    user_dir = tmp_path / "xdg" / "delve-anything"
    cwd.mkdir()
    user_dir.mkdir(parents=True)
    (cwd / "delve-anything.json").write_text(
        json.dumps(
            {
                "writer_llm_config": {
                    "model": "anthropic:claude-haiku-5-5",
                    "reasoning_effort": "high",
                    "max_output_tokens": 32_000,
                }
            }
        ),
        encoding="utf-8",
    )

    config = load_configuration(
        cwd=cwd,
        user_config_dir=user_dir,
        model_override="openai:gpt-6-luna",
    )

    assert config.default_model == "openai:gpt-6-luna"
    for field_name in _ROLE_CONFIG_FIELDS:
        role_config = getattr(config, field_name)
        assert role_config.model == "openai:gpt-6-luna"
        assert role_config.reasoning_effort is None
        assert role_config.max_output_tokens is None
        assert role_config.provider_kwargs == {}
        assert role_config.structured_output_kwargs == {}


def test_load_configuration_reads_json_from_stdin_dash(tmp_path: Path) -> None:
    config = load_configuration(
        cwd=tmp_path,
        user_config_dir=tmp_path / "xdg",
        explicit_config="-",
        stdin_text='{"max_supervisor_iterations": 2, "default_model": "openai:gpt-6-luna"}',
    )

    assert config.max_supervisor_iterations == 2
    assert config.default_model == "openai:gpt-6-luna"
    assert config.researcher_llm_config.model == "openai:gpt-6-luna"


@pytest.mark.parametrize(
    ("raw_json", "expected_pattern"),
    [
        pytest.param("{not-valid-json", "Invalid JSON", id="syntax-error"),
        pytest.param("[1, 2, 3]", "JSON object", id="non-object-root"),
        pytest.param('{"unknown_flag": true}', "unknown_flag", id="unknown-field"),
    ],
)
def test_load_configuration_rejects_invalid_json_or_schema(
    tmp_path: Path,
    raw_json: str,
    expected_pattern: str,
) -> None:
    config_file = tmp_path / "bad.json"
    config_file.write_text(raw_json, encoding="utf-8")

    with pytest.raises(CliUsageError, match=expected_pattern):
        load_configuration(
            cwd=tmp_path,
            user_config_dir=tmp_path / "xdg",
            explicit_config=config_file,
        )


def test_load_configuration_rejects_missing_explicit_config_and_invalid_model(
    tmp_path: Path,
) -> None:
    with pytest.raises(CliUsageError, match=r"missing\.json"):
        load_configuration(
            cwd=tmp_path,
            user_config_dir=tmp_path / "xdg",
            explicit_config=tmp_path / "missing.json",
        )

    with pytest.raises(CliUsageError, match="provider:model"):
        load_configuration(
            cwd=tmp_path,
            user_config_dir=tmp_path / "xdg",
            model_override="not-a-valid-spec",
        )


def test_build_init_config_json_includes_all_roles_and_null_as_of() -> None:
    raw = build_init_config_json(model="anthropic:claude-haiku-5-5")
    parsed = json.loads(raw)

    assert parsed["as_of"] is None
    assert parsed["default_model"] == "anthropic:claude-haiku-5-5"
    for field_name in _ROLE_CONFIG_FIELDS:
        assert parsed[field_name]["model"] == "anthropic:claude-haiku-5-5"
        assert parsed[field_name]["provider_kwargs"] == {}

    round_tripped = Configuration.model_validate(parsed)
    assert round_tripped.writer_llm_config.model == "anthropic:claude-haiku-5-5"


def test_write_init_config_file_creates_parents_and_respects_force(tmp_path: Path) -> None:
    target = tmp_path / "nested" / "config.json"

    written = write_init_config_file(target, model="openai:gpt-6-luna")

    assert written == target
    assert json.loads(target.read_text(encoding="utf-8"))["default_model"] == "openai:gpt-6-luna"

    with pytest.raises(CliUsageError, match="--force"):
        write_init_config_file(target, model="anthropic:claude-haiku-5-5", force=False)

    write_init_config_file(target, model="anthropic:claude-haiku-5-5", force=True)
    assert (
        json.loads(target.read_text(encoding="utf-8"))["default_model"]
        == "anthropic:claude-haiku-5-5"
    )


def test_format_configuration_json_round_trips_configuration() -> None:
    config = Configuration(default_model="openai:gpt-6-luna", max_supervisor_iterations=3)

    formatted = format_configuration_json(config)
    parsed = json.loads(formatted)

    assert parsed["default_model"] == "openai:gpt-6-luna"
    assert parsed["max_supervisor_iterations"] == 3
    assert Configuration.model_validate(parsed).max_supervisor_iterations == 3


def test_diagnose_configuration_checks_tavily_primary_fallback_and_langsmith() -> None:
    config = Configuration(
        default_model="openai:gpt-6-luna",
        writer_llm_config=LLMModelConfig(
            model="openai:gpt-6-luna",
            fallback_models=(LLMModelConfig(model="anthropic:claude-haiku-5-5"),),
        ),
    )

    report = diagnose_configuration(
        config,
        env={"TAVILY_API_KEY": "tvly-test", "OPENAI_API_KEY": "sk-test"},
    )

    assert not report.has_required_failures
    assert len(report.warnings) == 1
    assert "ANTHROPIC_API_KEY" in report.warnings[0].detail


def test_diagnose_configuration_fails_on_missing_tavily_or_primary_keys(tmp_path: Path) -> None:
    config = Configuration(default_model="openrouter:deepseek/deepseek-v4.1-flash-1017:floor")

    report = diagnose_configuration(config, env={})

    assert report.has_required_failures
    details = "\n".join(check.detail for check in report.required_failures)
    assert "TAVILY_API_KEY" in details
    assert "OPENROUTER_API_KEY" in details

    with pytest.raises(CliUsageError, match="TAVILY_API_KEY"):
        ensure_required_checks(report, user_config_dir=tmp_path)


@pytest.mark.parametrize(
    "key_var",
    [
        pytest.param("GOOGLE_API_KEY", id="google-api-key"),
        pytest.param("GEMINI_API_KEY", id="gemini-api-key"),
    ],
)
def test_diagnose_configuration_accepts_either_google_genai_key(key_var: str) -> None:
    config = Configuration(default_model="google_genai:gemini-3.8-flash")

    report = diagnose_configuration(
        config,
        env={"TAVILY_API_KEY": "tvly-test", key_var: "goog-test"},
    )

    assert not report.has_required_failures
    assert [check.name for check in report.checks] == [
        "Search provider (tavily)",
        "Primary LLM provider (google_genai)",
        "LangSmith tracing",
    ]
    assert any(
        check.name == "Primary LLM provider (google_genai)"
        and check.status == "ok"
        and f"{key_var} is set." in check.detail
        for check in report.checks
    )


def test_diagnose_configuration_fails_when_both_google_genai_keys_are_missing() -> None:
    config = Configuration(default_model="google_genai:gemini-3.8-flash")

    report = diagnose_configuration(config, env={"TAVILY_API_KEY": "tvly-test"})

    assert report.has_required_failures
    assert any(
        check.name == "Primary LLM provider (google_genai)"
        and "GOOGLE_API_KEY or GEMINI_API_KEY" in check.detail
        for check in report.required_failures
    )


def test_diagnose_configuration_allows_ollama_and_unknown_providers_without_api_key() -> None:
    config = Configuration(
        default_model="ollama:qwen4:35b-a3b",
        writer_llm_config=LLMModelConfig(model="bedrock_converse:anthropic.claude"),
    )

    report = diagnose_configuration(config, env={"TAVILY_API_KEY": "tvly-test"})

    assert not report.has_required_failures
    assert any("ollama" in check.name and check.status == "ok" for check in report.checks)
    assert any(
        "bedrock_converse" in check.name and check.status == "info" for check in report.checks
    )


def test_diagnose_configuration_warns_when_langsmith_tracing_enabled_without_key() -> None:
    config = Configuration(default_model="ollama:qwen4:35b-a3b")

    report = diagnose_configuration(
        config,
        env={"TAVILY_API_KEY": "tvly-test", "LANGSMITH_TRACING": "true"},
    )

    assert not report.has_required_failures
    assert any(
        "LANGSMITH_API_KEY" in check.detail and check.status == "warning" for check in report.checks
    )


def test_load_configuration_accepts_json_file_with_byte_order_mark(tmp_path: Path) -> None:
    (tmp_path / "delve-anything.json").write_text(
        '{"max_supervisor_iterations": 2}', encoding="utf-8-sig"
    )

    config = load_configuration(cwd=tmp_path, user_config_dir=tmp_path / "user")

    assert config.max_supervisor_iterations == 2


def test_non_utf8_files_raise_usage_errors_naming_the_file(tmp_path: Path) -> None:
    config_path = tmp_path / "utf16.json"
    env_path = tmp_path / "utf16.env"
    config_path.write_text("{}", encoding="utf-16")
    env_path.write_text("DR_TEST_UTF16=value", encoding="utf-16")

    with pytest.raises(CliUsageError, match=r"utf16\.json"):
        load_configuration(
            cwd=tmp_path, user_config_dir=tmp_path / "user", explicit_config=str(config_path)
        )
    with pytest.raises(CliUsageError, match=r"utf16\.env"):
        load_layered_env(
            cwd=tmp_path, user_config_dir=tmp_path / "user", explicit_env_file=env_path
        )


def test_write_init_config_file_uses_lf_line_endings(tmp_path: Path) -> None:
    target = write_init_config_file(tmp_path / "config.json")

    assert b"\r" not in target.read_bytes()

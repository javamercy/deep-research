"""Isolation applied to every test, plus the fixtures that replace external services."""

import os
import socket
from collections.abc import Iterator
from typing import Any, NoReturn
from uuid import uuid4

import pytest
from langchain_core.runnables import RunnableConfig
from tests.doubles.chat_model import ScriptedChatModels
from tests.doubles.tavily import ScriptedTavilyClient

from delve_anything import models
from delve_anything.configuration import Configuration
from delve_anything.recovery import reset_circuit_breakers
from delve_anything.search import tavily


def _fail_on_violations(subject: str, violations: list[str]) -> None:
    """Fail at teardown, because LangChain or a recovery path may swallow the original failure."""
    if violations:
        pytest.fail(f"{subject}: {'; '.join(violations)}")


def _is_live_judge_test(request: pytest.FixtureRequest) -> bool:
    """True only for `@pytest.mark.judge` tests invoked with `RUN_JUDGE_TESTS=1`."""
    return os.environ.get("RUN_JUDGE_TESTS") == "1" and "judge" in request.keywords


@pytest.fixture(autouse=True)
def _block_network(
    request: pytest.FixtureRequest, monkeypatch: pytest.MonkeyPatch
) -> Iterator[None]:
    """Fail any test that opens a real network connection.

    `socket.socketpair` stays usable because Windows builds it from a loopback
    connection, and asyncio needs one for every event loop.
    """
    if _is_live_judge_test(request):
        yield
        return
    attempted_addresses: list[str] = []
    original_connect = socket.socket.connect
    original_socketpair = socket.socketpair

    def reject_connection(_socket: socket.socket, address: object) -> NoReturn:
        attempted_addresses.append(str(address))
        pytest.fail(f"Test attempted a real network connection to {address!r}.")

    # Any: forwards the platform-specific `socket.socketpair` signature unchanged.
    def create_socketpair(*args: Any, **kwargs: Any) -> tuple[socket.socket, socket.socket]:
        with pytest.MonkeyPatch.context() as unblocked:
            unblocked.setattr(socket.socket, "connect", original_connect)
            return original_socketpair(*args, **kwargs)

    monkeypatch.setattr(socket, "socketpair", create_socketpair)
    monkeypatch.setattr(socket.socket, "connect", reject_connection)
    monkeypatch.setattr(socket.socket, "connect_ex", reject_connection)
    yield
    _fail_on_violations("Real network connection attempted", attempted_addresses)


@pytest.fixture(autouse=True)
def _isolate_environment(request: pytest.FixtureRequest, monkeypatch: pytest.MonkeyPatch) -> None:
    """Stop the developer's shell settings and tracing from affecting results."""
    if _is_live_judge_test(request):
        return
    monkeypatch.setenv("COLUMNS", "120")
    for field_name in Configuration.model_fields:
        monkeypatch.delenv(f"DELVE_ANYTHING_{field_name.upper()}", raising=False)
    for variable_name in (
        "TAVILY_API_KEY",
        "OPENROUTER_API_KEY",
        "OPENAI_API_KEY",
        "ANTHROPIC_API_KEY",
        "GOOGLE_API_KEY",
        "GEMINI_API_KEY",
        "LANGSMITH_API_KEY",
        "DELVE_ANYTHING_LLM_MAX_CONCURRENCY",
        "DELVE_ANYTHING_LLM_SUMMARIZATION_MAX_CONCURRENCY",
        "DELVE_ANYTHING_TAVILY_MAX_CONCURRENCY",
        "GIT_DIR",
        "GIT_INDEX_FILE",
        "GIT_WORK_TREE",
        "GIT_COMMON_DIR",
        "GIT_OBJECT_DIRECTORY",
        "GIT_ALTERNATE_OBJECT_DIRECTORIES",
        "GIT_PREFIX",
    ):
        monkeypatch.delenv(variable_name, raising=False)
    for variable_name in ("LANGSMITH_TRACING", "LANGCHAIN_TRACING_V2"):
        monkeypatch.setenv(variable_name, "false")


@pytest.fixture(autouse=True)
def _reset_circuit_breakers() -> Iterator[None]:
    """Keep session-scoped circuit breaker state isolated between tests."""
    reset_circuit_breakers()
    yield
    reset_circuit_breakers()


@pytest.fixture
def chat_models(monkeypatch: pytest.MonkeyPatch) -> Iterator[ScriptedChatModels]:
    """Replace provider chat models with scripted ones."""
    scripted_models = ScriptedChatModels()
    monkeypatch.setattr(models, "init_chat_model", scripted_models.create)
    yield scripted_models
    _fail_on_violations("Unscripted LLM use", scripted_models.find_violations())


@pytest.fixture
def tavily_client(monkeypatch: pytest.MonkeyPatch) -> Iterator[ScriptedTavilyClient]:
    """Replace the Tavily SDK client with a scripted one."""
    client = ScriptedTavilyClient()
    monkeypatch.setenv("TAVILY_API_KEY", "test-key")
    monkeypatch.setattr(tavily, "AsyncTavilyClient", lambda **_kwargs: client)
    yield client
    _fail_on_violations("Unscripted Tavily use", client.find_violations())


@pytest.fixture
def run_config() -> RunnableConfig:
    """Return a config with a unique thread, so session-keyed module state never leaks."""
    return {"configurable": {"thread_id": f"test-{uuid4().hex}"}}

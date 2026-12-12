"""Recovery event schema validation and error message sanitization.

Spec: docs/exception-handling/spec.md §3.3, §7.1.
"""

import pytest
from pydantic import ValidationError
from tests.builders.recovery import build_recovery_event

from deep_research.schemas.recovery import sanitize_error_message


@pytest.mark.parametrize(
    ("raw_message", "leaked_secret"),
    [
        pytest.param("Auth failed: Bearer super.secret.jwt", "super.secret.jwt", id="bearer_token"),
        pytest.param(
            "Invalid key sk-or-v1-1234567890abcdef",
            "sk-or-v1-1234567890abcdef",
            id="openrouter_key",
        ),
        pytest.param("Invalid key sk-proj-999999999999", "sk-proj-999999999999", id="openai_key"),
        pytest.param(
            "Tavily key tvly-dev-abcdef123456 rejected", "tvly-dev-abcdef123456", id="tavily_key"
        ),
        pytest.param("https://alice:s3cr3t@api.example.com/v1", "alice:s3cr3t", id="url_userinfo"),
        pytest.param(
            "Request failed api_key=mysecret123&mode=fast", "mysecret123", id="query_api_key"
        ),
    ],
)
def test_sanitize_error_message_redacts_secrets(raw_message: str, leaked_secret: str) -> None:
    sanitized = sanitize_error_message(raw_message)

    assert leaked_secret not in sanitized
    assert "[REDACTED]" in sanitized


def test_sanitize_error_message_strips_python_traceback_to_final_line() -> None:
    traceback_text = (
        "Traceback (most recent call last):\n"
        '  File "/Users/dev/project/src/app.py", line 42, in run\n'
        "    raise ValueError('bad state')\n"
        "ValueError: Provider unavailable"
    )

    sanitized = sanitize_error_message(traceback_text)

    assert sanitized == "ValueError: Provider unavailable"
    assert "/Users/dev/project/src/app.py" not in sanitized


def test_sanitize_error_message_truncates_at_240_characters() -> None:
    raw_message = "a" * 300

    sanitized = sanitize_error_message(raw_message)

    assert len(sanitized) == 240
    assert sanitized.endswith("...")


def test_sanitize_error_message_preserves_240_character_boundary() -> None:
    raw_message = "a" * 240

    sanitized = sanitize_error_message(raw_message)

    assert sanitized == raw_message


def test_sanitize_error_message_replaces_blank_input_with_fallback() -> None:
    sanitized = sanitize_error_message("   \n\t  ")

    assert sanitized == "Unexpected operational error."


def test_recovery_event_sanitizes_message_and_normalizes_blank_task_id() -> None:
    event = build_recovery_event(
        message="Unauthorized with key sk-proj-999999999999",
        task_id="   ",
    )

    assert "sk-proj-999999999999" not in event.message
    assert "[REDACTED]" in event.message
    assert event.task_id is None
    assert len(event.id) == 12
    assert event.timestamp.endswith("Z")


@pytest.mark.parametrize(
    "blank_field",
    [
        pytest.param("id", id="blank_id"),
        pytest.param("node", id="blank_node"),
        pytest.param("action_taken", id="blank_action_taken"),
    ],
)
def test_recovery_event_rejects_blank_identifier_fields(blank_field: str) -> None:
    with pytest.raises(ValidationError):
        build_recovery_event(**{blank_field: "   "})

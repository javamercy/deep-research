"""Restore structured graph values from raw inputs and checkpoints.

Baseline: ValidatedLastValue.update and from_checkpoint.
"""

import pytest
from pydantic import ValidationError

from delve_anything.channels import ValidatedLastValue
from delve_anything.schemas.scoping import ClarificationAnswer


def test_raw_update_becomes_a_domain_object() -> None:
    channel = ValidatedLastValue[object](ClarificationAnswer)

    channel.update([{"answer": "Europe"}])

    assert channel.get() == ClarificationAnswer(answer="Europe")


def test_invalid_edit_leaves_previous_value_intact() -> None:
    channel = ValidatedLastValue[object](ClarificationAnswer)
    channel.update([ClarificationAnswer(answer="Europe")])

    with pytest.raises(ValidationError):
        channel.update([{"other": "Asia"}])

    assert channel.get() == ClarificationAnswer(answer="Europe")


def test_checkpoint_restores_nested_domain_objects() -> None:
    channel = ValidatedLastValue[object](list[ClarificationAnswer])

    restored = channel.from_checkpoint([{"answer": "Europe"}])

    assert restored.get() == [ClarificationAnswer(answer="Europe")]

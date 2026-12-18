"""Suite registry: suite name -> spec builder. Builders are lazy so `--help` stays cheap."""

from __future__ import annotations

from typing import TYPE_CHECKING, Final

if TYPE_CHECKING:
    from collections.abc import Callable, Mapping

    from evals.spec import EvalSpec


def _e2e() -> EvalSpec:
    from evals.e2e.suite import build_e2e_spec

    return build_e2e_spec()


def _plan() -> EvalSpec:
    from evals.plan.suite import build_plan_spec

    return build_plan_spec()


def _writer() -> EvalSpec:
    from evals.writer.suite import build_writer_spec

    return build_writer_spec()


SUITES: Final[Mapping[str, Callable[[], EvalSpec]]] = {
    "e2e": _e2e,
    "plan": _plan,
    "writer": _writer,
}

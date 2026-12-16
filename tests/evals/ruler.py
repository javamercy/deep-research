"""Ruler test harness (APPROACH §6, `docs/evals/agents/evaluator-tester.md`).

Proves an evaluator measures what it claims before it scores real data:

1. **Both outcomes:** golden passes pass and golden fails fail.
2. **Mutation:** one defect per change; the evaluator must flip to `fail`.
   Mutation score = share caught.
3. **Invariance:** meaning-preserving changes; the verdict must stay `pass`.
4. **Edge cases:** odd inputs with a declared expected result (`fail` or an
   explicit `error`), never a silent 0 or a swallowed exception.
5. **Determinism / stability:** every check runs `repeats` times; any change of
   verdict is a flip. Code evaluators must not flip; judges stay under a limit.
6. **Contract:** feedback under the evaluator's key, with a comment.

Every evaluator call goes through LangSmith's `run_evaluator(...).aevaluate_run`,
the same path `aevaluate` uses, so a test cannot pass on a call style LangSmith
would not make. Judge results can be cached (`VerdictCache`) so judge packs
re-run for free until the prompt or model changes.

Targets are proposals until the owner agrees them (APPROACH §6).
"""

from __future__ import annotations

import hashlib
import json
from collections import Counter
from dataclasses import dataclass, field
from datetime import UTC, datetime
from typing import TYPE_CHECKING, Any, Final, Literal
from uuid import NAMESPACE_URL, uuid5

from langsmith import schemas
from langsmith.evaluation import EvaluationResult, run_evaluator

if TYPE_CHECKING:
    from collections.abc import Callable, Mapping, Sequence
    from pathlib import Path

    from tests.evals.report_changes import TextChange

# Proposals (APPROACH §6), to be agreed with the owner.
CODE_MUTATION_TARGET: Final[float] = 0.90
JUDGE_MUTATION_TARGET: Final[float] = 0.80
CODE_MAX_FLIP_RATE: Final[float] = 0.0
JUDGE_MAX_FLIP_RATE: Final[float] = 0.10
JUDGE_REPEATS: Final[int] = 3

Verdict = Literal["pass", "fail", "error"]


class RulerHarnessError(AssertionError):
    """The test pack itself is broken (no-op change, missing key, bad case)."""


@dataclass(frozen=True, slots=True)
class RulerCase:
    """One evaluator input: what the target produced and the example it ran on."""

    name: str
    outputs: Mapping[str, Any]
    inputs: Mapping[str, Any] = field(default_factory=dict)
    reference_outputs: Mapping[str, Any] = field(default_factory=dict)

    def with_text(self, field_name: str, text: str, *, suffix: str) -> RulerCase:
        """A copy whose `outputs[field_name]` is `text`, named `<name>+<suffix>`."""
        return RulerCase(
            name=f"{self.name}+{suffix}",
            outputs={**self.outputs, field_name: text},
            inputs=self.inputs,
            reference_outputs=self.reference_outputs,
        )

    def fingerprint(self) -> str:
        """Stable hash of the case content (for the verdict cache)."""
        payload = json.dumps(
            [self.outputs, self.inputs, self.reference_outputs], sort_keys=True, default=str
        )
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:16]


@dataclass(frozen=True, slots=True)
class CaseChange:
    """A change to a whole case (inputs or non-text outputs), for evaluators that don't read a report.

    `apply` returns the changed case, or `None` when the change does not apply to
    that golden pass (e.g. "drop the turns" on a case with none). A change that
    applies to no golden pass at all stops the pack: it would prove nothing.
    """

    name: str
    kind: Literal["mutation", "invariance"]
    apply: Callable[[RulerCase], RulerCase | None]


@dataclass(frozen=True, slots=True)
class EdgeCase:
    """An odd input and the result it must give: a verdict or an explicit `error`."""

    case: RulerCase
    expect: Verdict


@dataclass(frozen=True, slots=True)
class Outcome:
    """What the evaluator said about one case on one run."""

    verdict: Verdict
    score: float | None
    comment: str | None


@dataclass(slots=True)
class CheckResult:
    """One check (case + expectation) over all its repeats."""

    group: Literal["golden", "mutation", "invariance", "edge"]
    case: str
    expected: Verdict
    outcomes: list[Outcome]
    detail: str = ""

    @property
    def verdict(self) -> Verdict:
        """Majority verdict over the repeats (ties go to the first seen)."""
        counts = Counter(outcome.verdict for outcome in self.outcomes)
        return counts.most_common(1)[0][0]

    @property
    def flipped(self) -> bool:
        """Whether the repeats disagreed."""
        return len({outcome.verdict for outcome in self.outcomes}) > 1

    @property
    def ok(self) -> bool:
        """Whether the majority verdict is the expected one."""
        return self.verdict == self.expected


@dataclass(slots=True)
class RulerReport:
    """Everything one ruler run found for one evaluator."""

    evaluator: str
    checks: list[CheckResult] = field(default_factory=list)
    contract_problems: list[str] = field(default_factory=list)

    def _group(self, group: str) -> list[CheckResult]:
        return [check for check in self.checks if check.group == group]

    @property
    def both_outcomes_ok(self) -> bool:
        """Golden passes pass and golden fails fail, and there is at least one of each."""
        golden = self._group("golden")
        return (
            any(c.expected == "pass" for c in golden)
            and any(c.expected == "fail" for c in golden)
            and all(c.ok for c in golden)
        )

    @property
    def mutation_score(self) -> float | None:
        """Share of mutations caught; `None` with no mutations."""
        mutations = self._group("mutation")
        return sum(c.ok for c in mutations) / len(mutations) if mutations else None

    @property
    def invariance_held(self) -> tuple[int, int]:
        """`(held, total)` invariance checks."""
        checks = self._group("invariance")
        return sum(c.ok for c in checks), len(checks)

    @property
    def edge_cases_ok(self) -> tuple[int, int]:
        """`(ok, total)` edge cases."""
        checks = self._group("edge")
        return sum(c.ok for c in checks), len(checks)

    @property
    def flip_rate(self) -> float:
        """Share of checks whose repeats disagreed."""
        return sum(c.flipped for c in self.checks) / len(self.checks) if self.checks else 0.0

    def failures(self) -> list[str]:
        """Plain-English lines for every check that went wrong."""
        lines = [
            f"{c.group}: {c.case} expected {c.expected}, got {c.verdict}"
            + (f" ({c.detail})" if c.detail else "")
            for c in self.checks
            if not c.ok
        ]
        lines.extend(
            f"flip: {c.case} gave {[o.verdict for o in c.outcomes]}"
            for c in self.checks
            if c.flipped
        )
        lines.extend(f"contract: {problem}" for problem in self.contract_problems)
        return lines

    def progress_row(self, *, min_mutation_score: float, max_flip_rate: float) -> str:
        """The evaluator's row for the node's `PROGRESS.md` (evaluator-tester brief)."""
        score = self.mutation_score
        held, total = self.invariance_held
        edge_ok, edge_total = self.edge_cases_ok
        problems = self.problems(min_mutation_score=min_mutation_score, max_flip_rate=max_flip_rate)
        verdict = "ready" if not problems else f"blocked: {problems[0]}"
        cells = [
            self.evaluator,
            "yes" if self.both_outcomes_ok else "no",
            "—"
            if score is None
            else f"{score:.0%} ({sum(c.ok for c in self._group('mutation'))}/{len(self._group('mutation'))})",
            f"{held}/{total}",
            f"{edge_ok}/{edge_total}",
            f"flip {self.flip_rate:.0%}",
            verdict,
        ]
        return "| " + " | ".join(cells) + " |"

    def problems(self, *, min_mutation_score: float, max_flip_rate: float) -> list[str]:
        """Reasons the evaluator is not ready; empty when it is."""
        problems: list[str] = []
        if not self.both_outcomes_ok:
            problems.append("both outcomes not shown (needs a golden pass and a golden fail)")
        score = self.mutation_score
        if score is None:
            problems.append("no mutation tests")
        elif score < min_mutation_score:
            problems.append(f"mutation score {score:.0%} < {min_mutation_score:.0%}")
        held, total = self.invariance_held
        if total == 0:
            problems.append("no invariance tests")
        elif held < total:
            problems.append(f"invariance {held}/{total}")
        edge_ok, edge_total = self.edge_cases_ok
        if edge_ok < edge_total:
            problems.append(f"edge cases {edge_ok}/{edge_total}")
        if self.flip_rate > max_flip_rate:
            problems.append(f"flip rate {self.flip_rate:.0%} > {max_flip_rate:.0%}")
        problems.extend(self.contract_problems)
        return problems

    def assert_ready(self, *, min_mutation_score: float, max_flip_rate: float) -> None:
        """Fail the test with every problem and every failing check listed."""
        problems = self.problems(min_mutation_score=min_mutation_score, max_flip_rate=max_flip_rate)
        if problems:
            details = "\n  ".join(self.failures())
            msg = f"{self.evaluator} is not ready: {'; '.join(problems)}\n  {details}"
            raise AssertionError(msg)


class VerdictCache:
    """JSON file of past outcomes, so paid judge packs re-run for free.

    The key covers the namespace (put the judge prompt label and model in it),
    the evaluator key, the case content and the repeat number, so any change to
    the prompt, the model or the case asks the judge again.
    """

    def __init__(self, path: Path, *, namespace: str) -> None:
        self.path = path
        self.namespace = namespace
        self._data: dict[str, dict[str, Any]] = (
            json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
        )
        self.hits = 0
        self.misses = 0

    def _key(self, key: str, case: RulerCase, repeat: int) -> str:
        return f"{self.namespace}|{key}|{case.fingerprint()}|{repeat}"

    def get(self, key: str, case: RulerCase, repeat: int) -> Outcome | None:
        """The cached outcome, if any."""
        raw = self._data.get(self._key(key, case, repeat))
        if raw is None:
            self.misses += 1
            return None
        self.hits += 1
        return Outcome(verdict=raw["verdict"], score=raw["score"], comment=raw["comment"])

    def put(self, key: str, case: RulerCase, repeat: int, outcome: Outcome) -> None:
        """Store an outcome and write the file."""
        self._data[self._key(key, case, repeat)] = {
            "verdict": outcome.verdict,
            "score": outcome.score,
            "comment": outcome.comment,
        }
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.path.write_text(json.dumps(self._data, indent=1, sort_keys=True), encoding="utf-8")


def _make_run_and_example(case: RulerCase) -> tuple[schemas.Run, schemas.Example]:
    now = datetime.now(UTC)
    case_id = uuid5(NAMESPACE_URL, f"ruler:{case.name}")
    run = schemas.Run(
        id=case_id,
        name="ruler_target",
        run_type="chain",
        start_time=now,
        inputs=dict(case.inputs),
        outputs=dict(case.outputs),
    )
    example = schemas.Example(
        id=case_id,
        dataset_id=uuid5(NAMESPACE_URL, "ruler"),
        inputs=dict(case.inputs),
        outputs=dict(case.reference_outputs),
        created_at=now,
    )
    return run, example


def _results(raw: object) -> list[EvaluationResult]:
    if isinstance(raw, EvaluationResult):
        return [raw]
    if isinstance(raw, dict) and "results" in raw:
        return list(raw["results"])
    results = getattr(raw, "results", None)
    if isinstance(results, list):
        return results
    msg = f"Evaluator returned {type(raw).__name__}, not LangSmith feedback."
    raise RulerHarnessError(msg)


class Ruler:
    """Runs a ruler test pack against one evaluator.

    Args:
        evaluator: Anything `aevaluate` accepts as an evaluator.
        key: The feedback key under test.
        pass_threshold: Score at or above which the verdict is `pass`.
        repeats: Runs per check (1 for code; `JUDGE_REPEATS` for judges).
        cache: Optional verdict cache (judges).
    """

    def __init__(
        self,
        evaluator: Callable[..., Any],
        *,
        key: str,
        pass_threshold: float = 1.0,
        repeats: int = 1,
        cache: VerdictCache | None = None,
    ) -> None:
        if repeats < 1:
            msg = f"repeats must be >= 1, got {repeats}."
            raise ValueError(msg)
        self.key = key
        self.pass_threshold = pass_threshold
        self.repeats = repeats
        self.cache = cache
        self._evaluator = run_evaluator(evaluator)
        self._contract_problems: list[str] = []

    async def outcome(self, case: RulerCase, *, repeat: int = 0) -> Outcome:
        """The evaluator's verdict on `case`, through LangSmith's own dispatch."""
        if self.cache is not None and (cached := self.cache.get(self.key, case, repeat)):
            return cached
        run, example = _make_run_and_example(case)
        try:
            raw = await self._evaluator.aevaluate_run(run, example)
        except Exception as exc:  # an explicit error, reported as such
            outcome = Outcome(verdict="error", score=None, comment=f"{type(exc).__name__}: {exc}")
        else:
            outcome = self._read(case, raw)
        if self.cache is not None:
            self.cache.put(self.key, case, repeat, outcome)
        return outcome

    def _read(self, case: RulerCase, raw: object) -> Outcome:
        results = {result.key: result for result in _results(raw)}
        result = results.get(self.key)
        if result is None:
            msg = f"{case.name}: no feedback under key {self.key!r} (got {sorted(results)})."
            raise RulerHarnessError(msg)
        extra = result.extra or {}
        if extra.get("error") or (result.score is None and result.value is None):
            return Outcome(verdict="error", score=None, comment=result.comment)
        if not (result.comment or "").strip():
            self._contract_problems.append(f"{case.name}: feedback has no comment")
        score = result.score
        if isinstance(score, bool):
            score = 1.0 if score else 0.0
        if score is None:
            msg = f"{case.name}: feedback {self.key!r} has a value but no score."
            raise RulerHarnessError(msg)
        verdict: Verdict = "pass" if float(score) >= self.pass_threshold else "fail"
        return Outcome(verdict=verdict, score=float(score), comment=result.comment)

    async def _check(
        self,
        group: Literal["golden", "mutation", "invariance", "edge"],
        case: RulerCase,
        expected: Verdict,
    ) -> CheckResult:
        outcomes = [await self.outcome(case, repeat=repeat) for repeat in range(self.repeats)]
        detail = outcomes[0].comment or ""
        return CheckResult(
            group=group, case=case.name, expected=expected, outcomes=outcomes, detail=detail[:160]
        )

    async def run(
        self,
        *,
        golden_pass: Sequence[RulerCase],
        golden_fail: Sequence[RulerCase],
        mutations: Sequence[TextChange | CaseChange] = (),
        invariances: Sequence[TextChange | CaseChange] = (),
        edge_cases: Sequence[EdgeCase] = (),
        field_name: str = "final_report",
    ) -> RulerReport:
        """Run the whole pack. Mutations and invariances apply to every golden pass.

        Raises:
            RulerHarnessError: A change of the wrong kind, a change that does not
                alter the text, or a golden pass without `field_name`.
        """
        report = RulerReport(evaluator=self.key)
        for case in golden_pass:
            report.checks.append(await self._check("golden", case, "pass"))
        for case in golden_fail:
            report.checks.append(await self._check("golden", case, "fail"))
        for group, changes, expected in (
            ("mutation", mutations, "fail"),
            ("invariance", invariances, "pass"),
        ):
            for change in changes:
                if change.kind != group:
                    msg = f"{change.name} is a {change.kind}, not a {group}."
                    raise RulerHarnessError(msg)
                applied = 0
                for case in golden_pass:
                    changed = _apply(change, case, field_name)
                    if changed is None:
                        continue
                    applied += 1
                    report.checks.append(await self._check(group, changed, expected))
                if applied == 0:
                    msg = f"{change.name} applies to no golden pass; the test would prove nothing."
                    raise RulerHarnessError(msg)
        for edge in edge_cases:
            report.checks.append(await self._check("edge", edge.case, edge.expect))
        report.contract_problems = sorted(set(self._contract_problems))
        return report


def _apply(change: TextChange | CaseChange, case: RulerCase, field_name: str) -> RulerCase | None:
    if isinstance(change, CaseChange):
        changed_case = change.apply(case)
        if changed_case is None:
            return None
        if changed_case.fingerprint() == case.fingerprint():
            msg = f"{change.name} did not change {case.name}; the test would prove nothing."
            raise RulerHarnessError(msg)
        return RulerCase(
            name=f"{case.name}+{change.name}",
            outputs=changed_case.outputs,
            inputs=changed_case.inputs,
            reference_outputs=changed_case.reference_outputs,
        )
    original = case.outputs.get(field_name)
    if not isinstance(original, str):
        msg = f"{case.name}: outputs[{field_name!r}] is not text."
        raise RulerHarnessError(msg)
    changed = change.apply(original)
    if changed == original:
        msg = f"{change.name} did not change {case.name}; the test would prove nothing."
        raise RulerHarnessError(msg)
    return case.with_text(field_name, changed, suffix=change.name)


def judge_ruler(
    evaluator: Callable[..., Any],
    *,
    key: str,
    prompt_label: str,
    model: str,
    cache_dir: Path,
    pass_threshold: float = 1.0,
) -> Ruler:
    """A ruler for a judge-backed evaluator: `JUDGE_REPEATS` runs per check, cached.

    The cache namespace is the judge prompt label (`name@vN:fingerprint`) plus the
    model, so editing the prompt or switching model asks the judge again.
    """
    cache = VerdictCache(cache_dir / f"{key}.json", namespace=f"{prompt_label}|{model}")
    return Ruler(
        evaluator, key=key, pass_threshold=pass_threshold, repeats=JUDGE_REPEATS, cache=cache
    )

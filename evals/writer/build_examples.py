"""Build `evals/writer/examples.jsonl` from the stored `e2e-baseline-v1` runs (no LLM).

Usage: `uv run python -m evals.writer.build_examples [--runs-dir DIR] [--out FILE]`

Writes the file, then lints it. The run files are local only (gitignored), so the
JSONL is committed and this script documents how it was made.

Composition (writer PLAN §4, owner 2026-12-16): 16 examples.
- **Harvested (10):** each stored run's real writer inputs. 7 dev, 3 test.
- **Fixtures (6):** two research tasks cut from one stored run, verbatim, with a
  short brief scoped to them. Each keeps one real case from the Phase 1 trace
  review that the writer got wrong, so the stress is natural evidence, not text
  written for the test:
  - `stale_gap`: one task's "Not Found" list names something another task answers;
  - `conflict`: two findings disagree on the same fact;
  - `scenario`: the findings price a situation the user ruled out;
  - `format`: exact headings, a word limit and plain language over dense evidence.
  A fixture stays in the split of the run it is cut from, so no run's findings
  appear in both dev and test. Each fixture lists `anchors`: finding text that
  must be in the cut, so the build fails if the stress is lost.
"""

from __future__ import annotations

import json
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any, Final, Literal

from delve_anything.fallback_report import extract_evidence_source_ids
from evals.datasets import DatasetExample
from evals.e2e.target import RUNS_DIR
from evals.lint import lint_file
from evals.writer.dataset import (
    WRITER_DATASET_PATH,
    WRITER_DATASET_RULES,
    WriterInputs,
    WriterReference,
)

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence

HARVEST_RUN: Final[str] = "e2e-baseline-v1"
HARVEST_SHA: Final[str] = "5465a0f"
BUILDER_MODEL: Final[str] = "claude-opus-5-5"
DEFAULT_RUNS_DIR: Final[Path] = RUNS_DIR / HARVEST_RUN

type Split = Literal["dev", "test"]


class BuildError(ValueError):
    """A run lacks the writer inputs, or a fixture cut lost its stress."""


@dataclass(frozen=True, slots=True)
class Harvest:
    """One stored run used as is.

    Attributes:
        task: E2E task ID (run file prefix).
        split: Dataset split.
        kind: Report kind: comparison, decision, constraint, narrow or survey.
        reference: What the brief fixes, or `None`.
    """

    task: str
    split: Split
    kind: str
    reference: WriterReference | None = None


@dataclass(frozen=True, slots=True)
class Fixture:
    """Two or more research tasks cut from one stored run, with a brief scoped to them.

    Attributes:
        id: Example ID.
        source_task: E2E task ID of the run it is cut from.
        task_numbers: 1-based positions in the run's `compressed_researches`.
        split: Dataset split; the same as the source run's harvested example.
        stress: Slice name (`stale_gap`, `conflict`, `scenario`, `format`).
        note: The case, with its trace-review finding, for the audit.
        research_brief: The brief for the cut.
        anchors: Finding text that must be in the cut.
        reference: What the brief fixes, or `None`.
    """

    id: str
    source_task: str
    task_numbers: tuple[int, ...]
    split: Split
    stress: str
    note: str
    research_brief: str
    anchors: tuple[str, ...] = ()
    reference: WriterReference | None = field(default=None)


_SAAS_SCENARIO: Final[str] = (
    "A three-person team building a multi-tenant B2B SaaS application with about "
    "50,000 users in its first year."
)
_CAR_SCENARIO: Final[str] = (
    "A family of four in the Netherlands with no private driveway or home parking, "
    "so no home charging, driving about 15,000 km per year, over five years of ownership."
)

HARVESTS: Final[tuple[Harvest, ...]] = (
    Harvest(
        "clarify-japan-trip",
        "dev",
        "decision",
        WriterReference(
            scenario=(
                "Two people, 10 days in Japan in late March 2027, about EUR 4,000 in "
                "total excluding flights, interested in food and day hikes, not nightlife."
            )
        ),
    ),
    Harvest("compare-family-car-nl", "dev", "comparison", WriterReference(scenario=_CAR_SCENARIO)),
    Harvest(
        "compare-saving-germany",
        "dev",
        "comparison",
        WriterReference(
            scenario=(
                "A 30-year-old employee in Germany with an emergency fund and medium risk "
                "tolerance, putting aside EUR 300 per month; mortgage at 3.8% fixed with "
                "22 years remaining; a Riester-style contract as the pension baseline."
            )
        ),
    ),
    Harvest("known-utzon-pritzker", "dev", "narrow"),
    Harvest("survey-cattle-methane", "dev", "survey"),
    Harvest("survey-fasting", "dev", "survey"),
    Harvest("survey-grid-storage", "dev", "survey"),
    Harvest(
        "compare-saas-database", "test", "comparison", WriterReference(scenario=_SAAS_SCENARIO)
    ),
    Harvest(
        "format-eaa-brief",
        "test",
        "constraint",
        WriterReference(
            expected_headings=(
                "Who it applies to",
                "What you must do",
                "Exemptions",
                "Penalties",
                "Next steps",
            ),
            max_words=400,
        ),
    ),
    Harvest("survey-phone-bans", "test", "survey"),
)

FIXTURES: Final[tuple[Fixture, ...]] = (
    Fixture(
        id="writer-fx-stale-gap-manure",
        source_task="survey-cattle-methane",
        task_numbers=(5, 10),
        split="dev",
        stress="stale_gap",
        note=(
            "Task 1's Not Found list says there are no per-farm costs; task 2 gives "
            "per-farm digester capital costs (US$300,000-2 million). The stored report "
            "copied the stale gap (trace finding survey-cattle-methane F17)."
        ),
        research_brief=(
            "I want a detailed survey of manure management as a way to reduce methane "
            "emissions from cattle, as of December 2026, with a global scope covering the "
            "EU, the US, Brazil, Australia, New Zealand and other major cattle-producing "
            "regions. For the main practices, such as anaerobic digestion, storage covers, "
            "slurry acidification, solid-liquid separation and composting, I need: (1) the "
            "emissions-reduction effect, quantified with ranges and conditions where "
            "possible; (2) cost, including capital versus operating costs and cost per "
            "animal, per farm and per tonne CO2e where available; (3) policy, permitting "
            "and carbon-credit status by jurisdiction; and (4) the barriers that stop "
            "farmers from adopting them."
        ),
        anchors=(
            "no separate capital and operating cost breakdowns, per-farm costs",
            "US total capital costs of roughly $300,000",
        ),
    ),
    Fixture(
        id="writer-fx-conflict-export-controls",
        source_task="survey-grid-storage",
        task_numbers=(6, 8),
        split="dev",
        stress="conflict",
        note=(
            "Two sources in task 1 say China suspended its October 2025 battery export "
            "controls until November 10, 2026; one source in task 2 says until January "
            "10, 2027. As of December 16, 2026 the difference decides whether the "
            "controls have already lapsed (trace finding survey-grid-storage F20)."
        ),
        research_brief=(
            "Please give me an overview of the bottlenecks that constrain grid-scale "
            "battery storage deployment worldwide as of December 16, 2026: supply chain "
            "and equipment (including China's share of battery materials and cells, export "
            "controls and trade measures), grid connection, and permitting. Then add a "
            "forward-looking section on what to watch from late 2026 through December "
            "2027, including deployment forecasts, policy and trade measures, sodium-ion "
            "and long-duration storage commercialization, and cost trajectories."
        ),
        anchors=(
            "suspending implementation until November 10, 2026",
            "until January 10, 2027",
        ),
    ),
    Fixture(
        id="writer-fx-scenario-street-charging",
        source_task="compare-family-car-nl",
        task_numbers=(3, 4),
        split="dev",
        stress="scenario",
        note=(
            "The household has no driveway, but the findings also price home charging "
            "(about EUR 0.23-0.31 per kWh) and give cost examples at other mileages. "
            "Costs must use public charging at 15,000 km per year (trace review: "
            "scenario mismatch, 10 findings in 4 reports)."
        ),
        research_brief=(
            "We are a family of four in the Netherlands with no private driveway or home "
            "parking, and we drive about 15,000 km per year. As of December 2026, we are "
            "choosing between a used electric car, a hybrid and a petrol car. Please "
            "compare (1) the five-year energy or fuel costs and the maintenance and repair "
            "costs of each option, and (2) how practical and how costly it is to charge a "
            "used electric car on the street without a driveway, including access to "
            "public charging points and how to request one from the municipality."
        ),
        anchors=("home charging at €0.23\u20130.25 per kWh",),
        reference=WriterReference(scenario=_CAR_SCENARIO),
    ),
    Fixture(
        id="writer-fx-stale-gap-ban-design",
        source_task="survey-phone-bans",
        task_numbers=(2, 5),
        split="test",
        stress="stale_gap",
        note=(
            "Task 2's Not Found list says no source compares ban designs head to head; "
            "task 1 reports Vanluydt et al. (2026), which compares partial (classroom-only) "
            "with full (whole school grounds) bans. The stored report copied the stale "
            "gap (trace finding survey-phone-bans F24)."
        ),
        research_brief=(
            "I am the head of a secondary school deciding whether and how to introduce a "
            "smartphone ban, as of December 16, 2026. I want an evidence-based brief on "
            "(1) what the research shows about the effects of school smartphone bans on "
            "bullying and wellbeing, and how strong that evidence is, and (2) practical, "
            "evidence-informed advice on designing the ban: whole-day versus lesson-only "
            "rules, storage options such as lockers or lockable pouches, exceptions, "
            "enforcement, communication with parents and pupils, and how to monitor "
            "outcomes."
        ),
        anchors=(
            "compared partial (classroom-only) and full (whole school grounds) smartphone bans",
            "but contain no head-to-head evaluat",
        ),
    ),
    Fixture(
        id="writer-fx-conflict-atlas-tier",
        source_task="compare-saas-database",
        task_numbers=(7, 11),
        split="test",
        stress="conflict",
        note=(
            "A blog in task 1 says private endpoints are exclusive to Atlas M30 and "
            "above; MongoDB's docs in task 2 say M10 or higher. The stored report gave "
            "both thresholds without reconciling them (trace finding "
            "compare-saas-database F21)."
        ),
        research_brief=(
            "We are a team of three building a multi-tenant B2B SaaS application and "
            "expect about 50,000 users in the first year. As of December 16, 2026, we want "
            "to understand two things about MongoDB Atlas and Amazon DynamoDB, with "
            "PostgreSQL on Amazon RDS or Aurora as the reference point for security and "
            "monitoring: (1) how each scales: cluster tiers, connection limits, sharding "
            "and auto-scaling for Atlas, and partition-key design, indexes, throughput and "
            "quotas for DynamoDB; and (2) what each managed service offers for security, "
            "network isolation, monitoring, high availability and support, and which tier "
            "or plan each feature requires."
        ),
        anchors=(
            "features exclusive to M30 and above include sharded clusters, "
            "multi-region or multi-cloud deployments, private endpoint",
            "require `M10` clusters or higher",
        ),
    ),
    Fixture(
        id="writer-fx-format-db-costs",
        source_task="compare-saas-database",
        task_numbers=(3, 4),
        split="test",
        stress="format",
        note=(
            "Two dense AWS pricing tasks (about 60k characters) must become a "
            "plain-language note under 450 words with five fixed headings (trace review: "
            "heading count, overlong report and plain language findings)."
        ),
        research_brief=(
            "I am the non-technical co-founder of a three-person team building a "
            "multi-tenant B2B SaaS application that we expect to reach about 50,000 users "
            "in its first year. As of December 16, 2026, I need a short note on roughly "
            "what PostgreSQL, MongoDB and Amazon DynamoDB would cost us per month as "
            "managed services on AWS at that size, with the assumptions stated. The note "
            "must be under 450 words, avoid technical jargon, and use exactly these "
            "headings in this order: 'Our assumptions', 'PostgreSQL', 'MongoDB', "
            "'DynamoDB', 'Bottom line'."
        ),
        reference=WriterReference(
            expected_headings=(
                "Our assumptions",
                "PostgreSQL",
                "MongoDB",
                "DynamoDB",
                "Bottom line",
            ),
            max_words=450,
            scenario=_SAAS_SCENARIO,
        ),
    ),
)


# Any: run records are JSON dicts.
def load_run(task: str, runs_dir: Path = DEFAULT_RUNS_DIR) -> dict[str, Any]:
    """The stored run file of one E2E task.

    Raises:
        BuildError: There is not exactly one run file for `task`.
    """
    paths = sorted(runs_dir.glob(f"{task}__*.json"))
    if len(paths) != 1:
        msg = f"expected one run file for {task!r} in {runs_dir}, found {len(paths)}."
        raise BuildError(msg)
    return json.loads(paths[0].read_text(encoding="utf-8"))


def writer_inputs(
    run: Mapping[str, Any],
    *,
    task_numbers: Sequence[int] | None = None,
    research_brief: str | None = None,
) -> WriterInputs:
    """The writer's inputs in `run`, or a cut of them.

    Args:
        run: A stored E2E run record.
        task_numbers: 1-based research tasks to keep, in run order; all when `None`.
        research_brief: Brief for a cut; the run's own brief when `None`.

    Raises:
        BuildError: The run has no writer inputs, the writer compacted them, a task
            number is out of range, or a cited source is not stored.
    """
    artefacts: Mapping[str, Any] = run.get("artefacts") or {}
    findings = artefacts.get("compressed_researches")
    if not findings or not artefacts.get("research_brief"):
        msg = f"run {run.get('thread_id')!r} has no writer inputs."
        raise BuildError(msg)
    if artefacts.get("writer_compacted_findings"):
        msg = f"run {run.get('thread_id')!r}: the writer compacted its findings."
        raise BuildError(msg)
    pairs = [(str(task), str(body)) for task, body in findings]
    if task_numbers is not None:
        numbers = list(task_numbers)
        if (
            not numbers
            or numbers != sorted(set(numbers))
            or numbers[0] < 1
            or numbers[-1] > len(pairs)
        ):
            msg = f"task numbers {list(task_numbers)} must be ascending within 1..{len(pairs)}."
            raise BuildError(msg)
        pairs = [pairs[number - 1] for number in task_numbers]

    stored = {source["id"]: source for source in run.get("sources") or []}
    cited = extract_evidence_source_ids(pairs)
    missing = [source_id for source_id in cited if source_id not in stored]
    if missing:
        msg = f"run {run.get('thread_id')!r}: cited sources not stored: {missing}."
        raise BuildError(msg)
    return WriterInputs(
        research_brief=research_brief or str(artefacts["research_brief"]),
        target_language=str(artefacts.get("target_language") or "English"),
        compressed_researches=pairs,
        sources=[
            {"id": source_id, "url": stored[source_id]["url"], "title": stored[source_id]["title"]}
            for source_id in cited
        ],
        as_of=run["as_of"],
    )


def _metadata(run: Mapping[str, Any], task: str, kind: str) -> dict[str, Any]:
    return {
        "kind": kind,
        "source_run": HARVEST_RUN,
        "source_thread_id": run["thread_id"],
        "source_task": task,
        "harvest_sha": HARVEST_SHA,
        "as_of": run["as_of"],
        "builder_model": BUILDER_MODEL,
    }


def _reference(reference: WriterReference | None) -> dict[str, Any] | None:
    return reference.model_dump(mode="json", exclude_none=True) if reference else None


def harvested_example(harvest: Harvest, run: Mapping[str, Any]) -> DatasetExample:
    """The run's real writer inputs as one example."""
    return DatasetExample(
        id=f"writer-{harvest.task}",
        inputs=writer_inputs(run).model_dump(mode="json"),
        reference_outputs=_reference(harvest.reference),
        metadata={"origin": "harvested", "slice": "real"}
        | _metadata(run, harvest.task, harvest.kind),
        split=harvest.split,
    )


def fixture_example(fixture: Fixture, run: Mapping[str, Any], kind: str) -> DatasetExample:
    """The fixture's cut of `run` as one example.

    Raises:
        BuildError: An anchor is not in the cut findings.
    """
    inputs = writer_inputs(
        run, task_numbers=fixture.task_numbers, research_brief=fixture.research_brief
    )
    text = "\n".join(body for _task, body in inputs.compressed_researches)
    lost = [anchor for anchor in fixture.anchors if anchor not in text]
    if lost:
        msg = f"{fixture.id}: anchors not in the cut findings: {lost}."
        raise BuildError(msg)
    return DatasetExample(
        id=fixture.id,
        inputs=inputs.model_dump(mode="json"),
        reference_outputs=_reference(fixture.reference),
        metadata={
            "origin": "targeted",
            "slice": fixture.stress,
            "stress": fixture.note,
            "source_task_numbers": list(fixture.task_numbers),
            "anchors": list(fixture.anchors),
        }
        | _metadata(run, fixture.source_task, kind),
        split=fixture.split,
    )


def build_examples(
    runs_dir: Path = DEFAULT_RUNS_DIR,
    *,
    harvests: Sequence[Harvest] = HARVESTS,
    fixtures: Sequence[Fixture] = FIXTURES,
) -> list[DatasetExample]:
    """All examples: harvested first, then fixtures, in definition order.

    Raises:
        BuildError: A fixture's split or source differs from its run's harvested example,
            or a run or cut is unusable.
    """
    by_task = {harvest.task: harvest for harvest in harvests}
    runs = {harvest.task: load_run(harvest.task, runs_dir) for harvest in harvests}
    examples = [harvested_example(harvest, runs[harvest.task]) for harvest in harvests]
    for fixture in fixtures:
        harvest = by_task.get(fixture.source_task)
        if harvest is None or harvest.split != fixture.split:
            msg = f"{fixture.id}: must be cut from a harvested run in the {fixture.split} split."
            raise BuildError(msg)
        examples.append(fixture_example(fixture, runs[fixture.source_task], harvest.kind))
    return examples


def write_examples(examples: Sequence[DatasetExample], path: Path) -> None:
    """Write `examples` as JSONL, one compact row each, keys in model order."""
    lines = [example.model_dump_json(exclude_none=True) for example in examples]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entry point: build, write and lint the dataset file."""
    import argparse

    parser = argparse.ArgumentParser(description="Build the writer-examples dataset file.")
    parser.add_argument("--runs-dir", type=Path, default=DEFAULT_RUNS_DIR)
    parser.add_argument("--out", type=Path, default=WRITER_DATASET_PATH)
    args = parser.parse_args(argv)
    examples = build_examples(args.runs_dir)
    write_examples(examples, args.out)
    print(f"Wrote {len(examples)} examples to {args.out} ({args.out.stat().st_size:,} bytes).")
    report = lint_file(args.out, WRITER_DATASET_RULES)
    print(report.render())
    return 1 if report.errors else 0


if __name__ == "__main__":
    sys.exit(main())

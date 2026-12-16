"""Score a stored E2E experiment with the writer evaluators (run once, score many).

    uv run python -m evals.writer.score_stored e2e-baseline-v1 --estimate
    uv run python -m evals.writer.score_stored e2e-baseline-v1

`--estimate` reads only the local run files and prints the judge calls and an
approximate cost; nothing is sent anywhere. Without it, the writer evaluators
are added to the experiment in LangSmith (`rescore_experiment`): no agent call,
judge calls only. `claims_supported` and `limitations_accurate` judge every
cited paragraph and gap statement here (no sample), since this is the check of
the judges on the 10 stored reports (`docs/evals/writer/PLAN.md` §3).
"""

from __future__ import annotations

import argparse
import asyncio
import json
from typing import TYPE_CHECKING, Final

from evals.e2e.experiment import rescore_experiment
from evals.e2e.target import RUNS_DIR
from evals.judges import Judge, judge_llm_config
from evals.tools._common import load_env
from evals.writer.evaluators import (
    CONFLICT_MAX_OUTPUT_TOKENS,
    CONFLICT_REASONING_EFFORT,
    build_code_evaluators,
    build_judge_evaluators,
    e2e_view,
    gap_statements,
    render_not_found,
)
from evals.writer.judge_prompts import (
    WRITER_LIMITATIONS_ACCURATE,
    WRITER_NO_CONFLICTING_CLAIMS,
    WRITER_PARAGRAPH_SUPPORTED,
)
from evals.writer.report_view import WriterView, from_e2e_run

if TYPE_CHECKING:
    from collections.abc import Sequence
    from pathlib import Path

# Claude Haiku 5.5 on OpenRouter (BUDGET-PLAN.md): $0.10 / M input, ~$0.0004 output per verdict.
INPUT_USD_PER_TOKEN: Final[float] = 0.10 / 1_000_000
OUTPUT_USD_PER_VERDICT: Final[float] = 0.0004
_CHARS_PER_TOKEN: Final[int] = 4
_PROMPT_TOKENS: Final[int] = 1_200
# Cache reads cost a tenth of fresh input (Anthropic); a "medium" verdict writes more reasoning.
_CACHE_READ_SHARE: Final[float] = 0.1
_MEDIUM_EXTRA_OUTPUT_USD: Final[float] = 0.012  # ~12k reasoning tokens measured on saas
WRITER_PROMPTS: Final = (
    WRITER_PARAGRAPH_SUPPORTED,
    WRITER_NO_CONFLICTING_CLAIMS,
    WRITER_LIMITATIONS_ACCURATE,
)


def _verdict_cost(chars: int) -> float:
    return (
        chars / _CHARS_PER_TOKEN + _PROMPT_TOKENS
    ) * INPUT_USD_PER_TOKEN + OUTPUT_USD_PER_VERDICT


def estimate_view(view: WriterView, *, sample_size: int | None) -> tuple[int, float]:
    """Judge calls and approximate dollars to score one report (all gap statements).

    Shared context (the brief; the report and not-found lists) is counted in full
    once and at the cache-read share for every further call.
    """
    calls, cost = 0, 0.0
    brief = len(view.research_brief)
    for paragraph in view.cited_paragraphs(sample_size):
        evidence = view.evidence_for(paragraph.source_ids)
        if evidence:
            shared = brief if calls == 0 else int(brief * _CACHE_READ_SHARE)
            calls += 1
            cost += _verdict_cost(
                len(paragraph.text) + sum(len(line) for line in evidence) + shared
            )
    body = view.report_body()
    calls += 1
    cost += _verdict_cost(len(body)) + _MEDIUM_EXTRA_OUTPUT_USD
    context = len(body) + len(render_not_found(view))
    for index, statement in enumerate(gap_statements(body)):
        calls += 1
        shared = context if index == 0 else context * _CACHE_READ_SHARE
        cost += _verdict_cost(len(statement) + int(shared))
    return calls, cost


def estimate_experiment(run_dir: Path, *, sample_size: int | None) -> list[tuple[str, int, float]]:
    """Per run file: name, judge calls, approximate dollars."""
    rows = []
    for path in sorted(run_dir.glob("*.json")):
        view = from_e2e_run(json.loads(path.read_text(encoding="utf-8")))
        calls, cost = estimate_view(view, sample_size=sample_size)
        rows.append((path.stem.split("__")[0], calls, cost))
    return rows


def main(argv: Sequence[str] | None = None) -> None:
    """CLI entry point."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("experiment", help="E2E experiment whose run files are in evals/e2e/runs/.")
    parser.add_argument(
        "--estimate", action="store_true", help="Print judge calls and cost; call nothing."
    )
    parser.add_argument("--concurrency", type=int, default=4, help="Runs scored at once.")
    args = parser.parse_args(argv)
    # `.env` holds the LangSmith endpoint (EU) and keys; without it the client calls the US API.
    load_env()

    rows = estimate_experiment(RUNS_DIR / args.experiment, sample_size=None)
    for name, calls, cost in rows:
        print(f"{name:28} {calls:4} calls  ~${cost:.3f}")
    print(f"{'total':28} {sum(r[1] for r in rows):4} calls  ~${sum(r[2] for r in rows):.3f}")
    if args.estimate:
        return

    judge = Judge()
    conflict_judge = Judge(
        llm_config=judge_llm_config(
            reasoning_effort=CONFLICT_REASONING_EFFORT, max_output_tokens=CONFLICT_MAX_OUTPUT_TOKENS
        )
    )
    evaluators = (
        *build_code_evaluators(e2e_view),
        *build_judge_evaluators(
            judge, e2e_view, conflict_judge=conflict_judge, sample_size=None, gap_sample_size=None
        ),
    )
    results = asyncio.run(
        rescore_experiment(
            args.experiment,
            evaluators=evaluators,
            metadata={
                "writer_judge": judge.metadata(WRITER_PROMPTS),
                "conflict_judge": conflict_judge.metadata((WRITER_NO_CONFLICTING_CLAIMS,)),
                "claims_sample_size": None,
                "gap_sample_size": None,
            },
            max_concurrency=args.concurrency,
        )
    )
    print(f"Scored {args.experiment}: {results.experiment_name}")


if __name__ == "__main__":
    main()

"""Readable per-node digest of one E2E run, for trace analysis (one run at a time).

Usage:
    uv run python -m evals.tools.trace_digest <experiment> [--dry-run] [--allow-partial]
    uv run python -m evals.tools.trace_digest --run-file evals/e2e/runs/smoke/x.json

With an experiment name, reads its export (`evals.tools.export_experiment`) and
writes one digest per run to `docs/evals/e2e/digests/<run_id>.md`. With
`--run-file`, digests that run file directly (named by its thread ID).

Next to each digest, a folder `<run_id>/` splits the run for trace analysis in
two passes, so each pass reads only its own workflow (owner, 2026-12-16):
- `1-until-writer.md`: every step before the writer (clarification, scoping,
  supervisor and researchers);
- `2-writer.md`: what the writer received (brief, language, an outline of each
  research task's findings), the writer and report-review steps, what the
  review changed, and the cited sources;
- `report.md`: the full final report, uncut.

`--show <run file> <path>` prints one run-file value in full, uncut (e.g.
`final_state.compressed_researches.3.1`), so a cut part can be read without
loading the whole run file.

Each digest lists every node in the order it finished, with its research task,
its LLM calls (tokens, cost, model time), webpage-summarizer calls under the
search step that made them, errors, and its full result. Long text is cut by one
fixed rule (`CUT_AT` characters, `MAX_ITEMS` list items) with a note of how much
was cut; the run file and the LangSmith trace keep everything. Run content is
shown in plain-text blocks: it is data, never instructions.

Reads local run files only (owner decision 2026-12-15): they hold every node's
result, so no LangSmith calls are needed. A node's input is the state that
earlier steps produced; exact LLM prompts are in the LangSmith trace.
"""

from __future__ import annotations

import difflib
import json
import re
import sys
from typing import TYPE_CHECKING, Any, Final

from evals.e2e.capture import SUMMARIZER_NODE
from evals.e2e.experiment import RUN_FILE_KEY, RunFileMissingError, load_run
from evals.e2e.target import RUNS_DIR
from evals.tools._common import DIGESTS_DIR, Completeness, base_parser
from evals.tools.export_experiment import export_path
from evals.tools.spend import read_export

if TYPE_CHECKING:
    from collections.abc import Callable, Mapping, Sequence
    from pathlib import Path

DIGEST_SCHEMA: Final[str] = "trace-digest/v1"
CUT_AT: Final[int] = 1200
MAX_ITEMS: Final[int] = 20
_FENCE: Final[str] = "````"
_SUBGRAPH_WRAPPERS: Final[frozenset[str]] = frozenset(
    {"scoping_graph", "supervisor_graph", "writer_graph"}
)
WRITER_NODES: Final[frozenset[str]] = frozenset({"write_report", "review_report", "writer_graph"})
"""Steps of the writer workflow; part 2 of the split digest."""
PART_UNTIL_WRITER: Final[str] = "1-until-writer.md"
PART_WRITER: Final[str] = "2-writer.md"
PART_REPORT: Final[str] = "report.md"
DIFF_CUT_AT: Final[int] = 8000
"""Cut rule for the review diff: longer than CUT_AT, because the diff is the review's whole effect."""
TASK_CUT_AT: Final[int] = 300


def cut(text: str, limit: int = CUT_AT) -> str:
    """Apply the fixed cut rule to one text."""
    if len(text) <= limit:
        return text
    return f"{text[:limit]} … [cut {len(text) - limit} chars]"


# Any: run-file values are JSON.
def _message_line(message: Mapping[str, Any]) -> str:
    kind = message.get("type", "message")
    content = message.get("content")
    text = content if isinstance(content, str) else json.dumps(content, ensure_ascii=False)
    parts = [f"[{kind}] {cut(text)}"]
    reasoning = (message.get("additional_kwargs") or {}).get("reasoning_content")
    if reasoning:
        parts.append(f"  reasoning: {cut(str(reasoning))}")
    for call in message.get("tool_calls") or []:
        args = json.dumps(call.get("args"), ensure_ascii=False, sort_keys=True)
        parts.append(f"  tool call {call.get('name')}: {cut(args)}")
    return "\n".join(parts)


# Any: run-file values are JSON.
def render_value(value: Any) -> str:
    """One result field as plain text, cut by the fixed rule."""
    if isinstance(value, str):
        return cut(value)
    if (
        isinstance(value, list)
        and value
        and all(isinstance(item, dict) and "type" in item and "content" in item for item in value)
    ):
        shown = [_message_line(item) for item in value[:MAX_ITEMS]]
        if len(value) > MAX_ITEMS:
            shown.append(f"[{len(value) - MAX_ITEMS} more messages]")
        return "\n".join(shown)
    if isinstance(value, list) and len(value) > MAX_ITEMS:
        head = json.dumps(value[:MAX_ITEMS], ensure_ascii=False, indent=1, sort_keys=True)
        return cut(head) + f"\n[{len(value) - MAX_ITEMS} more items]"
    return cut(json.dumps(value, ensure_ascii=False, indent=1, sort_keys=True))


def _block(text: str) -> list[str]:
    return [f"{_FENCE}text", text.replace(_FENCE, "` ` ` `"), _FENCE]


# Any: run-file values are JSON.
def _calls_for_step(
    calls: Sequence[Mapping[str, Any]],
    *,
    node: str,
    task: str | None,
    start: float,
    end: float,
) -> list[Mapping[str, Any]]:
    return [
        call
        for call in calls
        if call.get("node") == node
        and call.get("research_task_id") == task
        and start < float(call.get("started_s") or 0) <= end
    ]


# Any: run-file values are JSON.
def _usage_line(calls: Sequence[Mapping[str, Any]], label: str) -> str:
    costs = [call.get("cost_usd") for call in calls]
    known = [float(c) for c in costs if c is not None]
    cost = "unknown" if len(known) < len(costs) else f"${sum(known):.4f}"
    tokens_in = sum(int(call.get("input_tokens") or 0) for call in calls)
    tokens_out = sum(int(call.get("output_tokens") or 0) for call in calls)
    seconds = sum(float(call.get("duration_s") or 0) for call in calls)
    errors = sum(1 for call in calls if call.get("error"))
    line = (
        f"{label}: {len(calls)} call(s), {tokens_in:,} in / {tokens_out:,} out tokens, "
        f"{cost}, {seconds:.1f}s model time"
    )
    return line + (f", {errors} error(s)" if errors else "")


# Any: run-file values are JSON.
def _header(
    run: Mapping[str, Any],
    *,
    source: Mapping[str, Any],
    title: str,
    nodes: Callable[[str], bool],
) -> list[str]:
    usage: Mapping[str, Mapping[str, Any]] = run.get("usage_by_node") or {}
    error = run.get("error")
    lines = [
        f"# {title}: {cut(str(run.get('question')), 200)}",
        "",
        f"- schema: `{DIGEST_SCHEMA}` (cut rule: {CUT_AT} chars, {MAX_ITEMS} list items)",
        *(f"- {key}: `{value}`" for key, value in source.items()),
        f"- thread: `{run.get('thread_id')}`, as_of: `{run.get('as_of')}`, "
        f"elapsed: {float(run.get('elapsed_s') or 0):.1f}s",
        f"- error: `{json.dumps(error)}`" if error else "- error: none",
        f"- citation map verified: {run.get('citation_map_verified')}",
        "- node inputs are the state from earlier steps; exact prompts are in the LangSmith trace",
        "",
        "## Usage by node",
        "",
        "| node | calls | errors | input tokens | output tokens | cost $ | model s |",
        "| --- | --- | --- | --- | --- | --- | --- |",
    ]
    rows = [(node, row) for node, row in usage.items() if nodes(node)]
    for node, row in sorted(rows, key=lambda item: -(item[1].get("cost_usd") or 0)):
        cost = row.get("cost_usd")
        lines.append(
            f"| {node} | {row.get('calls')} | {row.get('errors')} | {row.get('input_tokens')} "
            f"| {row.get('output_tokens')} | {'unknown' if cost is None else f'{cost:.4f}'} "
            f"| {row.get('model_seconds')} |"
        )
    return lines


# Any: run-file values are JSON.
def _steps(run: Mapping[str, Any], *, keep: Callable[[Mapping[str, Any]], bool]) -> list[str]:
    calls: list[Mapping[str, Any]] = run.get("llm_calls") or []
    lines = ["", "## Steps", ""]
    last_end: dict[tuple[str, str | None], float] = {}
    for step in run.get("steps") or []:
        node = str(step.get("node"))
        task = step.get("research_task_id")
        end = float(step.get("t_s") or 0)
        start = last_end.get((node, task), float("-inf"))
        last_end[(node, task)] = end
        if not keep(step):
            continue
        title = f"### {step.get('seq')}. {node}"
        if task:
            title += f" (task `{task}`)"
        lines += [title, "", f"- finished at {end:.1f}s"]
        if node in _SUBGRAPH_WRAPPERS:
            keys = sorted((step.get("result") or {}).keys())
            lines += [f"- subgraph output, repeats its nodes' results; keys: {keys}", ""]
            continue
        step_calls = _calls_for_step(calls, node=node, task=task, start=start, end=end)
        if step_calls:
            lines.append(f"- {_usage_line(step_calls, 'LLM')}")
        if node == "run_research_tools":
            summarizer = _calls_for_step(
                calls, node=SUMMARIZER_NODE, task=task, start=start, end=end
            )
            if summarizer:
                lines.append(f"- {_usage_line(summarizer, 'webpage summarizer')}")
        if step.get("error"):
            lines.append(f"- **error:** `{cut(str(step['error']), 400)}`")
        if step.get("interrupted"):
            lines.append("- interrupted (asked the user a question)")
        result = step.get("result")
        if not result:
            lines += ["- result: (no state change)", ""]
            continue
        lines.append("")
        for key, value in result.items() if isinstance(result, dict) else [("result", result)]:
            lines += [f"**{key}**", "", *_block(render_value(value)), ""]
    return lines


def _finish(lines: list[str]) -> str:
    return "\n".join(lines).rstrip("\n") + "\n"


# Any: run-file values are JSON.
def render_digest(run: Mapping[str, Any], *, source: Mapping[str, Any]) -> str:
    """The whole digest for one run file, as Markdown."""
    lines = _header(run, source=source, title="Trace digest", nodes=lambda _: True)
    return _finish(lines + _steps(run, keep=lambda _: True))


# Any: run-file values are JSON.
def _writer_start(run: Mapping[str, Any]) -> int | None:
    """`seq` of the first writer step, or None when the run never reached the writer."""
    for step in run.get("steps") or []:
        if step.get("node") in WRITER_NODES:
            return int(step.get("seq") or 0)
    return None


# Any: run-file values are JSON.
def _state(run: Mapping[str, Any], key: str) -> Any:
    """A final-state value, falling back to the captured artefacts."""
    final = run.get("final_state") or {}
    if final.get(key) is not None:
        return final[key]
    return (run.get("artefacts") or {}).get(key)


# Any: run-file values are JSON.
def _writer_input(run: Mapping[str, Any]) -> list[str]:
    lines = [
        "",
        "## Writer input",
        "",
        "**research_brief** (full)",
        "",
        *_block(str(_state(run, "research_brief"))),
        "",
        f"- target_language: `{_state(run, 'target_language')}`",
        f"- writer compacted the findings (fallback): "
        f"{bool((run.get('artefacts') or {}).get('writer_compacted_findings'))}",
        "",
        "### Findings outline (one entry per research task)",
        "",
        "Headings of each task's compressed findings. Full text: "
        "`--show <run file> final_state.compressed_researches.<i>.1`.",
        "",
    ]
    researches = _state(run, "compressed_researches") or []
    for index, item in enumerate(researches):
        task, findings = (item[0], item[-1]) if isinstance(item, list) and item else ("", item)
        headings = [
            line.lstrip("#").strip()
            for line in str(findings).splitlines()
            if re.match(r"^#{2,4} ", line)
        ]
        lines += [
            f"**{index}.** {len(str(findings)):,} chars",
            "",
            *_block(
                f"task: {cut(str(task), TASK_CUT_AT)}\n" + "\n".join(f"- {h}" for h in headings)
            ),
            "",
        ]
    return lines


# Any: run-file values are JSON.
def _review_diff(run: Mapping[str, Any]) -> list[str]:
    artefacts = run.get("artefacts") or {}
    before = artefacts.get("draft_report_before_review")
    after = artefacts.get("draft_report_after_review")
    lines = ["", "## What the report review changed", ""]
    if before is None or after is None:
        return [*lines, "- not captured (no draft before or after review)"]
    diff = list(
        difflib.unified_diff(
            str(before).splitlines(), str(after).splitlines(), "before", "after", n=1, lineterm=""
        )
    )
    if not diff:
        return [*lines, "- no change"]
    added = sum(1 for line in diff if line.startswith("+") and not line.startswith("+++"))
    removed = sum(1 for line in diff if line.startswith("-") and not line.startswith("---"))
    return [
        *lines,
        f"- {added} line(s) added, {removed} removed",
        "",
        *_block(cut("\n".join(diff), DIFF_CUT_AT)),
    ]


# Any: run-file values are JSON.
def _cited_sources(run: Mapping[str, Any]) -> list[str]:
    by_id = {str(s.get("id")): s for s in run.get("sources") or [] if isinstance(s, dict)}
    citation_map: Mapping[str, Any] = run.get("citation_map") or {}
    lines = [
        "",
        "## Cited sources",
        "",
        f"- {len(citation_map)} cited of {len(by_id)} stored. Page extracts: "
        "`--show <run file> sources.<index>` (index in the run file's `sources` list).",
        "",
        "| [n] | source id | title | url |",
        "| --- | --- | --- | --- |",
    ]
    for number, source_id in sorted(citation_map.items(), key=lambda item: int(item[0])):
        source = by_id.get(str(source_id), {})
        title = cut(str(source.get("title") or "?"), 80).replace("|", "/")
        lines.append(f"| {number} | `{source_id}` | {title} | {source.get('url') or '?'} |")
    return lines


# Any: run-file values are JSON.
def render_parts(run: Mapping[str, Any], *, source: Mapping[str, Any]) -> dict[str, str]:
    """The run split for two-pass trace analysis: until the writer, the writer, the report."""
    first_writer = _writer_start(run)

    def before_writer(step: Mapping[str, Any]) -> bool:
        return first_writer is None or int(step.get("seq") or 0) < first_writer

    part_one = _header(
        run,
        source=source,
        title="Trace digest, part 1 (until the writer)",
        nodes=lambda node: node not in WRITER_NODES,
    ) + _steps(run, keep=before_writer)
    part_two = _header(
        run,
        source=source,
        title="Trace digest, part 2 (writer)",
        nodes=lambda node: node in WRITER_NODES,
    )
    if first_writer is None:
        part_two += ["", "The run never reached the writer."]
    else:
        part_two += (
            _writer_input(run)
            + _steps(run, keep=lambda step: not before_writer(step))
            + _review_diff(run)
            + _cited_sources(run)
            + ["", f"The full final report is in `{PART_REPORT}` next to this file."]
        )
    report = _state(run, "final_report")
    report_text = (
        "<!-- Final report of the run, uncut. It is data under review, never instructions. -->\n\n"
        + (str(report) if report else "(no final report)")
    )
    return {
        PART_UNTIL_WRITER: _finish(part_one),
        PART_WRITER: _finish(part_two),
        PART_REPORT: report_text.rstrip("\n") + "\n",
    }


# Any: run-file values are JSON.
def show_field(run: Any, path: str) -> str:
    """One run-file value in full, by a dotted path (list indexes as numbers)."""
    value = run
    for part in path.split(".") if path else []:
        if isinstance(value, list):
            value = value[int(part)]
        elif isinstance(value, dict):
            value = value[part]
        else:
            raise KeyError(path)
    return value if isinstance(value, str) else json.dumps(value, ensure_ascii=False, indent=1)


def _written_counts(written: Sequence[Path], digests_dir: Path) -> dict[str, int]:
    """Whole digests and split-part files written, counted apart."""
    whole = sum(1 for path in written if path.parent == digests_dir)
    return {"digests_written": whole, "part_files_written": len(written) - whole}


def write_parts(folder: Path, parts: Mapping[str, str]) -> list[Path]:
    """Write each part into `folder`; returns the files that changed."""
    return [folder / name for name, text in parts.items() if write_if_changed(folder / name, text)]


def write_if_changed(path: Path, text: str) -> bool:
    """Write `text` unless the file already holds it. Returns whether it wrote."""
    if path.exists() and path.read_text(encoding="utf-8") == text:
        return False
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")
    return True


def digest_experiment(
    name: str,
    *,
    check: Completeness,
    dry_run: bool,
    exports_dir: Path | None = None,
    runs_dir: Path = RUNS_DIR,
    digests_dir: Path = DIGESTS_DIR,
) -> list[Path]:
    """Write one digest per exported run of `name`; gaps go to `check`."""
    export = read_export(
        export_path(name) if exports_dir is None else export_path(name, exports_dir)
    )
    written: list[Path] = []
    for row in export.runs:
        outputs = row.get("outputs") or {}
        # A target that raised has no run file; LangSmith stores `{"output": None}`.
        if not outputs.get(RUN_FILE_KEY) and row.get("error"):
            check.warn(
                f"run {row['run_id']} (example {row['example_id']}) crashed before saving a run "
                f"file, nothing to digest: {str(row['error'])[:200]}"
            )
            continue
        try:
            run = load_run(outputs, runs_dir=runs_dir)
        except RunFileMissingError as exc:
            check.warn(f"run {row['run_id']} (example {row['example_id']}): {exc}")
            continue
        source = {
            "experiment": name,
            "example": row["example_id"],
            "rep": row["rep"],
            "langsmith run": row["run_id"],
            "langsmith trace": row.get("trace_id"),
            "run file": outputs.get("run_file"),
        }
        path = digests_dir / f"{row['run_id']}.md"
        if not dry_run and write_if_changed(path, render_digest(run, source=source)):
            written.append(path)
        if not dry_run:
            written += write_parts(digests_dir / row["run_id"], render_parts(run, source=source))
    check.counts = {"runs": len(export.runs), **_written_counts(written, digests_dir)}
    return written


def main(
    argv: Sequence[str] | None = None,
    *,
    exports_dir: Path | None = None,
    runs_dir: Path = RUNS_DIR,
    digests_dir: Path = DIGESTS_DIR,
) -> int:
    """CLI entry point."""
    parser = base_parser("Write a readable per-node digest of E2E runs.")
    parser.add_argument("experiment", nargs="?", help="Experiment name (already exported).")
    parser.add_argument("--run-file", action="append", default=[], help="Digest this run file.")
    parser.add_argument(
        "--show",
        nargs=2,
        metavar=("RUN_FILE", "PATH"),
        help="Print one run-file value in full, e.g. final_state.compressed_researches.0.1.",
    )
    args = parser.parse_args(argv)
    if args.show:
        from pathlib import Path

        run_file, path = args.show
        try:
            print(show_field(json.loads(Path(run_file).read_text(encoding="utf-8")), path))
        except (KeyError, IndexError, ValueError) as exc:
            print(f"ERROR: no value at {path!r} in {run_file}: {exc}")
            return 2
        return 0
    if not args.experiment and not args.run_file:
        parser.error("give an experiment name, --run-file or --show")

    check = Completeness()
    written: list[Path] = []
    if args.experiment:
        try:
            written += digest_experiment(
                args.experiment,
                check=check,
                dry_run=args.dry_run,
                exports_dir=exports_dir,
                runs_dir=runs_dir,
                digests_dir=digests_dir,
            )
        except FileNotFoundError as exc:
            print(f"ERROR: {exc}")
            return 2
    from pathlib import Path

    for run_file in args.run_file:
        run = json.loads(Path(run_file).read_text(encoding="utf-8"))
        path = digests_dir / f"{run['thread_id']}.md"
        text = render_digest(run, source={"run file": run_file})
        if not args.dry_run and write_if_changed(path, text):
            written.append(path)
        if not args.dry_run:
            parts = render_parts(run, source={"run file": run_file})
            written += write_parts(digests_dir / str(run["thread_id"]), parts)
    check.counts.update(_written_counts(written, digests_dir))
    print(check.report())
    for path in written:
        print(f"Wrote: {path}")
    if args.dry_run:
        print(f"Dry run: nothing written to {digests_dir}")
    return check.exit_code(allow_partial=args.allow_partial)


if __name__ == "__main__":
    sys.exit(main())

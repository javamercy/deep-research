# Contributing

Bug reports and pull requests are welcome. For larger changes, please open an issue first so we can agree on the approach.

## Setup

You need [uv](https://docs.astral.sh/uv/). It installs the right Python version for you.

```bash
git clone https://github.com/javamercy/delve-anything
cd delve-anything
uv sync
uv run pre-commit install
```

Run your local version with `uv run delve-anything ...`. To add keys, copy `.env.example` to `.env`.

## Checks

```bash
uv run pytest                    # tests only
uv run python scripts/check.py   # format, lint, types, and tests
```

`check.py` formats and fixes files in place. It also runs before each commit and push. CI runs the same checks on Linux, macOS, and Windows, plus a wheel build and CLI smoke test.

Default `uv run pytest` and `uv run python scripts/check.py` runs are completely offline: scripted doubles replace external calls, network sockets are blocked, provider and LangSmith environment variables are isolated, `@pytest.mark.judge` tests are skipped, and offline judge prompt lock checks run automatically. Please add a test with each behavior change.

To opt into the paid LLM judge ruler tests:

```bash
RUN_JUDGE_TESTS=1 uv run pytest tests/evals -m judge
```

This loads `OPENROUTER_API_KEY` from `.env`, spends credits on cache misses, and caches verdicts in gitignored `tests/evals/.judge_cache/`.

## Project layout

| Path | Contents |
| --- | --- |
| `src/delve_anything/workflows/` | The LangGraph stages |
| `src/delve_anything/prompts/` | Model instructions |
| `src/delve_anything/schemas/`, `state/` | Data passed between stages |
| `src/delve_anything/configuration.py`, `concurrency.py` | Runtime settings, env overrides, and concurrency bulkheads |
| `src/delve_anything/models.py`, `recovery.py` | Providers, retries, fallbacks, and error handling |
| `src/delve_anything/search/`, `tools/`, `memory/` | Web search, model tools, and source storage |
| `src/delve_anything/cli/` | The command line |
| `src/delve_anything/studio.py`, `langgraph.json` | LangGraph Studio graph exports |
| `tests/` | Unit, integration, acceptance, and eval ruler (`tests/evals/`) tests |
| `evals/` | LangSmith eval suites (`e2e`, `plan`, `writer`), dataset linter, judge prompt lock, browser JSONL viewer (`evals/jsonl-viewer.html`), and export/spend/digest/registry tools |

[How it works](docs/how-it-works.md) explains how these fit together.

## LangGraph Studio

To step through the graphs in a browser:

```bash
uv run langgraph dev
```

It reads keys and `DELVE_ANYTHING_*` variables from `.env`, exposes `delve_anything` plus the four standalone stage graphs (`scoping_graph`, `researcher_graph`, `supervisor_graph`, and `writer_graph`), and makes real, paid requests when you run a graph.

## Evals

See [docs/evals.md](docs/evals.md) for the full evaluation workflow, how to create and maintain datasets, evaluator design, and best practices. Below is the quick CLI reference.

### Suites & keys

Three LangSmith eval suites target different parts of the pipeline (dataset JSONL files are not committed—bring your own local datasets and inspect them with `evals/jsonl-viewer.html`):

- `e2e` — full research pipeline with disk-cached Tavily search and a simulated clarification user
- `plan` — `create_plan` on frozen briefs and reconnaissance context
- `writer` — `write_report` → `review_report` on frozen briefs and research findings

Required environment variables are loaded automatically from `.env`:

- `LANGSMITH_API_KEY` (and optional `LANGSMITH_ENDPOINT` for non-US workspaces) — `evals.run`, `dataset_sync`, `export_experiment`, and `evals.writer.score_stored`
- `OPENROUTER_API_KEY` — running eval suites, LLM judges, and `RUN_JUDGE_TESTS=1` judge tests
- `TAVILY_API_KEY` — required for `e2e` runs (live fetches occur on search-cache misses only; not needed for `plan` or `writer`)

### Offline eval checks

No API keys needed, zero cost:

```bash
uv run python -m evals.lint <e2e|plan|writer>   # validate local dataset JSONL
uv run python -m evals.judges --check           # verify judge prompts match evals/judge_prompts.lock.json
uv run python -m evals.judges --update-lock     # update lock after bumping a judge prompt version
```

### Running an experiment

```bash
uv run python -m evals.tools.dataset_sync evals/plan/examples.jsonl --dataset plan-examples --diff
uv run python -m evals.run plan --kind baseline --split dev --dry-run
uv run python -m evals.run plan --kind baseline --split dev
```

Valid `--kind` values are `baseline`, `ruler`, `fix`, `confirm`, and `test`. Common flags are `--split`, `--ids`, `--reps`, `--concurrency`, and `--dry-run`. Before calling any model, `evals.run` enforces pre-run gates: local dataset lint must pass and the LangSmith dataset must match the local JSONL file.

### Tools in `evals/tools/`

All five tools support `--help`, `--dry-run`, and `--allow-partial`:

- **LangSmith API tools** (require `LANGSMITH_API_KEY`, zero LLM cost):
  - `uv run python -m evals.tools.dataset_sync <file.jsonl> --dataset <name> --diff` — push, diff, or pull a dataset JSONL file against LangSmith
  - `uv run python -m evals.tools.export_experiment <experiment>` — export an experiment's runs, outputs, and feedback to `evals/exports/`
- **Offline tools** (read local gitignored `evals/exports/` and `evals/e2e/runs/`, no API keys needed):
  - `uv run python -m evals.tools.spend <experiment>` — summarize agent, judge, simulated-user, and Tavily spend from an export
  - `uv run python -m evals.tools.registry <experiment>` — format or append experiment registry rows from an export
  - `uv run python -m evals.tools.trace_digest <experiment>` — render readable per-node digests from stored E2E run files

To re-score stored E2E runs with the writer evaluators (judges only, no agent calls), preview the judge call count and approximate cost first with `uv run python -m evals.writer.score_stored <experiment> --estimate`, then omit `--estimate` to write scores to LangSmith.

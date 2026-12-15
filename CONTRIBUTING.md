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

Tests are offline: they use scripted models and fail if they try to reach the network. Please add a test with each behavior change.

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
| `tests/` | Unit, integration, and acceptance tests |
| `evals/` | Quality checks that run on LangSmith |

[How it works](docs/how-it-works.md) explains how these fit together.

## LangGraph Studio

To step through the graphs in a browser:

```bash
uv run langgraph dev
```

It reads keys and `DELVE_ANYTHING_*` variables from `.env`, exposes `delve_anything` plus the four standalone stage graphs (`scoping_graph`, `researcher_graph`, `supervisor_graph`, and `writer_graph`), and makes real, paid requests when you run a graph.

## Evals

Evals measure model quality. Running the agent needs a LangSmith key and model provider keys, and costs money. The LangSmith tools in `evals/tools/` cost nothing to run; each has `--help` and `--dry-run`:

```bash
uv run python -m evals.tools.dataset_sync <file.jsonl> --dataset <name> --diff
uv run python -m evals.tools.export_experiment <experiment>
uv run python -m evals.tools.spend <experiment>
uv run python -m evals.tools.trace_digest <experiment>
```

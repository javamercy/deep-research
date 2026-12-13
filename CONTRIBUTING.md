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

`check.py` formats and fixes files in place. It also runs before each commit and push. CI runs the same checks, with tests on Linux, macOS, and Windows.

Tests are offline: they use scripted models and fail if they try to reach the network. Please add a test with each behavior change.

## Project layout

| Path | Contents |
| --- | --- |
| `src/delve_anything/workflows/` | The LangGraph stages |
| `src/delve_anything/prompts/` | Model instructions |
| `src/delve_anything/schemas/`, `state/` | Data passed between stages |
| `src/delve_anything/models.py`, `recovery.py` | Providers, retries, and error handling |
| `src/delve_anything/search/`, `tools/` | Web search and model tools |
| `src/delve_anything/cli/` | The command line |
| `tests/` | Unit, integration, and acceptance tests |
| `evals/` | Quality checks that run on LangSmith |

[How it works](docs/how-it-works.md) explains how these fit together.

## LangGraph Studio

To step through the graphs in a browser:

```bash
uv run langgraph dev
```

It reads keys from `.env` and makes real, paid requests when you run a graph.

## Evals

Evals measure model quality and cover the scoping stage only. They need a LangSmith key and model provider keys, and they cost money to run.

```bash
uv run python -m scripts.sync_dataset clarification
uv run python -m evals.run clarification
```

The suites are `clarification`, `research_brief`, `recon_queries`, and `research_plan`.

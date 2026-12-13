<div align="center">

# delve-anything

[![CI](https://github.com/javamercy/delve-anything/actions/workflows/ci.yml/badge.svg)](https://github.com/javamercy/delve-anything/actions/workflows/ci.yml)
[![Python 3.13+](https://img.shields.io/badge/python-3.13%2B-3776ab)](https://www.python.org/)
[![License: MIT](https://img.shields.io/badge/license-MIT-green)](LICENSE)
[![Status: Alpha](https://img.shields.io/badge/status-alpha-orange)](CHANGELOG.md)

**Ask a question and get a source-cited Markdown report from your terminal or in LangGraph Studio.**

`delve-anything` is a multi-agent deep research system built on [LangGraph](https://langchain-ai.github.io/langgraph/). It scopes your question into a dependency-aware plan, dispatches parallel web researchers with source verification, and synthesizes one Markdown report with deterministically verified numbered citations. Run it as a standalone CLI on Linux, macOS, and Windows, or interactively in [LangGraph Studio](#run-in-langgraph-studio), with any supported LLM provider.

[Quick Start](#quick-start) · [Examples](#examples--sample-reports) · [Usage](#usage) · [How It Works](#how-it-works) · [Models](#models--providers) · [Benchmarks](#benchmarks--evaluations) · [Documentation](#documentation)

<img src="assets/readme-loop.webp" alt="A question becomes a clarified plan, parallel researchers search and check their findings, and one report comes out with numbered sources" width="100%">

</div>

> [!NOTE]
> **Alpha release (`v0.1.0`).** Configuration schema, CLI flags, and report formatting may change between minor releases.

## Why `delve-anything`?

- **Dependency-aware planning:** Clarifies ambiguous questions interactively (skippable or auto-disabled in pipes), runs optional quick background reconnaissance, and breaks the topic into tasks with explicit objectives, success criteria, and dependencies.
- **Parallel supervisor-led research:** A supervisor dispatches parallel researchers per round, reviews verified findings, adapts the plan when gaps emerge, and enforces concurrency and iteration budgets.
- **Code-verified citations:** Every retrieved page is summarized under a stable source ID, checked against sources during review, and finalized deterministically in code. Ungrounded citation IDs are dropped before numbering.
- **Fault-tolerant execution:** Selective retries with backoff, ordered fallback models, session-scoped circuit breakers, context compaction, and partial-report salvage keep transient provider or search errors from wasting a run.
- **Provider-agnostic across 11 roles:** Works out of the box with OpenRouter (default), OpenAI, Anthropic, Google Gemini, and Ollama, plus any LangChain `init_chat_model` provider. Override every role with `--model` or tune all 11 pipeline roles independently.
- **Terminal CLI and LangGraph Studio:** Run fast, scriptable research from the command line (report on `stdout` or `-o PATH`, progress and telemetry on `stderr`, predictable exit codes `0`, `1`, `2`, `130`), or launch LangGraph Studio to run and inspect the full pipeline or any individual stage visually in a browser.

## Quick Start

### Prerequisites

- [uv](https://docs.astral.sh/uv/getting-started/installation/) (automatically manages Python 3.13+)
- A [Tavily](https://tavily.com/) API key for web search (`TAVILY_API_KEY`)
- An [OpenRouter](https://openrouter.ai/) API key for the default model (`OPENROUTER_API_KEY`), or credentials for another [supported provider](#models--providers)

### 1. Install

Install globally as a `uv` tool:

```bash
uv tool install git+https://github.com/javamercy/delve-anything
```

To pin a specific release tag, append `@v0.1.0` to the URL.

Or run once without installing:

```bash
uvx --from git+https://github.com/javamercy/delve-anything delve-anything run "Your question"
```

### 2. Configure API keys

```bash
export TAVILY_API_KEY="tvly-..."
export OPENROUTER_API_KEY="sk-or-..."
```

On Windows PowerShell:

```powershell
$env:TAVILY_API_KEY = "tvly-..."
$env:OPENROUTER_API_KEY = "sk-or-..."
```

You can also store keys in `./.env` or `~/.config/delve-anything/.env`. See [.env.example](.env.example) and [API keys and `.env`](docs/configuration.md#api-keys-and-env).

### 3. Verify your setup and run

```bash
delve-anything doctor
delve-anything run "Compare masked diffusion LLMs with autoregressive models" -o report.md
```

`doctor` runs offline at zero cost to validate your configuration JSON and required API keys before you spend tokens.

## Examples & Sample Reports

### Terminal session

> [!IMPORTANT]
> **Placeholder: terminal session example pending before `v0.1.0`.**
> Replace the placeholder below with a live terminal recording or captured transcript.

<!-- TODO: Replace with a dedicated terminal screenshot/recording or captured transcript showing clarification, live progress, and end-of-run telemetry. -->

```text
$ delve-anything run "Compare masked diffusion LLMs with autoregressive models" -o report.md
[Placeholder: interactive clarification prompt, stage progress, and telemetry summary]
```

### Sample reports

Generated with the default OpenRouter configuration (`openrouter:deepseek/deepseek-v4.1-flash-1017:floor`, limits `5 × 5 × 5`, December 2026). Costs are OpenRouter-reported LLM spend and exclude Tavily search usage.

| Topic | Domain | Sources | Runtime | Tokens / LLM Cost | Report |
| --- | --- | --- | --- | --- | --- |
| Microplastics in blood and brain: proven health evidence vs. practical home swaps | Health | 178 | 12m 12s | 2.61M (33% cached) / $0.32 | [View report](examples/microplastics-health-evidence.md) |
| Why Argentina fell behind: competing economic-history explanations and unresolved debates | Economic History | 142 | 12m 34s | 3.25M (34% cached) / $0.33 | [View report](examples/argentina-economic-puzzle.md) |
| Renting vs. buying for 5–7 years in a high-rate US market: amortization, taxes, and opportunity cost | Personal Finance | 135 | 16m 27s | 3.79M (35% cached) / $0.46 | [View report](examples/rent-vs-buy-high-rate-market.md) |

## Usage

### Terminal CLI

```bash
# Override all 11 pipeline roles with a single model (requires OPENAI_API_KEY)
delve-anything run --model openai:gpt-6-luna "Compare WebGPU support in Firefox and Safari" -o report.md

# Non-interactive pipeline usage (report to stdout, silence stderr)
echo "Summarize recent advances in post-quantum TLS" | delve-anything run --quiet > report.md

# Skip clarification prompts and inspect search queries, plan changes, and recovery details
delve-anything run --no-clarify --verbose "Your question"

# Generate a starter config file to customize per-role models, fallbacks, and budgets
delve-anything config init          # ~/.config/delve-anything/config.json
delve-anything config init --local  # ./delve-anything.json

# Inspect active config paths and final merged settings
delve-anything config path
delve-anything config show
```

See [Command line](docs/cli.md) for all flags, stream rules, and exit codes.

### Run in LangGraph Studio

To run research interactively in a browser, with visual graph execution, live clarification interrupts, managed thread persistence, and per-node state inspection, launch the local LangGraph server from a clone of the repository:

```bash
git clone https://github.com/javamercy/delve-anything
cd delve-anything
uv sync
cp .env.example .env   # add TAVILY_API_KEY and your model provider key
uv run langgraph dev
```

LangGraph Studio reads keys and `DELVE_ANYTHING_*` variables from `.env`, lets you edit `Configuration` settings directly in the Studio UI, and exposes all five graphs from [langgraph.json](langgraph.json):

- `delve_anything`: the full end-to-end research pipeline
- `scoping_graph`, `researcher_graph`, `supervisor_graph`, `writer_graph`: standalone stage graphs for focused runs or debugging

### Controlling cost and runtime

A deep research run issues multiple LLM calls and web searches, so latency and cost depend on the question, your chosen models, and your research budget limits. CLI runs print a telemetry summary (status, duration, model calls, token counts, and provider-reported cost) to `stderr`.

You can tune the trade-off between thoroughness, speed, and cost in `./delve-anything.json`, `~/.config/delve-anything/config.json`, `DELVE_ANYTHING_*` environment variables, or LangGraph Studio's configuration panel:

- **`max_supervisor_iterations` (default `5`):** Limits how many delegation rounds the supervisor can run. Lower values finish sooner with fewer follow-up waves, while higher values allow deeper dependency chains and gap-filling rounds.
- **`max_concurrent_researchers` (default `5`):** Limits how many independent tasks run in parallel per round. Lower values reduce burst API load and spread work across more rounds; higher values complete wide plans in fewer rounds.
- **`max_researcher_tool_calls` (default `5`):** Limits how many web searches each researcher can run per task. Since each search can return up to 5 pages for summarization, lowering this directly reduces search and summarization spend at the cost of shallower investigation.

See [Controlling cost and time](docs/configuration.md#controlling-cost-and-time) for how every budget and concurrency setting affects run behavior, and [Where to spend](docs/models.md#where-to-spend) for per-role model choices.

## How It Works

Every run executes three LangGraph stages: **scoping**, **research**, and **writing**.

![delve-anything pipeline architecture: scoping, supervisor-led parallel research, and writing with code-verified citations](assets/pipeline-architecture.svg)

1. **Scope & plan:** Evaluates whether clarification is needed, distills a structured research brief, optionally runs up to 3 quick reconnaissance searches, and generates a dependency-aware task plan.
2. **Parallel research:** A supervisor dispatches ready tasks to parallel researchers. Each researcher queries Tavily, summarizes pages under deduplicated source IDs, compresses findings, and runs a source-checking review pass before returning results to the supervisor.
3. **Write, review & verify citations:** A writer synthesizes all verified findings, a reviewer patches gaps or unsupported statements against the evidence, and deterministic code drops unknown source IDs, numbers remaining citations, and appends the source list.

Every run finishes with an explicit status: `completed`, `partial` (delivered with a **Limitations and recovery** header explaining what degraded), or `failed` (no report written; actionable error on `stderr`).

See [How it works](docs/how-it-works.md) for the full pipeline and failure-recovery matrix.

## Models & Providers

Models use `provider:model` notation. By default, all 11 roles use `openrouter:deepseek/deepseek-v4.1-flash-1017:floor`.

| Provider | Model Prefix | API Key | Notes |
| --- | --- | --- | --- |
| OpenRouter | `openrouter:` | `OPENROUTER_API_KEY` | Default provider |
| OpenAI | `openai:` | `OPENAI_API_KEY` | Included out of the box |
| Anthropic | `anthropic:` | `ANTHROPIC_API_KEY` | Included out of the box |
| Google Gemini | `google_genai:` | `GOOGLE_API_KEY` or `GEMINI_API_KEY` | Included out of the box |
| Ollama | `ollama:` | None (local) | Included; raise `num_ctx` and `timeout_seconds` |
| Other LangChain providers | `<provider>:` | Provider-specific | Install via `uv tool install --with <pkg>` |

Any selected model must support tool calling and structured output. See [Models](docs/models.md) for per-role configuration across all 11 roles, reasoning effort, streaming timeouts, and fallback chains.

## Benchmarks & Evaluations

> [!IMPORTANT]
> **Placeholder: benchmark results pending.**
> Populate this section once end-to-end benchmark runs and calibrated LangSmith evaluations are finalized.

### End-to-end benchmarks

<!-- TODO: Add benchmark methodology, dataset/rubric description, and side-by-side results across model presets (quality, citation groundedness, latency, and cost). -->

| Configuration | Quality Score | Citation Groundedness | Median Runtime | Median Cost |
| --- | --- | --- | --- | --- |
| Default (OpenRouter) | _TBD_ | _TBD_ | _TBD_ | _TBD_ |
| Single-model (`openai:gpt-6-luna`) | _TBD_ | _TBD_ | _TBD_ | _TBD_ |
| Mixed (fast researcher + frontier writer) | _TBD_ | _TBD_ | _TBD_ | _TBD_ |

### Stage-level evaluations

The repository includes offline LangSmith evaluation suites under [`evals/`](evals/) for the scoping stage (`clarification`, `research_brief`, `recon_queries`, and `research_plan`). See [Contributing: Evals](CONTRIBUTING.md#evals) for how to sync datasets and run them.

## Documentation

| Document | Description |
| --- | --- |
| [How it works](docs/how-it-works.md) | Pipeline stages, deterministic citations, and failure recovery |
| [Command line](docs/cli.md) | Subcommands (`run`, `config`, `doctor`), flags, stream behavior, and exit codes |
| [Configuration](docs/configuration.md) | Precedence rules, JSON config, `.env` files, concurrency, cost control, and LangSmith tracing |
| [Models](docs/models.md) | Provider setup, the 11 model roles, role options, and fallback chains |
| [Troubleshooting](docs/troubleshooting.md) | Common setup, runtime, output, and Windows issues |
| [Contributing](CONTRIBUTING.md) | Dev setup, offline tests, linting/type-checking, LangGraph Studio, and evals |
| [Changelog](CHANGELOG.md) | Version history and release notes |
| [Security](SECURITY.md) | Vulnerability reporting, untrusted web content, and secret hygiene |

## Limitations, Privacy & Security

### Limitations

- **Verify critical claims.** Code-verified citations guarantee that every numbered reference corresponds to a retrieved page, not that the source is authoritative or that the model interpreted it flawlessly.
- **Public web only.** Search runs through Tavily; `delve-anything` cannot read local files or pages behind authentication.
- **No CLI checkpoint resume.** CLI runs keep state in memory and discard it on exit, so an interrupted CLI run must be started again. Use [LangGraph Studio](#run-in-langgraph-studio) when you want managed thread persistence and step-by-step inspection.

### Privacy & Security

- **Data flow:** Your question and intermediate research are sent to your configured LLM provider(s), and search queries are sent to Tavily. If you opt in to [LangSmith tracing](docs/configuration.md#tracing), trace payloads are sent to LangSmith. `delve-anything` collects no analytics or telemetry of its own.
- **Secret handling:** API keys are loaded strictly from environment variables or `.env` files, never from JSON configuration files.
- **Untrusted web content:** Retrieved web pages are untrusted input and may contain prompt-injection attempts. Researchers can only search the web; they have no filesystem or code-execution tools. See [SECURITY.md](SECURITY.md) for details and responsible disclosure.

## Development

```bash
git clone https://github.com/javamercy/delve-anything
cd delve-anything
uv sync
uv run python scripts/check.py   # format, lint (ruff), type-check (pyrefly), and offline tests (pytest)
```

See [Run in LangGraph Studio](#run-in-langgraph-studio) to step through the graphs locally, and [CONTRIBUTING.md](CONTRIBUTING.md) for the full contributor workflow.

## Acknowledgments

`delve-anything` was inspired by LangChain's [Open Deep Research](https://github.com/langchain-ai/open_deep_research) and adapts parts of it (including portions of the clarification prompt and schema). The architecture has since been substantially redesigned and extended. This project is not affiliated with or endorsed by LangChain.

## License

Released under the [MIT License](LICENSE). Material adapted from Open Deep Research remains under LangChain's MIT license; see [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).

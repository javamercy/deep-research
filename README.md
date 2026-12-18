<div align="center">

<img src="assets/logo.png" alt="delve-anything logo" width="112" height="112">

# delve-anything

[![CI](https://github.com/javamercy/delve-anything/actions/workflows/ci.yml/badge.svg)](https://github.com/javamercy/delve-anything/actions/workflows/ci.yml)
[![Python 3.13+](https://img.shields.io/badge/python-3.13%2B-3776ab)](https://www.python.org/)
[![License: MIT](https://img.shields.io/badge/license-MIT-green)](LICENSE)
[![Status: Beta](https://img.shields.io/badge/status-beta-blue)](CHANGELOG.md)

**PhD-grade research reports from one prompt. Pennies, not subscriptions.**

`delve-anything` is an open-source multi-agent researcher built on LangGraph. Give it a complex question and it plans the investigation, sends parallel agents to gather and compress live web evidence, and writes a cited Markdown report (10K–30K words) with deterministic citation verification, for roughly \$0.15–\$0.35 in default model spend. Plug in OpenRouter, OpenAI, Anthropic, Gemini, or Ollama, and run from the terminal or [LangGraph Studio](#run-in-langgraph-studio).

[Quick Start](#quick-start) · [Examples](#examples--sample-reports) · [Usage](#usage) · [How It Works](#how-it-works) · [Models](#models--providers) · [Documentation](#documentation)

<img src="assets/readme-loop.webp" alt="A question becomes a clarified plan, parallel researchers search and check their findings, and one report comes out with numbered sources" width="100%">

</div>

## Why `delve-anything`?

<table>
<tr>
<td valign="top" width="50%">

**Citations you can trust**<br>
Every claim is checked against retrieved pages, and code (not the LLM) numbers the final references, automatically dropping any ungrounded citation.

</td>
<td valign="top" width="50%">

**Plans before it searches**<br>
Clarifies vague prompts up front, runs quick background recon when needed, and breaks complex questions into ordered tasks in your language.

</td>
</tr>
<tr>
<td valign="top" width="50%">

**Parallel researchers that adapt**<br>
Multiple agents search the web at once while a supervisor reviews verified findings and dispatches capped, targeted follow-ups for central unresolved gaps.

</td>
<td valign="top" width="50%">

**Built to survive long runs**<br>
Automatic retries, fallback models, and partial-report salvage keep a timeout or rate limit from wiping out minutes of research.

</td>
</tr>
<tr>
<td valign="top" width="50%">

**Any provider, smart budgets**<br>
Ready out of the box for OpenRouter, OpenAI, Anthropic, Gemini, and local Ollama. Use one model everywhere, or tune all 11 roles to spend only where it matters.

</td>
<td valign="top" width="50%">

**Terminal-native or visual**<br>
Run from the CLI with live progress, cost tracking, and pipe-friendly Markdown, or open LangGraph Studio to step through the pipeline in a browser.

</td>
</tr>
</table>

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

To pin a specific release tag, append `@v0.2.0` to the URL.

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

Captured on the run from the table below ([Japan's elderly consumer market, DeepResearch Bench #51](examples/japan-elderly-market-2020-2050.md))

![delve-anything terminal session for Japan's elderly consumer market (DeepResearch Bench #51): 4 supervisor rounds, 220 sources gathered, 125 cited, completed in 63m 17.1s at $0.3380](assets/terminal-session.svg)

### Sample reports

Generated with default settings (`openrouter:deepseek/deepseek-v4.1-flash-1214`, `fp8` capped at $0.30/M output, limits `5 × 4 × 6`, `max_concurrent_llm_calls = 12`, both reviewers off, `--no-clarify`; December 2026) on 5 English prompts from [DeepResearch Bench](https://github.com/Ayanami0730/deep_research_bench). Costs are OpenRouter-reported LLM spend and exclude Tavily search usage.

<table>
  <thead>
    <tr>
      <th align="left">Report</th>
      <th align="right">Length</th>
      <th align="right">Input Tokens</th>
      <th align="right">Output Tokens</th>
      <th align="right">LLM Cost</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td>
        <a href="examples/a2a-vs-mcp-protocols.md"><strong>Google A2A vs. MCP: architecture, governance &amp; interoperability</strong></a><br>
        <sub>Software Development · DeepResearch Bench #69</sub>
      </td>
      <td align="right">10.4K words</td>
      <td align="right">1.12M<br><sub>25.1% cached</sub></td>
      <td align="right">327.4K</td>
      <td align="right">$0.18</td>
    </tr>
    <tr>
      <td>
        <a href="examples/scaling-ion-trap-quantum-computing.md"><strong>Scaling trapped-ion quantum computing to large-scale systems</strong></a><br>
        <sub>Science &amp; Technology · DeepResearch Bench #62</sub>
      </td>
      <td align="right">14.9K words</td>
      <td align="right">767.7K<br><sub>24.5% cached</sub></td>
      <td align="right">289.6K</td>
      <td align="right">$0.14</td>
    </tr>
    <tr>
      <td>
        <a href="examples/japan-elderly-market-2020-2050.md"><strong>Japan's elderly population &amp; consumer market (2020–2050)</strong></a><br>
        <sub>Finance &amp; Business · DeepResearch Bench #51</sub>
      </td>
      <td align="right">9.5K words</td>
      <td align="right">2.24M<br><sub>25.8% cached</sub></td>
      <td align="right">588.5K</td>
      <td align="right">$0.34</td>
    </tr>
    <tr>
      <td>
        <a href="examples/adas-shared-driving-liability.md"><strong>Liability allocation in ADAS shared human–machine driving</strong></a><br>
        <sub>Crime &amp; Law · DeepResearch Bench #90</sub>
      </td>
      <td align="right">15.7K words</td>
      <td align="right">2.17M<br><sub>28.7% cached</sub></td>
      <td align="right">679.1K</td>
      <td align="right">$0.35</td>
    </tr>
    <tr>
      <td>
        <a href="examples/gut-microbiota-colorectal-cancer.md"><strong>Gut microbiota, probiotics, pathobionts &amp; colorectal cancer</strong></a><br>
        <sub>Health · DeepResearch Bench #76</sub>
      </td>
      <td align="right">29.1K words</td>
      <td align="right">2.08M<br><sub>28.8% cached</sub></td>
      <td align="right">632.6K</td>
      <td align="right">$0.34</td>
    </tr>
  </tbody>
</table>

<details>
<summary>Exact DeepResearch Bench prompts</summary>

- **#69 (Software Development):** *"Please provide a detailed explanation of the differences and connections between Google's recently released A2A protocol and the MCP protocol. Furthermore, elaborate on the innovative aspects of the A2A protocol and the specific problems it is designed to address."*
- **#62 (Science & Technology):** *"What are the most effective approaches to scaling ion trap quantum computing from small-scale demonstration projects to large-scale systems capable of solving real-world problems? This research should investigate the various proposed scaling strategies, assess their feasibility, and evaluate which approaches are most likely to succeed based on current technological advancements and practical implementation challenges."*
- **#51 (Finance & Business):** *"From 2020 to 2050, how many elderly people will there be in Japan? What is their consumption potential across various aspects such as clothing, food, housing, and transportation? Based on population projections, elderly consumer willingness, and potential changes in their consumption habits, please produce a market size analysis report for the elderly demographic."*
- **#90 (Crime & Law):** *"Analyze the complex issue of liability allocation in accidents involving vehicles with advanced driver-assistance systems (ADAS) operating in a shared human-machine driving context. Your analysis should integrate technical principles of ADAS, existing legal frameworks, and relevant case law to systematically examine the boundaries of responsibility between the driver and the system. Conclude with proposed regulatory guidelines or recommendations."*
- **#76 (Health):** *"The significance of the gut microbiota in maintaining normal intestinal function has emerged as a prominent focus in contemporary research, revealing both beneficial and detrimental impacts on the equilibrium of gut health. Disruption of microbial homeostasis can precipitate intestinal inflammation and has been implicated in the pathogenesis of colorectal cancer. Conversely, probiotics have demonstrated the capacity to mitigate inflammation and retard the progression of colorectal cancer. Within this domain, key questions arise: What are the predominant types of gut probiotics? What precisely constitutes prebiotics and their mechanistic role? Which pathogenic bacteria warrant concern, and what toxic metabolites do they produce? How might these findings inform and optimize our daily dietary choices?"*

</details>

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
- **`max_concurrent_researchers` (default `4`):** Limits how many independent tasks run in parallel per round. Lower values reduce burst API load and spread work across more rounds; higher values complete wide plans in fewer rounds.
- **`max_researcher_tool_calls` (default `6`):** Limits how many web searches each researcher can run per task. Since each search can return up to 5 pages for summarization, lowering this directly reduces search and summarization spend at the cost of shallower investigation.

See [Controlling cost and time](docs/configuration.md#controlling-cost-and-time) for how every budget and concurrency setting affects run behavior, and [Where to spend](docs/models.md#where-to-spend) for per-role model choices.

## How It Works

Every run executes three LangGraph stages: **scoping**, **research**, and **writing**.

![delve-anything pipeline architecture: scoping, supervisor-led parallel research, and writing with code-verified citations](assets/pipeline-architecture.svg)

1. **Scope & plan:** Evaluates whether clarification is needed, distills a structured research brief, optionally runs up to 3 quick reconnaissance searches, and generates a dependency-aware task plan.
2. **Parallel research:** A supervisor dispatches ready tasks to parallel researchers. Each researcher queries Tavily, summarizes pages under deduplicated source IDs, compresses findings, and can optionally run a source-checking review pass (`enable_research_review`, off by default) before returning results to the supervisor.
3. **Write & verify citations:** A writer synthesizes all verified findings, and deterministic code drops unknown source IDs, numbers remaining citations, and appends the source list. An optional reviewer (`enable_report_review`, off by default) can patch gaps or unsupported statements against the evidence first.

Every run finishes with an explicit status: `completed`, `partial` (delivered with a **Limitations and recovery** header explaining what degraded), or `failed` (no report written; actionable error on `stderr`).

See [How it works](docs/how-it-works.md) for the full pipeline and failure-recovery matrix.

## Models & Providers

Models use `provider:model` notation. By default, all 11 roles use `openrouter:deepseek/deepseek-v4.1-flash-1214`, routed by OpenRouter to any fp8 endpoint that charges at most $0.30 per million output tokens (OpenRouter-only routing; other providers are unaffected).

| Provider | Model Prefix | API Key | Notes |
| --- | --- | --- | --- |
| OpenRouter | `openrouter:` | `OPENROUTER_API_KEY` | Default provider |
| OpenAI | `openai:` | `OPENAI_API_KEY` | Included out of the box |
| Anthropic | `anthropic:` | `ANTHROPIC_API_KEY` | Included out of the box |
| Google Gemini | `google_genai:` | `GOOGLE_API_KEY` or `GEMINI_API_KEY` | Included out of the box |
| Ollama | `ollama:` | None (local) | Included; raise `num_ctx` and `timeout_seconds` |
| Other LangChain providers | `<provider>:` | Provider-specific | Install via `uv tool install --with <pkg>` |

Any selected model must support tool calling and structured output. See [Models](docs/models.md) for per-role configuration across all 11 roles, reasoning effort, streaming timeouts, and fallback chains.

## Documentation

| Document | Description |
| --- | --- |
| [How it works](docs/how-it-works.md) | Pipeline stages, deterministic citations, and failure recovery |
| [Command line](docs/cli.md) | Subcommands (`run`, `config`, `doctor`), flags, stream behavior, and exit codes |
| [Configuration](docs/configuration.md) | Precedence rules, JSON config, `.env` files, concurrency, cost control, and LangSmith tracing |
| [Models](docs/models.md) | Provider setup, the 11 model roles, role options, and fallback chains |
| [Evaluations](docs/evals.md) | Eval workflow, suites (`e2e`, `plan`, `writer`), creating datasets, judges, and best practices |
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

See [Run in LangGraph Studio](#run-in-langgraph-studio) to step through the graphs locally, [Evaluations](docs/evals.md) for the LangSmith evaluation suites, dataset workflow, and best practices, and [CONTRIBUTING.md](CONTRIBUTING.md) for the full contributor workflow.

## Acknowledgments

`delve-anything` was inspired by LangChain's [Open Deep Research](https://github.com/langchain-ai/open_deep_research) and adapts parts of it (including portions of the clarification prompt and schema). The architecture has since been substantially redesigned and extended. This project is not affiliated with or endorsed by LangChain.

## License

Released under the [MIT License](LICENSE). Material adapted from Open Deep Research remains under LangChain's MIT license; see [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).

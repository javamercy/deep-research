# deep-research

Multi-agent deep research system built on LangGraph. A research question is scoped into a brief and structured plan, a supervisor delegates tasks to parallel web researchers, and a writer synthesizes and citation-checks the final Markdown report.

## Quick Start (`uvx`)

Set your search key (`TAVILY_API_KEY`) and LLM provider key (OpenRouter is configured by default, or use `--model` with OpenAI, Anthropic, Google GenAI, or Ollama):

```bash
export TAVILY_API_KEY="tvly-..."
export OPENROUTER_API_KEY="sk-or-..."

# Run directly from the repository via uvx
uvx --from . deep-research run "Compare masked diffusion LLMs with autoregressive models"

# Run directly from GitHub from any directory
uvx --from git+https://github.com/javamercy/deep-research deep-research run "Compare masked diffusion LLMs with autoregressive models"

# Override all 11 pipeline roles with a single model
uvx --from . deep-research run --model openai:gpt-5.4 "Compare WebGPU support in Firefox and Safari"

# Use Google GenAI (install optional extra)
uvx --from ".[google]" deep-research run --model google_genai:gemini-3.1-pro-preview "Compare WebGPU support in Firefox and Safari"

# Install globally as a uv tool
uv tool install .
deep-research run "Compare masked diffusion LLMs with autoregressive models"
```

Inside this repository you can also invoke `uv run deep-research ...` or `uv run python -m deep_research ...`.

## CLI Subcommands

### `deep-research run`

```bash
deep-research run [options] [question]
```

- **Question input:** Pass a positional `question`, pipe via `stdin` (`echo "..." | deep-research run`), or omit it in an interactive terminal to be prompted.
- **Stream separation:** Progress spinner, milestone logs, clarification prompts, warnings, errors, and end-of-run telemetry go strictly to `stderr`; only the final Markdown report goes to `stdout`.
- **Output file (`-o` / `--output PATH`):** Writes raw UTF-8 Markdown to `PATH` (creating parent directories) and suppresses `stdout`. On a failed run (`run_status == "failed"`), nothing is written to `stdout` or `-o` and the failure summary is shown on `stderr` (exit code `1`).
- **Clarifications:** Enabled by default on interactive TTYs (press Enter at a clarification prompt to skip with reasonable assumptions). Pass `--no-clarify` to skip, or pipe `stdin` to auto-disable clarifications.
- **Verbosity:** Default shows a hybrid spinner + milestone log; `-v` / `--verbose` adds search queries, plan tasks, recovery details, and structured logs; `-q` / `--quiet` suppresses progress and telemetry on `stderr`.
- **Raw stdout (`--raw`):** Emit raw Markdown even on an interactive TTY (piped/redirected `stdout` is always raw).

### `deep-research config`

```bash
# Scaffold a full editable config.json in ~/.config/deep-research/config.json (or $XDG_CONFIG_HOME/deep-research/config.json)
deep-research config init
deep-research config init --model anthropic:claude-sonnet-4-6

# Scaffold a project-local ./deep-research.json
deep-research config init --local --force

# Inspect the effective merged Configuration as JSON
deep-research config show
deep-research config show --raw | jq .

# Show all discovered config and .env file paths in precedence order
deep-research config path
```

### `deep-research doctor`

Run offline local diagnostics (zero network calls, zero token spend) to verify config JSON validity, `TAVILY_API_KEY`, primary LLM provider keys/packages, optional `fallback_models` keys, and LangSmith tracing status:

```bash
deep-research doctor
```

## Configuration & `.env` Precedence

User defaults respect `$XDG_CONFIG_HOME/deep-research/` and fall back to `~/.config/deep-research/`.

**`.env` loading order (highest wins):**
1. Shell environment variables
2. `--env-file PATH`
3. `./.env`
4. `$XDG_CONFIG_HOME/deep-research/.env` (or `~/.config/deep-research/.env`)

**`Configuration` JSON precedence (highest wins):**
1. CLI overrides (`--model`, `--no-clarify`, non-TTY auto-skip)
2. `--config PATH` (or `--config -` to pipe JSON on `stdin` with a positional `question`)
3. `./deep-research.json`
4. `$XDG_CONFIG_HOME/deep-research/config.json` (or `~/.config/deep-research/config.json`)
5. `DEEP_RESEARCH_*` environment variables (e.g., `DEEP_RESEARCH_DEFAULT_MODEL`, `DEEP_RESEARCH_MAX_SUPERVISOR_ITERATIONS`)
6. `Configuration` class defaults

### Example `config.json`

Use `default_model` to set a single model across all omitted roles (with safe provider defaults) while still overriding individual roles when needed:

```json
{
  "default_model": "openai:gpt-5.4",
  "allow_clarification": true,
  "max_concurrent_researchers": 4,
  "max_supervisor_iterations": 4,
  "writer_llm_config": {
    "model": "anthropic:claude-sonnet-4-6",
    "reasoning_effort": "high",
    "max_output_tokens": 32000,
    "fallback_models": [
      {
        "model": "openai:gpt-5.4"
      }
    ]
  }
}
```

## Development & Verification

```bash
# Run the full test suite (fully offline)
uv run pytest

# Format, lint, and type-check (ruff + pyrefly)
uv run python scripts/check.py
```

## Acknowledgments

This project was inspired by LangChain's [Open Deep Research](https://github.com/langchain-ai/open_deep_research) and adapts parts of it. The architecture has since been substantially redesigned and extended. It is not affiliated with or endorsed by LangChain.

## License

Released under the [MIT License](LICENSE). Material adapted from Open Deep Research remains under LangChain's MIT license; see [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).

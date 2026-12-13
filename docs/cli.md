# Command line

```text
delve-anything run [options] [question]
delve-anything config init | show | path
delve-anything doctor [options]
delve-anything --version
```

You can also invoke the CLI with `python -m delve_anything`. Add `--help` to any command to see its options.

## `run`

```bash
delve-anything run "Compare WebGPU support in Firefox and Safari" -o report.md
```

Provide the question as an argument, pipe it on standard input, or omit it in an interactive terminal to be prompted:

```bash
echo "Compare WebGPU support in Firefox and Safari" | delve-anything run > report.md
```

| Option | What it does |
| --- | --- |
| `--model PROVIDER:MODEL` | Use one model for all 11 roles in this run, with clean provider defaults |
| `--config PATH` | Use a JSON config file, or `-` to read config JSON from standard input |
| `--env-file PATH` | Load this `.env` file ahead of project and user `.env` files |
| `-o`, `--output PATH` | Save raw UTF-8 Markdown to a file and print nothing to standard output |
| `--no-clarify` | Turn off interactive clarifying questions |
| `--raw` | Print plain Markdown to standard output even in an interactive terminal |
| `-q`, `--quiet` | Hide progress, warnings, notices, and the usage summary on standard error |
| `-v`, `--verbose` | Show recon and search queries, task topics, sub-agent progress steps, recovery details, exact token counts, logs, and full tracebacks on standard error |

Notes on flags:

- `-q`/`--quiet` and `-v`/`--verbose` cannot be combined.
- `--config -` consumes standard input for config JSON, so you must pass the question as a positional argument; clarification is disabled automatically.
- `-o` checks that the destination path is writable before research starts (without creating folders or modifying existing files). When saving, it creates missing parent folders, overwrites an existing file, and writes UTF-8 with LF line endings. If saving still fails at the end of a run, the raw report is printed to standard output instead so finished research is not lost, and the exit code is `1`.

### Clarifying questions

If your question is ambiguous, you may be asked to clarify before research starts. Prompts are written to standard error. Press Enter to skip and let the run proceed with reasonable assumptions. Clarification is turned off automatically when standard input is not interactive or when `--config -` is used.

### Output and telemetry

Only the report goes to standard output (unless `-o` is used, in which case standard output stays empty). Live stage progress (grouped under **Scoping**, **Supervisor**, and **Writer**), prompts, warnings, notices, and the end-of-run summary go to standard error, so piping and redirecting are safe. In an interactive terminal, the report is formatted as Markdown unless `--raw` is passed; when redirected or piped, raw UTF-8 Markdown with LF line endings is always written.

Redirected and piped standard streams always use UTF-8 (`stdin` also accepts a UTF-8 BOM).

When a run ends (unless `--quiet` is set), a summary on standard error shows:

- Run status (`Completed`, `Partial`, or `Failed`) and elapsed duration
- Model call count, input tokens (with cache hit rate when reported), and output tokens — formatted compactly by default (`1.25M in`, `184.2K out`) and with exact raw totals plus reasoning tokens under `--verbose`
- Provider-reported cost in USD, when the provider returns it (Tavily usage is not included)
- The count of material or fatal recovery notices, if any, and the saved file path when `-o` succeeded

With OpenAI models, token counts can be lower than actual usage because some structured calls do not report usage while streaming; check your OpenAI dashboard for exact figures.

### Exit codes

| Code | Meaning |
| --- | --- |
| `0` | A report was delivered (including [partial](how-it-works.md#when-something-fails) reports), or `config`, `doctor`, `--version`, or `--help` succeeded |
| `1` | The run failed, the report could not be saved with `-o`, an unexpected error occurred, or `doctor` found a required issue |
| `2` | Invalid arguments, invalid configuration, missing explicit `--config` or `--env-file`, unusable `-o` path, or missing required credentials |
| `130` | Interrupted (`Ctrl+C` or end-of-input at an interactive prompt) |

When a run fails, nothing is written to standard output or `-o`. The failure summary is shown on standard error.

## `config`

| Command | What it does |
| --- | --- |
| `config init` | Create `~/.config/delve-anything/config.json` (or under `$XDG_CONFIG_HOME`) |
| `config init --local` | Create `./delve-anything.json` |
| `config init -o PATH` | Create a config file at `PATH` (`--local` and `-o` cannot be combined) |
| `config show` | Print the effective merged settings as JSON to standard output |
| `config path` | List discovered config and `.env` paths, highest precedence first |

Details:

- `config init` writes a complete editable `Configuration` JSON file with `as_of: null` and LF line endings, and prints the written path to standard error. It refuses to overwrite an existing file unless `--force` is passed. Pass `--model PROVIDER:MODEL` to populate `default_model` and all 11 roles with that model.
- `config show` accepts `--model`, `--config` (including `-` for standard input), `--env-file`, and `--raw` (plain JSON without syntax highlighting).
- `config path` accepts optional `--config PATH` and `--env-file PATH` to include those files in the listing. On a terminal it prints a table; when piped it outputs `kind | label | path | status` lines.

See [Configuration](configuration.md) for precedence rules and what each setting does.

## `doctor`

```bash
delve-anything doctor [--config PATH] [--env-file PATH]
```

Checks discovered config and `.env` paths, configuration JSON validity, required API keys (`TAVILY_API_KEY` and primary LLM providers), fallback-only provider keys (warnings), and LangSmith tracing status. Accepts `--config` (including `-` for standard input) and `--env-file`.

`doctor` runs offline and makes no API calls, so it catches missing keys and invalid config files without spending money, but it cannot verify whether a key is valid or has model access. It exits `0` when all required checks pass (even if warnings are shown) and `1` if any required check fails or config cannot be loaded.

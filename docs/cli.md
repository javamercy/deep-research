# Command line

```text
delve-anything run [options] [question]
delve-anything config init | show | path
delve-anything doctor
delve-anything --version
```

Add `--help` to any command to see its options.

## `run`

```bash
delve-anything run "Compare WebGPU support in Firefox and Safari" -o report.md
```

The question can be an argument, piped in, or typed when prompted:

```bash
echo "Compare WebGPU support in Firefox and Safari" | delve-anything run > report.md
```

| Option | What it does |
| --- | --- |
| `--model PROVIDER:MODEL` | Use one model for every role in this run |
| `--config PATH` | Use this config file; `-` reads JSON from standard input |
| `--env-file PATH` | Load this `.env` file before the others |
| `-o`, `--output PATH` | Save the report to a file and print nothing to standard output |
| `--no-clarify` | Don't ask clarifying questions |
| `--raw` | Print plain Markdown in the terminal instead of formatted text |
| `-q`, `--quiet` | Hide progress, warnings, and the usage summary |
| `-v`, `--verbose` | Also show search queries, plan changes, and full error traces |

`-o` creates missing folders and overwrites an existing file. The path is checked before research starts. If saving still fails at the end, the report is printed to standard output instead and the exit code is `1`.

### Clarifying questions

If your question is ambiguous, you may be asked about it before research starts. Press Enter to skip and let the run make reasonable assumptions. Questions are turned off automatically when input is piped.

### Output

Only the report goes to standard output. Progress, warnings, and questions go to standard error, so piping and redirecting are safe. Redirected text is always UTF-8.

When a run ends, a summary shows its status, duration, model calls, and tokens. Cost is included when the provider reports it. Tavily usage is not included. With OpenAI models, token counts can be too low, because some structured calls don't report usage while streaming; use your OpenAI dashboard for exact figures.

### Exit codes

| Code | Meaning |
| --- | --- |
| `0` | A report was delivered. It may be [partial](how-it-works.md#when-something-fails) |
| `1` | The run failed, the report could not be saved, or `doctor` found a problem |
| `2` | Wrong usage, invalid configuration, or missing keys |
| `130` | Interrupted |

If a run fails, no report is printed or saved. The reason is shown on standard error.

## `config`

| Command | What it does |
| --- | --- |
| `config init` | Create `~/.config/delve-anything/config.json` |
| `config init --local` | Create `./delve-anything.json` |
| `config init -o PATH` | Create a config file somewhere else |
| `config show` | Print the final merged settings as JSON |
| `config path` | List the files that are checked, highest priority first |

`config init` won't replace an existing file unless you add `--force`. Use `--model PROVIDER:MODEL` to fill in every role with one model. `config show` also accepts `--model`, `--config`, `--env-file`, and `--raw`.

See [Configuration](configuration.md) for what the settings do.

## `doctor`

Checks your config, API keys, and provider packages. It works offline and costs nothing, so it can tell you that a key is missing but not that a key is invalid.

```bash
delve-anything doctor
```

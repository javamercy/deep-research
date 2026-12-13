# Security

## Reporting a vulnerability

Please don't open a public issue. Use [private vulnerability reporting](https://github.com/javamercy/delve-anything/security/advisories/new) and include the steps to reproduce the problem. Fixes are made for the latest release only.

## Things to know

- **Web pages are untrusted.** A page can contain text that tries to influence the models. Prompts tell the models to treat pages as data, but this is not a complete defense. The researchers can only search the web; they can't run code or read your files.
- **Keys stay out of config files.** Keep them in environment variables or a `.env` file, and don't commit that file.
- **Check logs before sharing them.** Known key formats are removed from recovery messages, but `--verbose` output and LangSmith traces can contain your question, web content, and error details.

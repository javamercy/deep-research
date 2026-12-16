"""Experiment metadata (APPROACH §7): what makes a score traceable to the code that made it.

Every experiment the runner starts carries:
- `git`: commit SHA, branch and a dirty flag (tracked changes or untracked files);
- `prompts`: `module.CONSTANT:hash` for every prompt string in
  `delve_anything.prompts` (fills LangSmith's Prompts column), and `prompts_hash`
  over all of them;
- `models`: the distinct agent model IDs (fills the Models column), and
  `agent_llm` per node: model, OpenRouter provider settings, temperature,
  reasoning effort, max output tokens, fallbacks;
- `configuration_hash`: hash of the whole agent `Configuration` except `as_of`
  (models, providers, limits); the pre-run cost estimate only uses past
  experiments with the same hash;
- `provider_routing_constrained`: whether every node's OpenRouter routing is
  constrained (APPROACH §9): pinned to one endpoint with fallbacks off, or
  filtered to named quantizations under a completion price cap. False for
  suites with no agent and for non-OpenRouter nodes;
- `judge`: judge model and prompt version (`None` until judge plumbing exists);
- `simulated_user`: simulated-user model, provider and prompt hash (`None` for
  suites without one);
- `dataset_name`, `dataset_version` (tag), `dataset_splits`, `num_repetitions`,
  `search_cache_version`: the keys `evals.tools.export_experiment` reads.

Not covered by `prompts_hash`: field descriptions in structured-output schemas,
which also reach the model.
"""

from __future__ import annotations

import hashlib
import importlib
import json
import pkgutil
import subprocess
from importlib.metadata import version
from typing import TYPE_CHECKING, Any, Final

import delve_anything.prompts
from delve_anything.configuration import LLM_CONFIG_FIELD_NAMES, Configuration

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence
    from pathlib import Path

HASH_LENGTH: Final[int] = 12
_LLM_CONFIG_SUFFIX: Final[str] = "_llm_config"
_PACKAGES: Final[tuple[str, ...]] = ("langgraph", "langchain-core", "langsmith")


def _short_hash(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:HASH_LENGTH]


def _git(repo: Path, *args: str) -> str:
    return subprocess.run(
        ["git", *args],
        cwd=repo,
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()


def git_info(repo: Path) -> dict[str, Any]:
    """Commit SHA, branch and dirty flag of the checkout at `repo`."""
    return {
        "sha": _git(repo, "rev-parse", "HEAD"),
        "branch": _git(repo, "rev-parse", "--abbrev-ref", "HEAD"),
        "dirty": bool(_git(repo, "status", "--porcelain")),
    }


def prompt_hashes() -> dict[str, str]:
    """`module.CONSTANT` -> short hash, for every prompt string in `delve_anything.prompts`."""
    hashes: dict[str, str] = {}
    package = delve_anything.prompts
    for module_info in sorted(pkgutil.iter_modules(package.__path__), key=lambda m: m.name):
        module = importlib.import_module(f"{package.__name__}.{module_info.name}")
        for name, value in sorted(vars(module).items()):
            if name.isupper() and isinstance(value, str):
                hashes[f"{module_info.name}.{name}"] = _short_hash(value)
    return hashes


# Any: provider settings are arbitrary JSON forwarded to OpenRouter.
def _is_routing_constrained(provider_kwargs: dict[str, Any]) -> bool:
    """One endpoint with fallbacks off, or quantization-filtered under a completion price cap.

    The cap counts only as a string: the OpenRouter SDK drops the whole
    `provider` block when a `max_price` value is a number.
    """
    provider = provider_kwargs.get("openrouter_provider") or {}
    chosen = provider.get("only") or provider.get("order") or []
    pinned = len(chosen) == 1 and provider.get("allow_fallbacks") is False
    max_price = provider.get("max_price") or {}
    filtered = bool(provider.get("quantizations")) and isinstance(max_price.get("completion"), str)
    return pinned or filtered


def agent_llm(configuration: Configuration) -> dict[str, dict[str, Any]]:
    """Model settings per node, keyed by node role (e.g. `researcher`)."""
    nodes: dict[str, dict[str, Any]] = {}
    for field_name in LLM_CONFIG_FIELD_NAMES:
        config = getattr(configuration, field_name)
        nodes[field_name.removesuffix(_LLM_CONFIG_SUFFIX)] = {
            "model": config.model,
            "openrouter_provider": config.provider_kwargs.get("openrouter_provider"),
            "routing_constrained": _is_routing_constrained(config.provider_kwargs),
            "temperature": config.temperature,
            "reasoning_effort": config.reasoning_effort,
            "max_output_tokens": config.max_output_tokens,
            "fallback_models": [fallback.model for fallback in config.fallback_models],
        }
    return nodes


def pipeline_switches(configuration: Configuration | None) -> dict[str, bool] | None:
    """Which optional pipeline stages ran, or `None` for suites with no agent."""
    if configuration is None:
        return None
    return {
        "research_review": configuration.enable_research_review,
        "report_review": configuration.enable_report_review,
    }


def disabled_stages(metadata: Mapping[str, Any]) -> list[str]:
    """Names of the pipeline stages an experiment's metadata marks as switched off."""
    switches = metadata.get("pipeline") or {}
    return sorted(stage for stage, enabled in switches.items() if not enabled)


def configuration_hash(configuration: Configuration | None) -> str | None:
    """Hash of everything in `configuration` that shapes a run's cost, or `None`.

    Covers every field except `as_of`, which changes per example but not cost:
    models, providers, reasoning, output caps and run limits.
    """
    if configuration is None:
        return None
    dumped = configuration.model_dump(mode="json", exclude={"as_of"})
    return _short_hash(json.dumps(dumped, sort_keys=True))


# Any: experiment metadata is arbitrary JSON.
def build_metadata(
    *,
    repo: Path,
    suite: str,
    kind: str,
    version_number: int,
    configuration: Configuration | None,
    dataset_name: str,
    dataset_version: str | None,
    dataset_splits: Sequence[str] | None,
    num_repetitions: int,
    search_cache_version: str | None,
    judge: dict[str, Any] | None = None,
    simulated_user: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """All metadata for one experiment. `configuration=None` for suites with no agent."""
    prompts = prompt_hashes()
    llm = agent_llm(configuration) if configuration is not None else {}
    return {
        "suite": suite,
        "kind": kind,
        "version": version_number,
        "git": git_info(repo),
        "prompts": [f"{name}:{digest}" for name, digest in prompts.items()],
        "prompts_hash": _short_hash("\n".join(f"{k}={v}" for k, v in prompts.items())),
        "models": sorted({node["model"] for node in llm.values()}),
        "agent_llm": llm,
        "configuration_hash": configuration_hash(configuration),
        "pipeline": pipeline_switches(configuration),
        "provider_routing_constrained": bool(llm)
        and all(node["routing_constrained"] for node in llm.values()),
        "judge": judge,
        "simulated_user": simulated_user,
        "dataset_name": dataset_name,
        "dataset_version": dataset_version,
        "dataset_splits": list(dataset_splits) if dataset_splits else None,
        "num_repetitions": num_repetitions,
        "search_cache_version": search_cache_version,
        "packages": {name: version(name) for name in _PACKAGES},
    }

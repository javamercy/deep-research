"""Experiment metadata: git state, prompt hashes and per-node model settings.

Baseline: existing behavior of `evals.metadata`; keys read by `evals.tools.export_experiment`.
"""

from __future__ import annotations

import subprocess
from datetime import date
from typing import TYPE_CHECKING

from evals import metadata as md

import delve_anything.prompts.scoping as scoping_prompts
from delve_anything.configuration import LLM_CONFIG_FIELD_NAMES, Configuration

if TYPE_CHECKING:
    from pathlib import Path

    import pytest


def _repo(tmp_path: Path) -> Path:
    def git(*args: str) -> None:
        subprocess.run(["git", *args], cwd=tmp_path, check=True, capture_output=True)

    git("init", "-q", "-b", "main")
    git("config", "user.email", "t@example.com")
    git("config", "user.name", "t")
    (tmp_path / "f.txt").write_text("a", encoding="utf-8")
    git("add", "f.txt")
    git("commit", "-q", "-m", "init")
    return tmp_path


def test_git_info_reports_sha_branch_and_dirty(tmp_path: Path) -> None:
    repo = _repo(tmp_path)

    clean = md.git_info(repo)
    (repo / "f.txt").write_text("b", encoding="utf-8")
    edited = md.git_info(repo)
    (repo / "f.txt").write_text("a", encoding="utf-8")
    (repo / "new.txt").write_text("x", encoding="utf-8")
    untracked = md.git_info(repo)

    assert len(clean["sha"]) == 40
    assert clean["branch"] == "main"
    assert clean["dirty"] is False
    assert edited["dirty"] is True
    assert untracked["dirty"] is True


def test_prompt_hashes_cover_every_prompt_and_change_with_the_text(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    before = md.prompt_hashes()
    monkeypatch.setattr(
        scoping_prompts,
        "CREATE_PLAN_SYSTEM_PROMPT",
        scoping_prompts.CREATE_PLAN_SYSTEM_PROMPT + " ",
    )
    after = md.prompt_hashes()

    assert "scoping.ASSESS_CLARIFICATION_SYSTEM_PROMPT" in before
    assert "researcher.SUMMARIZE_WEBPAGE_SYSTEM_PROMPT" in before
    assert {name.split(".")[0] for name in before} == {
        "researcher",
        "scoping",
        "supervisor",
        "writer",
    }
    changed = [name for name in before if before[name] != after[name]]
    assert changed == ["scoping.CREATE_PLAN_SYSTEM_PROMPT"]


def test_agent_llm_lists_every_node_and_detects_constrained_routing() -> None:
    default = md.agent_llm(Configuration())
    constrained = {
        "one-endpoint": {"openrouter_provider": {"order": ["a/fp8"], "allow_fallbacks": False}},
        "fp8-under-cap": {
            "openrouter_provider": {
                "allow_fallbacks": True,
                "quantizations": ["fp8"],
                "max_price": {"completion": "0.30"},
            }
        },
    }
    unconstrained = {
        "price-sorted": {"openrouter_provider": {"sort": "price", "allow_fallbacks": False}},
        "two-endpoints": {
            "openrouter_provider": {"order": ["a/fp8", "b/fp8"], "allow_fallbacks": False}
        },
        "fallbacks-on": {"openrouter_provider": {"only": ["a/fp8"], "allow_fallbacks": True}},
        "fp8-without-cap": {"openrouter_provider": {"quantizations": ["fp8"]}},
        "cap-without-quantization": {"openrouter_provider": {"max_price": {"completion": "0.3"}}},
        "numeric-cap-the-sdk-drops": {
            "openrouter_provider": {"quantizations": ["fp8"], "max_price": {"completion": 0.3}}
        },
        "prompt-cap-only": {
            "openrouter_provider": {"quantizations": ["fp8"], "max_price": {"prompt": "0.1"}}
        },
        "no-routing": {},
    }

    assert len(default) == len(LLM_CONFIG_FIELD_NAMES)
    assert all(node["routing_constrained"] for node in default.values())
    for label, provider_kwargs in {**constrained, **unconstrained}.items():
        researcher = Configuration().researcher_llm_config.model_copy(
            update={"provider_kwargs": provider_kwargs}
        )
        nodes = md.agent_llm(Configuration(researcher_llm_config=researcher))
        assert nodes["researcher"]["routing_constrained"] is (label in constrained), label
        assert nodes["writer"]["routing_constrained"] is True, label


def test_build_metadata_has_the_keys_the_export_reads(tmp_path: Path) -> None:
    meta = md.build_metadata(
        repo=_repo(tmp_path),
        suite="e2e",
        kind="baseline",
        version_number=2,
        configuration=Configuration(),
        dataset_name="e2e-tasks",
        dataset_version="v0",
        dataset_splits=None,
        num_repetitions=3,
        search_cache_version="v1",
    )

    assert meta["num_repetitions"] == 3
    assert meta["dataset_version"] == "v0"
    assert meta["dataset_splits"] is None
    assert meta["provider_routing_constrained"] is True
    assert meta["configuration_hash"] == md.configuration_hash(Configuration())
    assert meta["pipeline"] == {"research_review": False, "report_review": False}
    assert meta["judge"] is None
    assert meta["simulated_user"] is None
    assert meta["models"] == sorted({node["model"] for node in meta["agent_llm"].values()})
    assert all(":" in entry for entry in meta["prompts"])
    assert set(meta["packages"]) == {"langgraph", "langchain-core", "langsmith"}


def test_suite_without_agent_has_no_models(tmp_path: Path) -> None:
    meta = md.build_metadata(
        repo=_repo(tmp_path),
        suite="judge-ruler",
        kind="ruler",
        version_number=1,
        configuration=None,
        dataset_name="d",
        dataset_version=None,
        dataset_splits=["dev"],
        num_repetitions=1,
        search_cache_version=None,
    )

    assert meta["models"] == []
    assert meta["configuration_hash"] is None
    assert meta["provider_routing_constrained"] is False
    assert meta["dataset_splits"] == ["dev"]


def test_configuration_hash_ignores_as_of_but_tracks_limits_and_models() -> None:
    base = Configuration(as_of=date(2026, 12, 15))
    same_but_other_date = Configuration(as_of=date(2025, 1, 1))
    other_limits = base.model_copy(update={"max_supervisor_iterations": 1})
    other_model = base.model_copy(
        update={
            "writer_llm_config": base.writer_llm_config.model_copy(
                update={"model": "openrouter:deepseek/deepseek-v4.1-flash-1017"}
            )
        }
    )

    digest = md.configuration_hash(base)

    assert digest is not None
    assert len(digest) == md.HASH_LENGTH
    assert md.configuration_hash(same_but_other_date) == digest
    assert md.configuration_hash(other_limits) != digest
    assert md.configuration_hash(other_model) != digest
    assert md.configuration_hash(None) is None


def test_build_metadata_records_the_simulated_user(tmp_path: Path) -> None:
    from evals.simulated_user import simulated_user_metadata

    meta = md.build_metadata(
        repo=_repo(tmp_path),
        suite="e2e",
        kind="baseline",
        version_number=1,
        configuration=Configuration(),
        dataset_name="e2e-tasks",
        dataset_version=None,
        dataset_splits=None,
        num_repetitions=1,
        search_cache_version="v1",
        simulated_user=simulated_user_metadata(),
    )

    assert meta["simulated_user"]["model"] == "openrouter:tencent/hy4-flash"
    assert meta["simulated_user"]["prompt_hash"]


def test_switched_off_stages_are_readable_and_change_the_configuration_hash() -> None:
    configuration = Configuration()  # both reviewers are off by default

    assert md.pipeline_switches(configuration) == {
        "research_review": False,
        "report_review": False,
    }
    assert md.pipeline_switches(None) is None
    assert md.disabled_stages({"pipeline": md.pipeline_switches(configuration)}) == [
        "report_review",
        "research_review",
    ]
    assert md.disabled_stages({}) == []
    assert md.configuration_hash(configuration) != md.configuration_hash(
        Configuration(enable_report_review=True)
    )

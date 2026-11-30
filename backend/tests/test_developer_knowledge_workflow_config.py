"""Validate the developer investigation workflow's operator config example."""

from __future__ import annotations

from pathlib import Path

import pytest
import yaml

pytestmark = pytest.mark.bundled_extension


def test_workflow_config_matches_deerflow_runtime_schemas():
    root = Path(__file__).resolve().parents[2]
    example = root / "examples/deerflow-extension-developer-knowledge/workflow-config.example.yaml"
    config = yaml.safe_load(example.read_text(encoding="utf-8"))

    from deerflow.config.hitl_approval_config import HitlApprovalConfig
    from deerflow.config.subagent_runtime_config import SubagentRuntimeConfig
    from deerflow.config.subagents_config import SubagentsAppConfig

    subagents = SubagentsAppConfig.model_validate(config["subagents"])
    runtime = SubagentRuntimeConfig.model_validate(config["subagent_runtime"])
    approvals = HitlApprovalConfig.model_validate(config["hitl_approval"])
    skill_path = root / "skills/public/deerflow-issue-investigation/SKILL.md"
    skill_contents = skill_path.read_text(encoding="utf-8")

    from deerflow.skills.validation import validate_skill_frontmatter_text

    skill_valid, skill_message, skill_name = validate_skill_frontmatter_text(skill_contents)

    assert skill_valid, skill_message
    assert skill_name == skill_path.parent.name
    assert set(subagents.custom_agents) == {"docs_researcher", "code_researcher"}
    assert subagents.max_total_per_run == 3
    assert runtime.checkpoint_enabled is True
    assert approvals.enabled is True
    assert approvals.default_mode == "ask"
    assert approvals.allowed_modes == ["ask"]
    assert approvals.allow_tools == ["knowledge_search", "task", "task_status", "grep", "glob", "read_file", "ls"]
    assert subagents.custom_agents["docs_researcher"].tools == ["knowledge_search"]
    assert subagents.custom_agents["code_researcher"].tools == ["knowledge_search"]
    assert subagents.custom_agents["docs_researcher"].max_turns == 2
    assert subagents.custom_agents["code_researcher"].max_turns == 2
    assert approvals.always_ask_tools == [
        "bash",
        "ext_deerflow_developer_k_prepare_customer_reply_be21c8921077",
        "ext_deerflow_developer_k_request_answer_review_c42802f7f6b4",
    ]
    assert "For an issue that needs both independent tracks, delegate once" in skill_contents
    assert "the engineer can edit, approve, or reject the draft" in skill_contents

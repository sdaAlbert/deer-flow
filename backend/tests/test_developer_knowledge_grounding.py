"""Focused tests for optional evidence-grounded response middleware."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage

pytestmark = pytest.mark.bundled_extension


@pytest.fixture
def grounding(monkeypatch):
    root = Path(__file__).resolve().parents[2]
    monkeypatch.syspath_prepend(str(root / "examples/deerflow-extension-developer-knowledge"))
    for name in tuple(sys.modules):
        if name == "deerflow_extension_developer_knowledge" or name.startswith("deerflow_extension_developer_knowledge."):
            sys.modules.pop(name)
    from deerflow_extension_developer_knowledge.grounding import GroundingMiddleware

    from deerflow.knowledge import KnowledgeSource
    from deerflow.knowledge.sources import citation, source_artifact

    source = KnowledgeSource(provider="test", title="docs/setup.md", excerpt="IHS uses SSLClientAuth required for mandatory client certificate authentication.")
    return GroundingMiddleware, source, citation(source), source_artifact([source])


def _state(grounding, answer: str, *, include_evidence: bool = True):
    _, _source, citation, artifact = grounding
    messages = [HumanMessage(content="How do I require client certificates?")]
    if include_evidence:
        messages.append(
            ToolMessage(
                name="knowledge_search",
                tool_call_id="search-1",
                content=f"[1] {citation}\nIHS uses SSLClientAuth required for mandatory client certificate authentication.",
                artifact=artifact,
            )
        )
    messages.append(AIMessage(content=answer))
    return {"messages": messages}


@pytest.mark.asyncio
async def test_grounding_guard_rejects_missing_or_fabricated_citations(grounding):
    middleware, *_ = grounding
    response = await middleware().aafter_model(_state(grounding, "Set SSLClientAuth required."), SimpleNamespace(context={}))

    assert response["messages"][0].content.startswith("本次检索到的资料不足")
    assert response["messages"][0].additional_kwargs["deerflow_grounding_outcome"] == "citation_missing_or_invalid"


@pytest.mark.asyncio
async def test_grounding_guard_skips_turns_without_knowledge_search(grounding):
    middleware, *_ = grounding
    response = await middleware().aafter_model(_state(grounding, "A general answer", include_evidence=False), SimpleNamespace(context={}))

    assert response is None


@pytest.mark.asyncio
async def test_grounding_guard_accepts_supported_answer_and_traces_review(monkeypatch, grounding):
    middleware, _source, citation, _artifact = grounding
    expected = f"Use `SSLClientAuth required`. {citation}"
    calls = []

    class Reviewer:
        async def ainvoke(self, messages, *, config):
            calls.append((messages, config))
            return AIMessage(
                content=json.dumps(
                    {
                        "draft_grounded": True,
                        "corrected_answer_grounded": True,
                        "corrected_answer": expected,
                        "reason": "supported",
                    }
                )
            )

    monkeypatch.setattr("deerflow.models.create_chat_model", lambda **_kwargs: Reviewer())
    response = await middleware().aafter_model(_state(grounding, expected), SimpleNamespace(context={"app_config": object()}))

    assert response["messages"][0].content == expected
    assert response["messages"][0].additional_kwargs["deerflow_grounding_outcome"] == "grounded"
    assert calls[0][1]["run_name"] == "rag_grounding_review"


@pytest.mark.asyncio
async def test_grounding_guard_accepts_one_evidence_limited_rewrite(monkeypatch, grounding):
    middleware, _source, citation, _artifact = grounding
    draft = f"Use `SSLClientAuth required` and disable every legacy protocol. {citation}"
    repaired = f"Use `SSLClientAuth required`. {citation}"

    class Reviewer:
        async def ainvoke(self, _messages, *, config):
            return AIMessage(
                content=json.dumps(
                    {
                        "draft_grounded": False,
                        "corrected_answer_grounded": True,
                        "corrected_answer": repaired,
                        "reason": "removed unsupported claim",
                    }
                )
            )

    monkeypatch.setattr("deerflow.models.create_chat_model", lambda **_kwargs: Reviewer())
    response = await middleware().aafter_model(_state(grounding, draft), SimpleNamespace(context={"app_config": object()}))

    assert response["messages"][0].content == repaired
    assert response["messages"][0].additional_kwargs["deerflow_grounding_outcome"] == "repaired_once"


@pytest.mark.asyncio
async def test_grounding_guard_keeps_supported_repair_when_draft_was_unsupported(monkeypatch, grounding):
    middleware, _source, citation, _artifact = grounding
    draft = f"This is definitely the cause; disable it and the issue will be fixed. {citation}"
    repaired = f"One possible cause is this setting. Check it before changing configuration. {citation}"

    class Reviewer:
        async def ainvoke(self, _messages, *, config):
            return AIMessage(
                content=json.dumps(
                    {
                        "draft_grounded": False,
                        "corrected_answer_grounded": True,
                        "corrected_answer": repaired,
                        "reason": "removed unsupported certainty and action",
                    }
                )
            )

    monkeypatch.setattr("deerflow.models.create_chat_model", lambda **_kwargs: Reviewer())
    response = await middleware().aafter_model(_state(grounding, draft), SimpleNamespace(context={"app_config": object()}))

    assert response["messages"][0].content == repaired
    assert response["messages"][0].additional_kwargs["deerflow_grounding_outcome"] == "repaired_once"


@pytest.mark.asyncio
async def test_grounding_guard_still_rejects_unsupported_repair(monkeypatch, grounding):
    middleware, _source, citation, _artifact = grounding
    draft = f"This is definitely the cause. {citation}"

    class Reviewer:
        async def ainvoke(self, _messages, *, config):
            return AIMessage(
                content=json.dumps(
                    {
                        "draft_grounded": False,
                        "corrected_answer_grounded": False,
                        "corrected_answer": f"This will definitely fix it. {citation}",
                        "reason": "repair remains unsupported",
                    }
                )
            )

    monkeypatch.setattr("deerflow.models.create_chat_model", lambda **_kwargs: Reviewer())
    response = await middleware().aafter_model(_state(grounding, draft), SimpleNamespace(context={"app_config": object()}))

    assert response["messages"][0].content.startswith("本次检索到的资料不足")
    assert response["messages"][0].additional_kwargs["deerflow_grounding_outcome"] == "insufficient_evidence"


@pytest.mark.asyncio
async def test_grounding_guard_fails_closed_when_reviewer_errors(monkeypatch, grounding):
    middleware, _source, citation, _artifact = grounding
    answer = f"Use `SSLClientAuth required`. {citation}"

    class Reviewer:
        async def ainvoke(self, _messages, *, config):
            raise RuntimeError("provider failure")

    monkeypatch.setattr("deerflow.models.create_chat_model", lambda **_kwargs: Reviewer())
    response = await middleware().aafter_model(_state(grounding, answer), SimpleNamespace(context={"app_config": object()}))

    assert response["messages"][0].content.startswith("本次检索到的资料不足")
    assert response["messages"][0].additional_kwargs["deerflow_grounding_outcome"] == "grounding_check_failed"


def test_grounding_observation_records_outcome_without_excerpt_text(grounding, monkeypatch):
    import langfuse
    from deerflow_extension_developer_knowledge.observability import finish_grounding_observation, grounding_observation

    from deerflow.knowledge import KnowledgeSource

    class Observation:
        def __init__(self):
            self.started = None
            self.updates = []

        def __enter__(self):
            return self

        def __exit__(self, *_args):
            return False

        def update(self, **kwargs):
            self.updates.append(kwargs)

    class Client:
        def start_as_current_observation(self, **kwargs):
            observation.started = kwargs
            return observation

    observation = Observation()
    monkeypatch.setattr(langfuse, "get_client", lambda: Client())
    monkeypatch.setattr("deerflow.config.get_enabled_tracing_providers", lambda: ["langfuse"])
    source = KnowledgeSource(provider="test", title="docs/setup.md", excerpt="Sensitive retrieved excerpt")

    with grounding_observation("How do I configure SSL?", "Enable mTLS.", [source]) as span:
        finish_grounding_observation(span, outcome="grounded", answer="Enable mTLS.")

    assert observation.started["name"] == "rag_grounding_guard"
    assert observation.started["input"]["sources"] == [{"source_id": source.id, "title": "docs/setup.md", "excerpt_chars": len(source.excerpt)}]
    assert "Sensitive retrieved excerpt" not in str(observation.started)
    assert observation.updates == [{"output": {"outcome": "grounded", "answer": "Enable mTLS."}}]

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


def _assert_answer_review_request(response, middleware, *, outcome):
    message = response["messages"][0]
    assert "工程师核验" in message.content
    assert len(message.tool_calls) == 1
    call = message.tool_calls[0]
    assert call["name"] == middleware.answer_review_tool_name
    assert call["args"]["question"]
    assert call["args"]["draft"]
    assert call["args"]["review_reason"]
    assert call["args"]["evidence"]
    assert message.additional_kwargs["deerflow_grounding_outcome"] == outcome


@pytest.mark.asyncio
async def test_grounding_guard_rejects_missing_citation_when_reviewer_cannot_repair(monkeypatch, grounding):
    middleware, *_ = grounding

    class Reviewer:
        async def ainvoke(self, _messages, *, config):
            return AIMessage(
                content=json.dumps(
                    {
                        "draft_grounded": False,
                        "corrected_answer_grounded": False,
                        "task_answered": False,
                        "corrected_answer": "The supplied excerpt does not support a useful answer.",
                        "reason": "no citeable supported correction",
                    }
                )
            )

    monkeypatch.setattr("deerflow.models.create_chat_model", lambda **_kwargs: Reviewer())
    response = await middleware().aafter_model(_state(grounding, "Set SSLClientAuth required."), SimpleNamespace(context={}))

    _assert_answer_review_request(response, middleware(), outcome="awaiting_engineer_review")


@pytest.mark.asyncio
async def test_grounding_guard_lets_reviewer_add_citation_from_retrieved_sources(monkeypatch, grounding):
    middleware, _source, citation, _artifact = grounding
    repaired = f"Use `SSLClientAuth required`. {citation}"
    calls = []

    class Reviewer:
        async def ainvoke(self, messages, *, config):
            calls.append(messages)
            return AIMessage(
                content=json.dumps(
                    {
                        "draft_grounded": False,
                        "corrected_answer_grounded": True,
                        "task_answered": True,
                        "corrected_answer": repaired,
                        "reason": "added a citation copied from the retrieved source",
                    }
                )
            )

    monkeypatch.setattr("deerflow.models.create_chat_model", lambda **_kwargs: Reviewer())
    response = await middleware().aafter_model(
        _state(grounding, "Use `SSLClientAuth required`."),
        SimpleNamespace(context={"app_config": object()}),
    )

    assert len(calls) == 1
    assert response["messages"][0].content == repaired
    assert response["messages"][0].additional_kwargs["deerflow_grounding_outcome"] == "repaired_once"


@pytest.mark.asyncio
async def test_grounding_guard_routes_cited_but_unanswered_question_to_engineer(monkeypatch, grounding):
    middleware, _source, citation, _artifact = grounding
    proposed_partial = f"The excerpt does not confirm the requested product version. {citation}"

    class Reviewer:
        async def ainvoke(self, _messages, *, config):
            return AIMessage(
                content=json.dumps(
                    {
                        "draft_grounded": False,
                        "corrected_answer_grounded": True,
                        "task_answered": False,
                        "corrected_answer": proposed_partial,
                        "reason": "The exact version requested is still unknown.",
                    }
                )
            )

    monkeypatch.setattr("deerflow.models.create_chat_model", lambda **_kwargs: Reviewer())
    response = await middleware().aafter_model(
        _state(grounding, "The requested version is supported."),
        SimpleNamespace(context={"app_config": object()}),
    )

    _assert_answer_review_request(response, middleware(), outcome="awaiting_engineer_review")
    call = response["messages"][0].tool_calls[0]
    assert "requested product version" in call["args"]["review_reason"]
    assert proposed_partial in call["args"]["review_reason"]


@pytest.mark.asyncio
async def test_grounding_guard_lets_reviewer_remove_invalid_citation(monkeypatch, grounding):
    middleware, _source, citation, _artifact = grounding
    invalid_citation = citation.replace(grounding[1].id, "f" * 32)
    draft = f"Use `SSLClientAuth required`. {citation} Also disable SSLv2. {invalid_citation}"
    repaired = f"Use `SSLClientAuth required`. {citation}"

    class Reviewer:
        async def ainvoke(self, _messages, *, config):
            return AIMessage(
                content=json.dumps(
                    {
                        "draft_grounded": False,
                        "corrected_answer_grounded": True,
                        "task_answered": True,
                        "corrected_answer": repaired,
                        "reason": "removed unsupported claim and invalid citation",
                    }
                )
            )

    monkeypatch.setattr("deerflow.models.create_chat_model", lambda **_kwargs: Reviewer())
    response = await middleware().aafter_model(_state(grounding, draft), SimpleNamespace(context={"app_config": object()}))

    assert response["messages"][0].content == repaired
    assert response["messages"][0].additional_kwargs["deerflow_grounding_outcome"] == "repaired_once"


@pytest.mark.asyncio
async def test_grounding_guard_rejects_reviewer_citation_not_in_retrieved_sources(monkeypatch, grounding):
    middleware, _source, _citation, _artifact = grounding
    invented_citation = "[citation:invented.md](#knowledge-source-" + "f" * 32 + ")"

    class Reviewer:
        async def ainvoke(self, _messages, *, config):
            return AIMessage(
                content=json.dumps(
                    {
                        "draft_grounded": False,
                        "corrected_answer_grounded": True,
                        "task_answered": True,
                        "corrected_answer": f"Use `SSLClientAuth required`. {invented_citation}",
                        "reason": "this citation is not in the supplied evidence",
                    }
                )
            )

    monkeypatch.setattr("deerflow.models.create_chat_model", lambda **_kwargs: Reviewer())
    response = await middleware().aafter_model(
        _state(grounding, "Use `SSLClientAuth required`."),
        SimpleNamespace(context={"app_config": object()}),
    )

    _assert_answer_review_request(response, middleware(), outcome="review_invalid_citation")


@pytest.mark.asyncio
async def test_grounding_guard_skips_turns_without_knowledge_search(grounding):
    middleware, *_ = grounding
    response = await middleware().aafter_model(_state(grounding, "A general answer", include_evidence=False), SimpleNamespace(context={}))

    assert response is None


@pytest.mark.asyncio
async def test_empty_retrieval_is_escalated_to_engineer_instead_of_refused(grounding):
    middleware_type, *_ = grounding
    middleware = middleware_type()
    state = {
        "messages": [
            HumanMessage(content="How do I configure this unsupported product?"),
            ToolMessage(
                name="knowledge_search",
                tool_call_id="search-empty",
                content="No relevant content found.",
                artifact={"knowledge_sources_version": 1, "knowledge_sources": []},
            ),
            AIMessage(content="This product requires setting FEATURE_X=true."),
        ]
    }

    response = await middleware.aafter_model(state, SimpleNamespace(context={}))

    _assert_answer_review_request(response, middleware, outcome="no_retrieved_sources")
    assert response["messages"][0].tool_calls[0]["args"]["evidence"] == "[]"


def test_rejected_engineer_review_is_not_returned_as_verified(grounding):
    middleware_type, *_ = grounding
    middleware = middleware_type()
    response = middleware._finish_engineer_review(
        AIMessage(content="The model's unchecked follow-up."),
        ToolMessage(
            name=middleware.answer_review_tool_name,
            tool_call_id="review-rejected",
            content="The tool was not executed. The user rejected the operation.",
            status="error",
        ),
    )

    assert "尚未批准" in response["messages"][0].content
    assert response["messages"][0].additional_kwargs["deerflow_grounding_outcome"] == "engineer_review_not_approved"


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
                        "task_answered": True,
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
                        "task_answered": True,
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
                        "task_answered": True,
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
                        "task_answered": False,
                        "corrected_answer": f"This will definitely fix it. {citation}",
                        "reason": "repair remains unsupported",
                    }
                )
            )

    monkeypatch.setattr("deerflow.models.create_chat_model", lambda **_kwargs: Reviewer())
    response = await middleware().aafter_model(_state(grounding, draft), SimpleNamespace(context={"app_config": object()}))

    _assert_answer_review_request(response, middleware(), outcome="awaiting_engineer_review")


@pytest.mark.asyncio
async def test_grounding_guard_fails_closed_when_reviewer_errors(monkeypatch, grounding):
    middleware, _source, citation, _artifact = grounding
    answer = f"Use `SSLClientAuth required`. {citation}"

    class Reviewer:
        async def ainvoke(self, _messages, *, config):
            raise RuntimeError("provider failure")

    monkeypatch.setattr("deerflow.models.create_chat_model", lambda **_kwargs: Reviewer())
    response = await middleware().aafter_model(_state(grounding, answer), SimpleNamespace(context={"app_config": object()}))

    _assert_answer_review_request(response, middleware(), outcome="review_service_failed")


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

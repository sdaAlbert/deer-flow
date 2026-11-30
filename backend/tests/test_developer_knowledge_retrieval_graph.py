"""Behavior tests for the developer-knowledge bounded retrieval graph."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

from deerflow.knowledge import KnowledgeSource, RetrievalHit, RetrievalResult

pytestmark = pytest.mark.bundled_extension


@pytest.fixture
def retrieval_graph(monkeypatch):
    root = Path(__file__).resolve().parents[2]
    monkeypatch.syspath_prepend(str(root / "examples/deerflow-extension-developer-knowledge"))
    for name in tuple(sys.modules):
        if name == "deerflow_extension_developer_knowledge" or name.startswith("deerflow_extension_developer_knowledge."):
            sys.modules.pop(name)
    from deerflow_extension_developer_knowledge.retrieval_graph import build_bounded_retrieval_graph

    return build_bounded_retrieval_graph


def _result(title: str, content: str) -> RetrievalResult:
    source = KnowledgeSource(provider="test", title=title, excerpt=content)
    return RetrievalResult(hits=[RetrievalHit(content=content, source=source, score=0.9)])


@pytest.mark.asyncio
async def test_snake_case_log_and_schema_tokens_do_not_force_exact_anchor_retry(retrieval_graph):
    calls: list[str] = []
    result = _result("troubleshooting.md", "The diagnostic log reports a configuration failure.")

    async def search(query: str) -> RetrievalResult:
        calls.append(query)
        return result

    graph = retrieval_graph(search)
    state = await graph.ainvoke({"query": "Why did J2_EC_CONFIG_FAILED occur in EXECUTION_TRACES?", "attempts": 0})

    assert len(calls) == 1
    assert state["evidence_available"] is True
    assert state["result"].hits == result.hits


@pytest.mark.asyncio
async def test_cve_identifier_still_gets_one_targeted_retry(retrieval_graph):
    calls: list[str] = []
    first = _result("general-security.md", "A generic security bulletin.")
    second = _result("cve.md", "Details for CVE-2024-12345 are listed here.")

    async def search(query: str) -> RetrievalResult:
        calls.append(query)
        return first if len(calls) == 1 else second

    graph = retrieval_graph(search)
    state = await graph.ainvoke({"query": "Explain CVE-2024-12345", "attempts": 0})

    assert len(calls) == 2
    assert "cve-2024-12345" in calls[1].casefold()
    assert state["evidence_available"] is True
    assert state["result"].hits == second.hits

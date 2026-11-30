"""Offline behavior tests for the local developer knowledge extension."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

pytestmark = pytest.mark.bundled_extension


@pytest.fixture
def extension_package(monkeypatch):
    root = Path(__file__).resolve().parents[2]
    monkeypatch.syspath_prepend(str(root / "examples/deerflow-extension-developer-knowledge"))
    for name in tuple(sys.modules):
        if name == "deerflow_extension_developer_knowledge" or name.startswith("deerflow_extension_developer_knowledge."):
            sys.modules.pop(name)
    from deerflow_extension_developer_knowledge.provider import LocalDeveloperKnowledgeProvider

    return LocalDeveloperKnowledgeProvider


@pytest.mark.asyncio
async def test_search_returns_ranked_repository_evidence(extension_package, tmp_path):
    (tmp_path / "backend").mkdir()
    (tmp_path / "docs").mkdir()
    (tmp_path / "backend" / "AGENTS.md").write_text("# Thread state\n\nThreadState stores LangGraph checkpoint state and the current message list.", encoding="utf-8")
    (tmp_path / "docs" / "architecture.md").write_text("# Architecture\n\nThe frontend uses Next.js and React.", encoding="utf-8")

    provider = extension_package(tmp_path, chunk_size=240, chunk_overlap=20)

    result = await provider.search("Where is ThreadState checkpoint state stored?")

    assert result.hits
    assert result.hits[0].source is not None
    assert result.hits[0].source.title == "backend/AGENTS.md"
    assert "ThreadState stores LangGraph checkpoint state" in result.hits[0].content
    assert result.hits[0].score is not None and result.hits[0].score > 0


@pytest.mark.asyncio
async def test_search_returns_no_evidence_for_unmatched_query(extension_package, tmp_path):
    (tmp_path / "README.md").write_text("The DeerFlow gateway runs the lead agent.", encoding="utf-8")
    provider = extension_package(tmp_path)

    result = await provider.search("How does the fictional moonstone reactor work?")

    assert result.hits == []


@pytest.mark.asyncio
async def test_search_matches_chinese_queries_to_technical_identifiers(extension_package, tmp_path):
    (tmp_path / "backend").mkdir()
    (tmp_path / "backend" / "runtime.md").write_text("LangGraph checkpoint 状态由 checkpointer 持久化保存。", encoding="utf-8")
    provider = extension_package(tmp_path)

    result = await provider.search("LangGraph checkpoint 状态如何持久化")

    assert result.hits
    assert result.hits[0].source is not None
    assert result.hits[0].source.title == "backend/runtime.md"


@pytest.mark.asyncio
async def test_search_does_not_index_generated_or_dependency_directories(extension_package, tmp_path):
    (tmp_path / "docs").mkdir()
    (tmp_path / "docs" / "guide.md").write_text("The public guide describes the runtime.", encoding="utf-8")
    for excluded in (".git", ".venv", "node_modules", "outputs"):
        directory = tmp_path / excluded
        directory.mkdir()
        (directory / "private.md").write_text("secretblueprint cobaltengine", encoding="utf-8")
    provider = extension_package(tmp_path)

    result = await provider.search("secretblueprint cobaltengine")

    assert result.hits == []


@pytest.mark.asyncio
async def test_search_does_not_index_local_runtime_configuration(extension_package, tmp_path):
    (tmp_path / "config.yaml").write_text("api_key: local-secret-marker", encoding="utf-8")
    (tmp_path / "extensions_config.json").write_text('{"secret": "local-secret-marker"}', encoding="utf-8")
    (tmp_path / "credentials.yaml").write_text("password: local-secret-marker", encoding="utf-8")
    provider = extension_package(tmp_path)

    result = await provider.search("local-secret-marker")

    assert result.hits == []


def test_reciprocal_rank_fusion_votes_once_per_source_document(extension_package):
    from deerflow_extension_developer_knowledge.retrieval_fusion import reciprocal_rank_fusion

    from deerflow.knowledge import KnowledgeSource, RetrievalHit, RetrievalResult

    def hit(title, excerpt, score):
        source = KnowledgeSource(provider="test", title=title, excerpt=excerpt)
        return RetrievalHit(content=excerpt, source=source, score=score)

    lexical = RetrievalResult(
        hits=[
            hit("docs/a.md", "BM25 excerpt from A", 8.0),
            hit("docs/a.md", "Duplicate chunk from A", 7.0),
            hit("docs/b.md", "BM25 excerpt from B", 6.0),
        ]
    )
    dense = RetrievalResult(
        hits=[
            hit("docs/b.md", "Dense excerpt from B", 0.9),
            hit("docs/a.md", "Dense excerpt from A", 0.8),
        ]
    )

    fused = reciprocal_rank_fusion([lexical, dense], top_k=2)

    assert [item.source.title for item in fused.hits] == ["docs/a.md", "docs/b.md"]
    assert fused.hits[0].content == "BM25 excerpt from A"
    assert fused.hits[0].score == pytest.approx(1 / 61 + 1 / 62)


def test_reciprocal_rank_fusion_selects_the_best_sibling_passage_for_query(extension_package):
    from deerflow_extension_developer_knowledge.retrieval_fusion import reciprocal_rank_fusion

    from deerflow.knowledge import KnowledgeSource, RetrievalHit, RetrievalResult

    def hit(provider, title, excerpt, score):
        source = KnowledgeSource(provider=provider, title=title, excerpt=excerpt)
        return RetrievalHit(content=excerpt, source=source, score=score)

    lexical = RetrievalResult(
        hits=[
            hit("bm25", "ihs-ssl.txt", "General SSL configuration overview.", 9.0),
            hit("bm25", "ihs-ssl.txt", "For IHS v7 set SSLClientAuth required in httpd.conf.", 4.0),
            hit("bm25", "other.txt", "Unrelated setup.", 3.0),
        ]
    )
    dense = RetrievalResult(
        hits=[
            hit("dense", "other.txt", "Unrelated setup.", 0.9),
            hit("dense", "ihs-ssl.txt", "Enable SSLClientAuth required for IHS version 7.", 0.8),
        ]
    )

    fused = reciprocal_rank_fusion(
        [lexical, dense],
        top_k=2,
        query="How do I configure SSLClientAuth for IBM HTTP Server v7?",
    )

    assert [item.source.title for item in fused.hits] == ["ihs-ssl.txt", "other.txt"]
    assert "General SSL configuration overview." in fused.hits[0].content
    assert "SSLClientAuth required" in fused.hits[0].content
    assert fused.hits[0].source.excerpt == fused.hits[0].content
    assert fused.hits[0].score == pytest.approx(1 / 61 + 1 / 62)


def test_reciprocal_rank_fusion_prefers_answer_procedure_over_matching_log_excerpt(extension_package):
    from deerflow_extension_developer_knowledge.retrieval_fusion import reciprocal_rank_fusion

    from deerflow.knowledge import KnowledgeSource, RetrievalHit, RetrievalResult

    def hit(excerpt, score):
        source = KnowledgeSource(provider="test", title="ihs-ssl.txt", excerpt=excerpt)
        return RetrievalHit(content=excerpt, source=source, score=score)

    candidates = RetrievalResult(
        hits=[
            hit("IBM HTTP Server SSL setup overview.", 3.0),
            hit("HTTP Server v7 SSLClientAuth required error configuration failure.", 2.0),
            hit("RESOLVING THE PROBLEM: Set SSLClientAuth to required in httpd.conf.", 1.0),
        ]
    )

    fused = reciprocal_rank_fusion(
        [candidates],
        top_k=1,
        query="How do I configure SSLClientAuth for IBM HTTP Server v7?",
    )

    assert "RESOLVING THE PROBLEM" in fused.hits[0].content


def test_reciprocal_rank_fusion_rejects_invalid_limits(extension_package):
    from deerflow_extension_developer_knowledge.retrieval_fusion import reciprocal_rank_fusion

    with pytest.raises(ValueError, match="top_k"):
        reciprocal_rank_fusion([], top_k=0)
    with pytest.raises(ValueError, match="rrf_k"):
        reciprocal_rank_fusion([], top_k=1, rrf_k=0)


def test_retrieval_observation_records_query_and_ranked_sources(extension_package, monkeypatch):
    from types import SimpleNamespace

    from deerflow_extension_developer_knowledge.observability import finish_retrieval_observation, retrieval_observation

    from deerflow.knowledge import KnowledgeSource, RetrievalHit, RetrievalResult

    class Observation:
        def __init__(self, **kwargs):
            self.started = kwargs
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

    monkeypatch.setattr("deerflow.config.get_enabled_tracing_providers", lambda: ["langfuse"])
    monkeypatch.setitem(sys.modules, "langfuse", SimpleNamespace(get_client=lambda: Client()))
    observation = Observation()
    source = KnowledgeSource(provider="test", title="docs/setup.md", excerpt="Supported fact.")
    result = RetrievalResult(hits=[RetrievalHit(content="Supported fact.", source=source, score=0.84)])

    with retrieval_observation("How does setup work?", backend="bge_m3_qdrant", mode="single_pass", top_k=5) as span:
        finish_retrieval_observation(span, result, attempts=1)

    assert observation.started["as_type"] == "retriever"
    assert observation.started["input"] == {"query": "How does setup work?"}
    assert observation.updates[0]["output"]["sources"][0]["title"] == "docs/setup.md"
    assert observation.updates[0]["metadata"]["attempts"] == 1


def test_reranker_observation_records_ranked_sources_without_passage_text(extension_package):
    from deerflow_extension_developer_knowledge.observability import finish_reranker_observation

    from deerflow.knowledge import KnowledgeSource, RetrievalHit, RetrievalResult

    class Observation:
        def __init__(self):
            self.updates = []

        def update(self, **kwargs):
            self.updates.append(kwargs)

    observation = Observation()
    source = KnowledgeSource(provider="test", title="docs/setup.md", excerpt="private passage text")
    result = RetrievalResult(hits=[RetrievalHit(content="private passage text", source=source, score=0.91)])

    finish_reranker_observation(observation, result)

    output = observation.updates[0]["output"]
    assert output["ranked_sources"][0]["title"] == "docs/setup.md"
    assert output["ranked_sources"][0]["score"] == 0.91
    assert "private passage text" not in str(output)


def test_install_registers_a_read_only_provider(extension_package, tmp_path):
    from deerflow_extension_developer_knowledge import install

    class Registry:
        def __init__(self):
            self.providers = []
            self.plugins = []

        def knowledge_provider(self, name, provider):
            self.providers.append((name, provider))
            return True

        def plugin(self, contribution):
            self.plugins.append(contribution)
            return True

    (tmp_path / "README.md").write_text("A small local corpus.", encoding="utf-8")
    registry = Registry()

    install(registry, {"corpus_path": str(tmp_path)})

    assert len(registry.providers) == 1
    name, provider = registry.providers[0]
    assert name == "deerflow-developer-knowledge"
    assert provider.capabilities.supports("search")
    assert not provider.capabilities.supports("dataset_filter")
    assert len(registry.plugins) == 1
    assert registry.plugins[0].tools[0].name == "prepare_customer_reply"


def test_install_registers_grounding_middleware_only_when_enabled(extension_package, tmp_path):
    from deerflow_extension_developer_knowledge import install

    class Registry:
        def __init__(self):
            self.providers = []
            self.contributors = []

        def knowledge_provider(self, name, provider):
            self.providers.append((name, provider))
            return True

        def middlewares(self, contributor):
            self.contributors.append(contributor)

        def plugin(self, _contribution):
            return True

    (tmp_path / "README.md").write_text("A small local corpus.", encoding="utf-8")
    registry = Registry()
    install(registry, {"corpus_path": str(tmp_path), "grounding_guard_enabled": True})

    assert len(registry.contributors) == 1


def test_customer_reply_tool_is_registered_by_the_extension(extension_package, tmp_path):
    from deerflow_extension_developer_knowledge import install

    from deerflow.extensions.plugin_tools import build_plugin_tools, plugin_tool_name
    from deerflow.extensions.registry import ExtensionRegistry as HostRegistry

    (tmp_path / "README.md").write_text("A small local corpus.", encoding="utf-8")
    registry = HostRegistry()
    with registry.attributed_to("test:developer-knowledge"):
        install(registry, {"corpus_path": str(tmp_path)})

    loaded = registry.build()
    tools = {tool.name: tool for tool in build_plugin_tools(loaded)}
    tool = tools[plugin_tool_name("deerflow.developer_knowledge", "prepare_customer_reply")]
    assert tool.name == plugin_tool_name("deerflow.developer_knowledge", "prepare_customer_reply")
    assert "approval" in tool.description.lower()
    answer_review = tools[plugin_tool_name("deerflow.developer_knowledge", "request_answer_review")]
    assert "approval card" in answer_review.description.lower()


@pytest.mark.asyncio
async def test_customer_reply_approval_pauses_then_resumes_with_edited_draft(extension_package, tmp_path):
    """The host approval middleware must checkpoint the draft before it becomes customer-ready."""
    from deerflow_extension_developer_knowledge import install
    from langchain.agents import create_agent
    from langchain_core.language_models.fake_chat_models import GenericFakeChatModel
    from langchain_core.messages import AIMessage, HumanMessage
    from langgraph.checkpoint.memory import InMemorySaver
    from langgraph.types import Command

    from deerflow.approvals.middleware import ToolApprovalMiddleware
    from deerflow.config.app_config import AppConfig
    from deerflow.config.hitl_approval_config import HitlApprovalConfig
    from deerflow.extensions.plugin_tools import build_plugin_tools
    from deerflow.extensions.registry import ExtensionRegistry as HostRegistry

    class ScriptedModel(GenericFakeChatModel):
        def bind_tools(self, tools, **kwargs):
            return self

    (tmp_path / "README.md").write_text("A small local corpus.", encoding="utf-8")
    registry = HostRegistry()
    with registry.attributed_to("test:developer-knowledge"):
        install(registry, {"corpus_path": str(tmp_path)})
    tool = next(tool for tool in build_plugin_tools(registry.build()) if tool.name.endswith("prepare_customer_reply_be21c8921077"))
    call = {
        "name": tool.name,
        "id": "review-draft-1",
        "args": {"issue_summary": "Gateway reports a recursion limit", "draft": "Please retry."},
    }
    policy = HitlApprovalConfig(enabled=True, default_mode="ask", allowed_modes=["ask"], review_unknown_tools=True)
    config = {"configurable": {"thread_id": "support-thread-1"}}
    graph = create_agent(
        model=ScriptedModel(messages=iter([AIMessage(content="", tool_calls=[call]), AIMessage(content="Approved draft is ready.")])),
        tools=[tool],
        middleware=[ToolApprovalMiddleware(policy, app_config=AppConfig(sandbox={"use": "deerflow.sandbox.local:LocalSandboxProvider"}, hitl_approval=policy))],
        checkpointer=InMemorySaver(),
    )

    paused = await graph.ainvoke(
        {"messages": [HumanMessage("Prepare a customer response.")]},
        config,
        context={"user_id": "support-engineer", "thread_id": "support-thread-1"},
    )
    assert "__interrupt__" in paused
    action = paused["__interrupt__"][0].value["actions"][0]
    assert action["args"]["draft"] == "Please retry."

    resumed = await graph.ainvoke(
        Command(
            resume={
                "responses": [
                    {
                        "request_id": action["request_id"],
                        "tool_call_id": action["tool_call_id"],
                        "option_id": "edit",
                        "args": {"issue_summary": "Gateway reports a recursion limit", "draft": "Please increase recursion_limit to 64 and retry."},
                    }
                ]
            }
        ),
        config,
        context={"user_id": "support-engineer", "thread_id": "support-thread-1"},
    )

    result = resumed["messages"][-2]
    assert result.name == tool.name
    assert result.artifact == {
        "status": "approved_for_customer",
        "issue_summary": "Gateway reports a recursion limit",
        "reply": "Please increase recursion_limit to 64 and retry.",
    }
    assert "Please increase recursion_limit to 64 and retry." in result.content


@pytest.mark.asyncio
async def test_rejected_customer_reply_never_returns_approved_artifact(extension_package, tmp_path):
    from deerflow_extension_developer_knowledge import install
    from langchain.agents import create_agent
    from langchain_core.language_models.fake_chat_models import GenericFakeChatModel
    from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
    from langgraph.checkpoint.memory import InMemorySaver
    from langgraph.types import Command

    from deerflow.approvals.middleware import ToolApprovalMiddleware
    from deerflow.config.app_config import AppConfig
    from deerflow.config.hitl_approval_config import HitlApprovalConfig
    from deerflow.extensions.plugin_tools import build_plugin_tools
    from deerflow.extensions.registry import ExtensionRegistry as HostRegistry

    class ScriptedModel(GenericFakeChatModel):
        def bind_tools(self, tools, **kwargs):
            return self

    (tmp_path / "README.md").write_text("A small local corpus.", encoding="utf-8")
    registry = HostRegistry()
    with registry.attributed_to("test:developer-knowledge"):
        install(registry, {"corpus_path": str(tmp_path)})
    tool = next(tool for tool in build_plugin_tools(registry.build()) if tool.name.endswith("prepare_customer_reply_be21c8921077"))
    call = {
        "name": tool.name,
        "id": "review-draft-reject",
        "args": {"issue_summary": "A support issue", "draft": "Unapproved reply."},
    }
    policy = HitlApprovalConfig(enabled=True, default_mode="ask", allowed_modes=["ask"], review_unknown_tools=True)
    config = {"configurable": {"thread_id": "support-thread-reject"}}
    graph = create_agent(
        model=ScriptedModel(messages=iter([AIMessage(content="", tool_calls=[call]), AIMessage(content="The draft was not approved.")])),
        tools=[tool],
        middleware=[ToolApprovalMiddleware(policy, app_config=AppConfig(sandbox={"use": "deerflow.sandbox.local:LocalSandboxProvider"}, hitl_approval=policy))],
        checkpointer=InMemorySaver(),
    )

    paused = await graph.ainvoke(
        {"messages": [HumanMessage("Prepare a customer response.")]},
        config,
        context={"user_id": "support-engineer", "thread_id": "support-thread-reject"},
    )
    action = paused["__interrupt__"][0].value["actions"][0]
    resumed = await graph.ainvoke(
        Command(
            resume={
                "responses": [
                    {
                        "request_id": action["request_id"],
                        "tool_call_id": action["tool_call_id"],
                        "option_id": "reject",
                        "value": "Needs more evidence.",
                    }
                ]
            }
        ),
        config,
        context={"user_id": "support-engineer", "thread_id": "support-thread-reject"},
    )

    tool_results = [message for message in resumed["messages"] if isinstance(message, ToolMessage) and message.name == tool.name]
    assert len(tool_results) == 1
    assert tool_results[0].status == "error"
    assert tool_results[0].artifact is None
    assert "not executed" in tool_results[0].content


@pytest.mark.parametrize(
    "config",
    [
        {"minimum_similarity_score": True},
        {"minimum_similarity_score": 0.5},
        {"retrieval_backend": "llamaindex", "minimum_similarity_score": 1.1},
        {"retrieval_backend": "hybrid_rrf", "minimum_similarity_score": 0.5},
    ],
)
def test_install_rejects_invalid_similarity_threshold(extension_package, tmp_path, config):
    from deerflow_extension_developer_knowledge import install

    class Registry:
        def knowledge_provider(self, _name, _provider):
            raise AssertionError("invalid config must fail before provider registration")

    (tmp_path / "README.md").write_text("A small local corpus.", encoding="utf-8")
    with pytest.raises(ValueError, match="minimum_similarity_score"):
        install(Registry(), {"corpus_path": str(tmp_path), **config})


@pytest.mark.parametrize("config", [{}, {"corpus_path": "missing"}, {"corpus_path": ".", "unknown": True}])
def test_install_rejects_missing_or_invalid_corpus_config(extension_package, tmp_path, config):
    from deerflow_extension_developer_knowledge import install

    class Registry:
        def knowledge_provider(self, _name, _provider):
            raise AssertionError("invalid configuration must fail before provider registration")

    if config.get("corpus_path") == ".":
        config = {**config, "corpus_path": str(tmp_path)}

    with pytest.raises((FileNotFoundError, NotADirectoryError, ValueError)):
        install(Registry(), config)


@pytest.mark.asyncio
async def test_bounded_retrieval_graph_returns_first_citable_result(extension_package):
    from deerflow_extension_developer_knowledge.retrieval_graph import build_bounded_retrieval_graph

    from deerflow.knowledge import KnowledgeSource, RetrievalHit, RetrievalResult

    calls = []
    evidence = RetrievalResult(
        hits=[
            RetrievalHit(
                content="ThreadState is stored in the LangGraph checkpoint.",
                source=KnowledgeSource(
                    provider="test",
                    title="docs/runtime.md",
                    excerpt="ThreadState is stored in the LangGraph checkpoint.",
                ),
            )
        ]
    )

    async def search(query):
        calls.append(query)
        return evidence

    graph = build_bounded_retrieval_graph(search)

    result = await graph.ainvoke({"query": "Where is ThreadState stored?", "attempts": 0})

    assert result["result"] == evidence
    assert calls == ["Where is ThreadState stored?"]
    assert result["attempts"] == 1


@pytest.mark.asyncio
async def test_bounded_retrieval_graph_rewrites_and_retries_once(extension_package):
    from deerflow_extension_developer_knowledge.retrieval_graph import build_bounded_retrieval_graph

    from deerflow.knowledge import KnowledgeSource, RetrievalHit, RetrievalResult

    calls = []
    evidence = RetrievalResult(
        hits=[
            RetrievalHit(
                content="ThreadState is stored in the LangGraph checkpoint.",
                source=KnowledgeSource(
                    provider="test",
                    title="docs/runtime.md",
                    excerpt="ThreadState is stored in the LangGraph checkpoint.",
                ),
            )
        ]
    )

    async def search(query):
        calls.append(query)
        return RetrievalResult() if len(calls) == 1 else evidence

    graph = build_bounded_retrieval_graph(search)

    result = await graph.ainvoke({"query": "Could you please tell me where ThreadState is stored?", "attempts": 0})

    assert result["result"] == evidence
    assert calls == ["Could you please tell me where ThreadState is stored?", "threadstate stored"]
    assert result["attempts"] == 2


@pytest.mark.asyncio
async def test_bounded_retrieval_graph_stops_after_one_empty_retry(extension_package):
    from deerflow_extension_developer_knowledge.retrieval_graph import build_bounded_retrieval_graph

    from deerflow.knowledge import RetrievalResult

    calls = []

    async def search(query):
        calls.append(query)
        return RetrievalResult()

    graph = build_bounded_retrieval_graph(search)

    result = await graph.ainvoke({"query": "Please explain the missing tool", "attempts": 0})

    assert result["result"].hits == []
    assert calls == ["Please explain the missing tool", "explain missing tool"]
    assert result["attempts"] == 2


@pytest.mark.asyncio
async def test_bounded_retrieval_graph_does_not_retry_an_unchanged_query(extension_package):
    from deerflow_extension_developer_knowledge.retrieval_graph import build_bounded_retrieval_graph

    from deerflow.knowledge import RetrievalResult

    calls = []

    async def search(query):
        calls.append(query)
        return RetrievalResult()

    graph = build_bounded_retrieval_graph(search)

    await graph.ainvoke({"query": "checkpoint storage", "attempts": 0})

    assert calls == ["checkpoint storage"]


@pytest.mark.asyncio
async def test_similarity_gate_retries_citable_but_low_scoring_evidence(extension_package):
    from deerflow_extension_developer_knowledge.retrieval_graph import build_bounded_retrieval_graph

    from deerflow.knowledge import KnowledgeSource, RetrievalHit, RetrievalResult

    calls = []
    low = RetrievalResult(hits=[RetrievalHit(content="Weak match.", score=0.42, source=KnowledgeSource(provider="test", title="weak.md", excerpt="Weak match."))])
    strong = RetrievalResult(hits=[RetrievalHit(content="Strong match.", score=0.84, source=KnowledgeSource(provider="test", title="strong.md", excerpt="Strong match."))])

    async def search(query):
        calls.append(query)
        return low if len(calls) == 1 else strong

    graph = build_bounded_retrieval_graph(search, minimum_similarity_score=0.7)
    result = await graph.ainvoke({"query": "Please explain the checkpoint storage", "attempts": 0})

    assert result["result"] == strong
    assert calls == ["Please explain the checkpoint storage", "explain checkpoint storage"]
    assert result["attempts"] == 2


@pytest.mark.asyncio
async def test_reranker_orders_candidates_and_keeps_citations(extension_package):
    from deerflow_extension_developer_knowledge.reranker import LocalCrossEncoderReranker

    from deerflow.knowledge import KnowledgeSource, RetrievalHit, RetrievalResult

    result = RetrievalResult(
        hits=[
            RetrievalHit(content="low", source=KnowledgeSource(provider="test", title="low.md", excerpt="low")),
            RetrievalHit(content="high", source=KnowledgeSource(provider="test", title="high.md", excerpt="high")),
            RetrievalHit(content="medium", source=KnowledgeSource(provider="test", title="medium.md", excerpt="medium")),
        ]
    )
    seen = []

    def score(pairs):
        seen.extend(pairs)
        return [-2.0, 3.0, 0.5]

    reranker = LocalCrossEncoderReranker(scorer=score)
    reranked = await reranker.rerank("query", result, top_k=2)

    assert [hit.source.title for hit in reranked.hits] == ["high.md", "medium.md"]
    assert reranked.hits[0].score == pytest.approx(0.9526, abs=1e-4)
    assert seen == [("query", "low"), ("query", "high"), ("query", "medium")]


def test_reranker_fusion_preserves_rrf_head_and_promotes_cross_encoder_tail(extension_package):
    from deerflow_extension_developer_knowledge.retrieval_fusion import rerank_with_rrf_guardrail

    from deerflow.knowledge import KnowledgeSource, RetrievalHit, RetrievalResult

    def hit(index):
        name = f"doc-{index}.md"
        return RetrievalHit(
            content=f"evidence {index}",
            score=1.0 / index,
            source=KnowledgeSource(provider="test", title=name, excerpt=f"evidence {index}"),
        )

    original = RetrievalResult(hits=[hit(index) for index in range(1, 11)])
    cross_encoder_order = RetrievalResult(hits=[hit(index) for index in (10, 9, 8, 7, 6, 5, 4, 3, 2, 1)])

    fused = rerank_with_rrf_guardrail(
        original,
        cross_encoder_order,
        top_k=10,
        preserve_top_k=5,
        reranker_weight=1.0,
    )

    titles = [item.source.title for item in fused.hits]
    assert titles[:5] == [f"doc-{index}.md" for index in range(1, 6)]
    assert set(titles[5:8]) == {"doc-8.md", "doc-9.md", "doc-10.md"}
    assert len(titles) == 10


def test_reranker_fusion_validates_weight_and_preserved_prefix(extension_package):
    from deerflow_extension_developer_knowledge.retrieval_fusion import rerank_with_rrf_guardrail

    from deerflow.knowledge import RetrievalResult

    with pytest.raises(ValueError, match="reranker_weight"):
        rerank_with_rrf_guardrail(RetrievalResult(), RetrievalResult(), top_k=10, preserve_top_k=5, reranker_weight=-0.1)

    with pytest.raises(ValueError, match="preserve_top_k"):
        rerank_with_rrf_guardrail(RetrievalResult(), RetrievalResult(), top_k=5, preserve_top_k=5, reranker_weight=0.25)


@pytest.mark.asyncio
async def test_reranker_threshold_retries_once_then_fails_closed(extension_package):
    from deerflow_extension_developer_knowledge.retrieval_graph import build_bounded_retrieval_graph

    from deerflow.knowledge import KnowledgeSource, RetrievalHit, RetrievalResult

    calls = []
    weak = RetrievalResult(hits=[RetrievalHit(content="Weak excerpt", score=0.2, source=KnowledgeSource(provider="test", title="weak.md", excerpt="Weak excerpt"))])

    async def search(query):
        calls.append(query)
        return weak

    graph = build_bounded_retrieval_graph(search, minimum_reranker_score=0.7)
    state = await graph.ainvoke({"query": "Please explain retrieval ranking", "attempts": 0})

    assert calls == ["Please explain retrieval ranking", "explain retrieval ranking"]
    assert state["attempts"] == 2
    assert state["evidence_status"] == "insufficient"
    assert state["retry_reason"] == "below_reranker_score_threshold"
    assert state["result"].hits == []


def test_install_validates_reranker_scope_and_threshold(extension_package, tmp_path):
    from deerflow_extension_developer_knowledge import install

    (tmp_path / "README.md").write_text("A small local corpus.", encoding="utf-8")

    class Registry:
        def knowledge_provider(self, _name, _provider):
            raise AssertionError("invalid config must fail before provider registration")

    for config in (
        {"reranker_enabled": "true", "retrieval_backend": "hybrid_rrf"},
        {"reranker_enabled": True},
        {"reranker_enabled": True, "retrieval_backend": "hybrid_rrf", "minimum_reranker_score": 1.1},
        {"retrieval_backend": "hybrid_rrf", "minimum_reranker_score": 0.4},
        {"retrieval_backend": "hybrid_rrf", "reranker_enabled": True, "reranker_fusion_weight": 1.1},
        {"retrieval_backend": "hybrid_rrf", "reranker_enabled": True, "max_results": 5, "reranker_preserve_top_k": 5},
    ):
        with pytest.raises(ValueError, match="reranker"):
            install(Registry(), {"corpus_path": str(tmp_path), **config})


@pytest.mark.asyncio
async def test_hybrid_reranks_expanded_rrf_candidate_pool(extension_package, tmp_path, monkeypatch):
    from deerflow_extension_developer_knowledge import hybrid_provider

    from deerflow.knowledge import KnowledgeSource, RetrievalHit, RetrievalResult

    def result(prefix):
        return RetrievalResult(
            hits=[
                RetrievalHit(
                    content=f"{prefix} evidence {index}",
                    source=KnowledgeSource(provider="test", title=f"{prefix}-{index}.md", excerpt=f"{prefix} evidence {index}"),
                    score=1.0 / (index + 1),
                )
                for index in range(50)
            ]
        )

    class Retriever:
        def __init__(self, *_args, **_kwargs):
            pass

        async def search(self, _query):
            return result("dense")

    class LexicalRetriever(Retriever):
        async def search(self, _query):
            return result("lexical")

    class Reranker:
        def __init__(self, **_kwargs):
            self.received = None
            self.model_name = "test-reranker"
            self.device = "cpu"

        async def rerank(self, _query, candidates, *, top_k):
            self.received = (len(candidates.hits), top_k)
            return RetrievalResult(hits=candidates.hits[:top_k])

    monkeypatch.setattr(hybrid_provider, "LocalDeveloperKnowledgeProvider", LexicalRetriever)
    monkeypatch.setattr(hybrid_provider, "LlamaIndexDeveloperKnowledgeProvider", Retriever)
    monkeypatch.setattr(hybrid_provider, "LocalCrossEncoderReranker", Reranker)

    provider = hybrid_provider.HybridDeveloperKnowledgeProvider(
        {
            "corpus_path": str(tmp_path),
            "max_results": 10,
            "hybrid_candidate_count": 50,
            "reranker_enabled": True,
            "reranker_preserve_top_k": 5,
            "reranker_fusion_weight": 0.25,
        }
    )
    output = await provider._search_once("question")

    assert provider.reranker.received == (50, 50)
    assert len(output.hits) == 10


@pytest.mark.asyncio
async def test_single_pass_mode_skips_the_retrieval_graph(extension_package, tmp_path):
    (tmp_path / "README.md").write_text("The DeerFlow gateway runs the lead agent.", encoding="utf-8")
    provider = extension_package(tmp_path, retrieval_mode="single_pass")
    calls = []
    original_search = provider._search_sync

    def count_search(query):
        calls.append(query)
        return original_search(query)

    provider._search_sync = count_search

    await provider.search("Please explain the fictional moonstone reactor")

    assert calls == ["Please explain the fictional moonstone reactor"]


@pytest.mark.asyncio
async def test_uncertain_answer_uses_native_approval_card_and_returns_engineer_edit(extension_package, tmp_path, monkeypatch):
    """An ungrounded answer pauses in DeerFlow HITL, then returns the edited answer verbatim."""
    from deerflow_extension_developer_knowledge import install
    from deerflow_extension_developer_knowledge.grounding import GroundingMiddleware
    from langchain.agents import create_agent
    from langchain_core.language_models.fake_chat_models import GenericFakeChatModel
    from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
    from langgraph.checkpoint.memory import InMemorySaver
    from langgraph.types import Command

    from deerflow.approvals.middleware import ToolApprovalMiddleware
    from deerflow.config.app_config import AppConfig
    from deerflow.config.hitl_approval_config import HitlApprovalConfig
    from deerflow.extensions.plugin_tools import build_plugin_tools, plugin_tool_name
    from deerflow.extensions.registry import ExtensionRegistry as HostRegistry
    from deerflow.knowledge import KnowledgeSource
    from deerflow.knowledge.sources import citation, source_artifact

    class ScriptedModel(GenericFakeChatModel):
        def bind_tools(self, tools, **kwargs):
            return self

    (tmp_path / "README.md").write_text("A small local corpus.", encoding="utf-8")
    registry = HostRegistry()
    with registry.attributed_to("test:developer-knowledge"):
        install(registry, {"corpus_path": str(tmp_path)})
    review_tool_name = plugin_tool_name("deerflow.developer_knowledge", "request_answer_review")
    review_tool = next(tool for tool in build_plugin_tools(registry.build()) if tool.name == review_tool_name)

    source = KnowledgeSource(provider="test", title="docs/setup.md", excerpt="IHS uses SSLClientAuth required for mandatory client certificate authentication.")
    source_citation = citation(source)
    artifact = source_artifact([source])
    draft = f"Set SSLClientAuth required. {source_citation}"

    class Reviewer:
        async def ainvoke(self, _messages, *, config):
            return AIMessage(
                content=json.dumps(
                    {
                        "draft_grounded": False,
                        "corrected_answer_grounded": False,
                        "task_answered": False,
                        "corrected_answer": "",
                        "reason": "The draft does not cover all steps requested by the user.",
                    }
                )
            )

    monkeypatch.setattr("deerflow.models.create_chat_model", lambda **_kwargs: Reviewer())
    policy = HitlApprovalConfig(
        enabled=True,
        default_mode="ask",
        allowed_modes=["ask"],
        review_unknown_tools=True,
        always_ask_tools=[review_tool_name],
    )
    thread_id = "answer-review-thread"
    config = {"configurable": {"thread_id": thread_id}}
    graph = create_agent(
        model=ScriptedModel(messages=iter([AIMessage(content=draft), AIMessage(content="The answer was reviewed.")])),
        tools=[review_tool],
        middleware=[
            ToolApprovalMiddleware(
                policy,
                app_config=AppConfig(sandbox={"use": "deerflow.sandbox.local:LocalSandboxProvider"}, hitl_approval=policy),
            ),
            GroundingMiddleware(),
        ],
        checkpointer=InMemorySaver(),
    )

    paused = await graph.ainvoke(
        {
            "messages": [
                HumanMessage("How do I require client certificates?"),
                ToolMessage(
                    name="knowledge_search",
                    tool_call_id="search-1",
                    content=f"[1] {source_citation}\n{source.excerpt}",
                    artifact=artifact,
                ),
            ]
        },
        config,
        context={"user_id": "support-engineer", "thread_id": thread_id},
    )
    assert "__interrupt__" in paused
    action = paused["__interrupt__"][0].value["actions"][0]
    assert action["tool_name"] == review_tool_name
    assert action["args"]["question"] == "How do I require client certificates?"
    assert "does not cover all steps" in action["args"]["review_reason"]
    assert "docs/setup.md" in action["args"]["evidence"]

    edited_answer = f"Enable SSLClientAuth required and validate the client CA chain. {source_citation}"
    resumed = await graph.ainvoke(
        Command(
            resume={
                "responses": [
                    {
                        "request_id": action["request_id"],
                        "tool_call_id": action["tool_call_id"],
                        "option_id": "edit",
                        "args": {**action["args"], "draft": edited_answer},
                    }
                ]
            }
        ),
        config,
        context={"user_id": "support-engineer", "thread_id": thread_id},
    )

    assert resumed["messages"][-1].content == edited_answer
    assert resumed["messages"][-1].additional_kwargs["deerflow_grounding_outcome"] == "engineer_approved"

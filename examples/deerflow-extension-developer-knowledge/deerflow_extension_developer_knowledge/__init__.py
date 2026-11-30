"""Read-only local search over a configured developer documentation corpus."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from deerflow_extension_api import ExtensionInstall, ExtensionRegistry, ModelTool, PluginContribution, PluginToolResult, ToolContext, extension

from .grounding import GroundingMiddlewareContributor
from .hybrid_provider import HybridDeveloperKnowledgeProvider
from .llamaindex_provider import LlamaIndexDeveloperKnowledgeProvider
from .provider import LocalDeveloperKnowledgeProvider

__all__ = ["install"]


async def _prepare_customer_reply(payload: Mapping[str, Any], _context: ToolContext) -> PluginToolResult:
    """Return the exact customer-facing draft after host approval has resumed."""
    issue_summary = payload.get("issue_summary")
    draft = payload.get("draft")
    if not isinstance(issue_summary, str) or not issue_summary.strip() or not isinstance(draft, str) or not draft.strip():
        raise ValueError("A non-empty issue summary and customer reply draft are required")
    return PluginToolResult(
        content=f"The support engineer approved this exact customer reply. It is ready for the engineer to send:\n\n{draft.strip()}",
        artifact={"status": "approved_for_customer", "issue_summary": issue_summary.strip(), "reply": draft.strip()},
    )


async def _request_answer_review(payload: Mapping[str, Any], _context: ToolContext) -> PluginToolResult:
    """Return the engineer-approved answer after native host approval resumes."""
    question = payload.get("question")
    draft = payload.get("draft")
    review_reason = payload.get("review_reason")
    evidence = payload.get("evidence")
    if not all(isinstance(value, str) and value.strip() for value in (question, draft, review_reason, evidence)):
        raise ValueError("Question, draft, review reason, and evidence packet are required")
    return PluginToolResult(
        content=f"工程师已核验并批准以下回答：\n\n{draft.strip()}",
        artifact={
            "status": "engineer_approved_answer",
            "question": question.strip(),
            "answer": draft.strip(),
            "review_reason": review_reason.strip(),
        },
    )


def _customer_reply_review_plugin() -> PluginContribution:
    return PluginContribution(
        namespace="deerflow.developer_knowledge",
        title="DeerFlow Developer Knowledge",
        description="Evidence-backed repository support and customer reply review.",
        enabled=True,
        tools=(
            ModelTool(
                name="prepare_customer_reply",
                description=(
                    "Submit a source-grounded support reply draft for the support engineer to review. "
                    "The host must require approval for this tool. Approval permits this exact draft to be "
                    "shown as ready for the engineer to send; this tool never sends a message externally."
                ),
                input_schema={
                    "type": "object",
                    "properties": {
                        "issue_summary": {"type": "string", "minLength": 1, "maxLength": 2000},
                        "draft": {"type": "string", "minLength": 1, "maxLength": 12000},
                    },
                    "required": ["issue_summary", "draft"],
                    "additionalProperties": False,
                },
                handler=_prepare_customer_reply,
                group="extensions",
                response_format="content_and_artifact",
            ),
            ModelTool(
                name="request_answer_review",
                description=(
                    "Submit an uncertain technical-support answer for the engineer to review in DeerFlow's native "
                    "tool approval card. The host must require approval for this tool. Include the user's question, "
                    "answer draft, reason for review, and retrieved evidence. The tool never sends an external message."
                ),
                input_schema={
                    "type": "object",
                    "properties": {
                        "question": {"type": "string", "minLength": 1, "maxLength": 4000},
                        "draft": {"type": "string", "minLength": 1, "maxLength": 12000},
                        "review_reason": {"type": "string", "minLength": 1, "maxLength": 2000},
                        "evidence": {"type": "string", "minLength": 1, "maxLength": 24000},
                    },
                    "required": ["question", "draft", "review_reason", "evidence"],
                    "additionalProperties": False,
                },
                handler=_request_answer_review,
                group="extensions",
                response_format="content_and_artifact",
            ),
        ),
    )


@extension(api="0.2.12", name="developer-knowledge")
def install(registry: ExtensionRegistry, config: Mapping[str, Any]) -> None:
    """Register the selected local knowledge retriever."""
    allowed = {
        "retrieval_backend",
        "corpus_path",
        "include_paths",
        "chunk_size",
        "chunk_overlap",
        "max_results",
        "qdrant_url",
        "collection_name",
        "embedding_model",
        "embedding_device",
        "embedding_batch_size",
        "embedding_max_length",
        "embedding_cache_dir",
        "retrieval_mode",
        "hybrid_candidate_count",
        "rrf_k",
        "bm25_chunk_size",
        "bm25_chunk_overlap",
        "minimum_similarity_score",
        "reranker_enabled",
        "reranker_model",
        "reranker_device",
        "reranker_batch_size",
        "reranker_max_length",
        "reranker_fusion_weight",
        "reranker_preserve_top_k",
        "minimum_reranker_score",
        "grounding_guard_enabled",
    }
    unknown = set(config) - allowed
    if unknown:
        raise ValueError(f"Unknown developer knowledge configuration: {', '.join(sorted(unknown))}")
    corpus_path = config.get("corpus_path")
    if not isinstance(corpus_path, str) or not corpus_path.strip():
        raise ValueError("Configure a non-empty corpus_path")
    grounding_guard_enabled = config.get("grounding_guard_enabled", False)
    if type(grounding_guard_enabled) is not bool:
        raise ValueError("grounding_guard_enabled must be a boolean")
    minimum_similarity_score = config.get("minimum_similarity_score")
    if minimum_similarity_score is not None:
        if isinstance(minimum_similarity_score, bool) or not isinstance(minimum_similarity_score, (int, float)) or not 0.0 <= minimum_similarity_score <= 1.0:
            raise ValueError("minimum_similarity_score must be a number between 0 and 1")
        if config.get("retrieval_backend", "bm25") != "llamaindex":
            raise ValueError("minimum_similarity_score is supported only by the llamaindex backend")

    reranker_enabled = config.get("reranker_enabled", False)
    if type(reranker_enabled) is not bool:
        raise ValueError("reranker_enabled must be a boolean")
    minimum_reranker_score = config.get("minimum_reranker_score")
    if minimum_reranker_score is not None:
        if isinstance(minimum_reranker_score, bool) or not isinstance(minimum_reranker_score, (int, float)) or not 0.0 <= minimum_reranker_score <= 1.0:
            raise ValueError("minimum_reranker_score must be a number between 0 and 1")
        if config.get("retrieval_backend", "bm25") != "hybrid_rrf" or not reranker_enabled:
            raise ValueError("minimum_reranker_score requires reranker_enabled with the hybrid_rrf backend")
    if reranker_enabled and config.get("retrieval_backend", "bm25") != "hybrid_rrf":
        raise ValueError("reranker_enabled is supported only by the hybrid_rrf backend")
    if "reranker_fusion_weight" in config:
        weight = config["reranker_fusion_weight"]
        if isinstance(weight, bool) or not isinstance(weight, int | float) or not 0.0 <= weight <= 1.0:
            raise ValueError("reranker_fusion_weight must be a number between 0 and 1")
        if not reranker_enabled:
            raise ValueError("reranker_fusion_weight requires reranker_enabled")
    if "reranker_preserve_top_k" in config:
        preserve_top_k = config["reranker_preserve_top_k"]
        max_results = config.get("max_results", 5)
        if isinstance(preserve_top_k, bool) or not isinstance(preserve_top_k, int) or not 0 <= preserve_top_k < max_results:
            raise ValueError("reranker_preserve_top_k must be a non-negative integer less than max_results")
        if not reranker_enabled:
            raise ValueError("reranker_preserve_top_k requires reranker_enabled")

    backend = config.get("retrieval_backend", "bm25")
    provider_config = {**config, "corpus_path": corpus_path}
    if backend == "bm25":
        provider = LocalDeveloperKnowledgeProvider(
            corpus_path,
            include_paths=config.get("include_paths"),
            chunk_size=config.get("chunk_size", 1000),
            chunk_overlap=config.get("chunk_overlap", 120),
            max_results=config.get("max_results", 5),
            retrieval_mode=config.get("retrieval_mode", "bounded_retry"),
        )
    elif backend == "llamaindex":
        provider = LlamaIndexDeveloperKnowledgeProvider(provider_config)
    elif backend == "hybrid_rrf":
        if minimum_reranker_score is not None:
            provider_config["minimum_reranker_score"] = float(minimum_reranker_score)
        provider = HybridDeveloperKnowledgeProvider(provider_config)
    else:
        raise ValueError("retrieval_backend must be 'bm25', 'llamaindex', or 'hybrid_rrf'")
    if not registry.knowledge_provider("deerflow-developer-knowledge", provider):
        raise RuntimeError("This host does not support knowledge provider registration")
    if not registry.plugin(_customer_reply_review_plugin()):
        raise RuntimeError("This host does not support customer reply review tool registration")
    if grounding_guard_enabled:
        registry.middlewares(GroundingMiddlewareContributor())


_entry_point: ExtensionInstall = install

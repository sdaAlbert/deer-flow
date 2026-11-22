"""Optional, privacy-conscious Langfuse spans for retrieval operations."""

from __future__ import annotations

import logging
from contextlib import nullcontext
from typing import Any

from deerflow.knowledge import RetrievalResult

logger = logging.getLogger(__name__)


def retrieval_observation(query: str, *, backend: str, mode: str, top_k: int):
    """Return a nested Langfuse retriever observation when tracing is enabled."""
    try:
        from deerflow.config import get_enabled_tracing_providers

        if "langfuse" not in get_enabled_tracing_providers():
            return nullcontext()
        from langfuse import get_client

        return get_client().start_as_current_observation(
            as_type="retriever",
            name="developer_knowledge_retrieval",
            input={"query": query},
            metadata={"backend": backend, "retrieval_mode": mode, "top_k": top_k},
        )
    except Exception as exc:  # Tracing must not make retrieval unavailable.
        logger.debug("Could not start Langfuse retrieval observation (%s)", type(exc).__name__)
        return nullcontext()


def grounding_observation(question: str, draft: str, sources: list[Any]):
    """Return a nested span for the grounding decision without duplicating evidence text."""
    try:
        from deerflow.config import get_enabled_tracing_providers

        if "langfuse" not in get_enabled_tracing_providers():
            return nullcontext()
        from langfuse import get_client

        source_metadata = [{"source_id": source.id, "title": source.title, "excerpt_chars": len(source.excerpt)} for source in sources]
        return get_client().start_as_current_observation(
            as_type="span",
            name="rag_grounding_guard",
            input={"question": question, "draft": draft, "sources": source_metadata},
            metadata={"source_count": len(source_metadata)},
        )
    except Exception as exc:  # Tracing must not make answer generation unavailable.
        logger.debug("Could not start Langfuse grounding observation (%s)", type(exc).__name__)
        return nullcontext()


def reranker_observation(query: str, *, model: str, device: str, candidate_count: int):
    """Return a nested span for local reranking without recording passage text."""
    try:
        from deerflow.config import get_enabled_tracing_providers

        if "langfuse" not in get_enabled_tracing_providers():
            return nullcontext()
        from langfuse import get_client

        return get_client().start_as_current_observation(
            as_type="span",
            name="developer_knowledge_cross_encoder_rerank",
            input={"query": query},
            metadata={"model": model, "device": device, "candidate_count": candidate_count},
        )
    except Exception as exc:  # Tracing must not make retrieval unavailable.
        logger.debug("Could not start Langfuse reranker observation (%s)", type(exc).__name__)
        return nullcontext()


def finish_reranker_observation(observation: Any, result: RetrievalResult) -> None:
    update = getattr(observation, "update", None)
    if not callable(update):
        return
    try:
        update(
            output={
                "hit_count": len(result.hits),
                "ranked_sources": [{"source_id": hit.source.id, "title": hit.source.title, "score": hit.score} for hit in result.hits if hit.source is not None],
            }
        )
    except Exception as exc:  # Tracing must not make retrieval unavailable.
        logger.debug("Could not finish Langfuse reranker observation (%s)", type(exc).__name__)


def finish_grounding_observation(observation: Any, *, outcome: str, answer: str) -> None:
    update = getattr(observation, "update", None)
    if not callable(update):
        return
    try:
        update(output={"outcome": outcome, "answer": answer})
    except Exception as exc:  # Tracing must not make answer generation unavailable.
        logger.debug("Could not finish Langfuse grounding observation (%s)", type(exc).__name__)


def finish_retrieval_observation(
    observation: Any,
    result: RetrievalResult,
    *,
    attempts: int,
    evidence_status: str | None = None,
    retry_reason: str | None = None,
    missing_query_anchors: list[str] | None = None,
    candidate_count: int | None = None,
) -> None:
    update = getattr(observation, "update", None)
    if not callable(update):
        return
    try:
        update(
            output={
                "hit_count": len(result.hits),
                "sources": [
                    {
                        "source_id": hit.source.id,
                        "title": hit.source.title,
                        "score": hit.score,
                    }
                    for hit in result.hits
                    if hit.source is not None
                ],
            },
            metadata={
                key: value
                for key, value in {
                    "attempts": attempts,
                    "evidence_status": evidence_status,
                    "retry_reason": retry_reason,
                    "missing_query_anchors": missing_query_anchors,
                    "candidate_count": candidate_count,
                }.items()
                if value is not None
            },
        )
    except Exception as exc:  # Tracing must not make retrieval unavailable.
        logger.debug("Could not finish Langfuse retrieval observation (%s)", type(exc).__name__)

"""Bounded LangGraph retrieval flow with one targeted retry."""

from __future__ import annotations

import re
from collections.abc import Awaitable, Callable
from typing import NotRequired, TypedDict

from deerflow.knowledge import RetrievalResult
from langgraph.graph import END, START, StateGraph

_QUERY_TOKEN_RE = re.compile(r"[a-z0-9_]+|[\u3400-\u9fff]+", re.IGNORECASE)
_MACHINE_IDENTIFIER_RE = re.compile(r"\b(?:CVE-\d{4}-\d+|ORA-\d+|[A-Z]{2,}\d{3,}|[A-Za-z][A-Za-z0-9]*_[A-Za-z0-9_]+)\b", re.IGNORECASE)
_ENGLISH_FILLER = {"a", "an", "and", "are", "can", "could", "do", "does", "for", "how", "i", "in", "is", "it", "me", "of", "please", "tell", "the", "to", "what", "where", "which", "with", "would", "you"}
_CHINESE_FILLER = ("请问", "麻烦", "帮我", "告诉我", "能不能", "可以吗", "如何", "怎么", "哪里", "哪个", "什么", "一下", "这个")
_MAX_ATTEMPTS = 2


class _RetrievalState(TypedDict):
    query: str
    attempts: int
    result: NotRequired[RetrievalResult]
    evidence_available: NotRequired[bool]
    retry_query: NotRequired[str]
    missing_query_anchors: NotRequired[list[str]]
    evidence_status: NotRequired[str]
    retry_reason: NotRequired[str | None]


def _has_citable_evidence(
    result: RetrievalResult,
    minimum_similarity_score: float | None = None,
    minimum_reranker_score: float | None = None,
) -> bool:
    threshold = minimum_reranker_score if minimum_reranker_score is not None else minimum_similarity_score
    return any(hit.content.strip() and hit.source is not None and hit.source.title.strip() and (threshold is None or (hit.score is not None and hit.score >= threshold)) for hit in result.hits)


def _compact_query(query: str) -> str:
    """Remove conversational filler while retaining technical and CJK terms."""
    compact = query.casefold()
    for phrase in _CHINESE_FILLER:
        compact = compact.replace(phrase, " ")
    tokens = _QUERY_TOKEN_RE.findall(compact)
    return " ".join(token for token in tokens if token not in _ENGLISH_FILLER)


def _missing_query_anchors(query: str, result: RetrievalResult) -> list[str]:
    """Find exact technical identifiers from the question absent from all hits."""
    anchors = list(dict.fromkeys(_MACHINE_IDENTIFIER_RE.findall(query)))
    if not anchors:
        return []
    evidence = "\n".join(
        f"{hit.source.title if hit.source else ''}\n{hit.content}"
        for hit in result.hits
    ).casefold()
    return [anchor for anchor in anchors if anchor.casefold() not in evidence]


def _targeted_retry_query(query: str, missing_anchors: list[str]) -> str:
    """Put missing exact identifiers first, followed by a compact query."""
    terms = [*missing_anchors, *_compact_query(query).split()]
    return " ".join(dict.fromkeys(term.casefold() for term in terms if term))


def build_bounded_retrieval_graph(
    search: Callable[[str], Awaitable[RetrievalResult]],
    *,
    minimum_similarity_score: float | None = None,
    minimum_reranker_score: float | None = None,
):
    """Build a stateless retrieve-check-retry graph around one provider search.

    The gate checks for a usable cited excerpt, exact technical identifiers from
    the query, and optionally a configured retrieval/reranker score threshold.
    Missing identifiers, a missing/unusable result, or a low score gets one retry
    with a targeted query. If evidence remains insufficient, the graph returns
    empty rather than presenting weak candidates as support. This is an exact
    identifier check, not a semantic relevance judgment. Thresholds are opt-in
    because scores need calibration for each model and corpus.
    """

    async def retrieve(state: _RetrievalState) -> dict:
        result = await search(state["query"])
        return {"result": result, "attempts": state.get("attempts", 0) + 1}

    def assess_evidence(state: _RetrievalState) -> dict:
        result = state.get("result", RetrievalResult())
        missing_anchors = _missing_query_anchors(state["query"], result)
        citable = _has_citable_evidence(result, minimum_similarity_score, minimum_reranker_score)
        available = citable and not missing_anchors
        if missing_anchors:
            reason = "missing_query_anchors"
        elif available:
            reason = None
        elif not result.hits:
            reason = "no_candidates"
        elif minimum_reranker_score is not None:
            reason = "below_reranker_score_threshold"
        elif minimum_similarity_score is not None:
            reason = "below_similarity_threshold"
        else:
            reason = "no_citable_evidence"
        return {
            "evidence_available": available,
            "evidence_status": "sufficient" if available else "insufficient",
            "retry_reason": reason if state.get("attempts", 0) <= 1 else state.get("retry_reason", reason),
            "retry_query": _targeted_retry_query(state["query"], missing_anchors),
            "missing_query_anchors": missing_anchors,
        }

    def route_after_assessment(state: _RetrievalState) -> str:
        if state.get("evidence_available") or state.get("attempts", 0) >= _MAX_ATTEMPTS:
            return "finish"
        retry_query = state.get("retry_query", "")
        if not retry_query or retry_query.casefold() == state["query"].strip().casefold():
            return "finish"
        return "retry"

    def prepare_retry(state: _RetrievalState) -> dict:
        return {"query": state["retry_query"]}

    def finish(state: _RetrievalState) -> dict:
        if state.get("evidence_available"):
            return {}
        return {"result": RetrievalResult()}

    builder = StateGraph(_RetrievalState)
    builder.add_node("retrieve", retrieve)
    builder.add_node("assess_evidence", assess_evidence)
    builder.add_node("prepare_retry", prepare_retry)
    builder.add_node("finish", finish)
    builder.add_edge(START, "retrieve")
    builder.add_edge("retrieve", "assess_evidence")
    builder.add_conditional_edges("assess_evidence", route_after_assessment, {"retry": "prepare_retry", "finish": "finish"})
    builder.add_edge("prepare_retry", "retrieve")
    builder.add_edge("finish", END)
    return builder.compile()

"""Rank fusion shared by the developer-knowledge extension and benchmarks."""

from __future__ import annotations

import math
import re
from collections import OrderedDict

from deerflow.knowledge import RetrievalResult


def _source_key(hit) -> str:
    return hit.source.title if hit.source is not None else f"unattributed:{hit.content}"


_QUERY_STOPWORDS = frozenset("a an and are as at be by for from how i in is it of on or the to was what when where which who with".split())
_TECHNICAL_ANCHOR = re.compile(r"(?<![A-Za-z0-9])(?:[A-Za-z0-9]+(?:[._/-][A-Za-z0-9]+)+|[A-Za-z]*\d[A-Za-z0-9._/-]*|[A-Z][A-Z0-9_]{2,}|[A-Z][a-z0-9]+(?:[A-Z][A-Za-z0-9]+)+)(?![A-Za-z0-9])")
_QUERY_WORD = re.compile(r"[A-Za-z0-9]+")


def focused_query_variant(query: str, *, max_anchors: int = 8) -> str | None:
    """Build a short second retrieval query from the issue title and exact IDs.

    Tech support questions often begin with a concise problem title and then
    add a long reproduction trace. Searching both forms helps keep unique
    product/version/error anchors from being diluted by the narrative.
    """
    lines = [line.strip(" \t#*-•") for line in query.splitlines() if line.strip(" \t#*-•")]
    if not lines:
        return None
    title = lines[0][:240].strip()
    if not title:
        return None

    anchors: list[str] = []
    seen = {title.casefold()}
    for match in _TECHNICAL_ANCHOR.finditer(query):
        anchor = match.group(0).strip("._-/")
        normalized = anchor.casefold()
        if len(anchor) < 3 or len(anchor) > 32 or normalized in seen:
            continue
        if not re.search(r"[A-Za-z]", anchor) and not re.fullmatch(r"\d+(?:\.\d+){2,}", anchor):
            continue
        if anchor.casefold() in title.casefold():
            continue
        seen.add(normalized)
        anchors.append(anchor)
        if len(anchors) >= max_anchors:
            break

    focused = " ".join([title, *anchors]).strip()
    if focused.casefold() == query.strip().casefold():
        return None
    return focused


def _passage_match_score(query: str, passage: str) -> tuple[int, int, float, float]:
    """Prefer answer/procedure sections, then query-specific technical anchors."""
    passage_lower = passage.lower()
    answer_section = int(re.search(r"\b(?:answer|resolving the problem|solution|workaround)\b", passage_lower) is not None)
    anchors = {match.group(0).strip("._-").lower() for match in _TECHNICAL_ANCHOR.finditer(query)}
    anchor_hits = sum(anchor in passage_lower for anchor in anchors)
    anchor_coverage = anchor_hits / len(anchors) if anchors else 0.0

    terms = {match.group(0).lower() for match in _QUERY_WORD.finditer(query) if len(match.group(0)) > 1 and match.group(0).lower() not in _QUERY_STOPWORDS}
    term_hits = sum(term in passage_lower for term in terms)
    term_coverage = term_hits / len(terms) if terms else 0.0
    return answer_section, anchor_hits, anchor_coverage, term_coverage


def reciprocal_rank_fusion(
    results: list[RetrievalResult],
    *,
    top_k: int,
    rrf_k: int = 60,
    query: str | None = None,
) -> RetrievalResult:
    """Fuse ranked results by source document with reciprocal-rank fusion.

    Each retriever contributes at most once per source title. When ``query`` is
    provided, the highest-ranked excerpt is retained and a complementary sibling
    excerpt is appended for each of the top three sources. Each source's RRF
    vote still comes only from its first occurrence. Without a query, the legacy
    highest-ranked-excerpt behavior is preserved.
    """
    if top_k < 1:
        raise ValueError("top_k must be at least 1")
    if rrf_k < 1:
        raise ValueError("rrf_k must be at least 1")

    fused: OrderedDict[str, dict[str, object]] = OrderedDict()
    for result in results:
        seen: set[str] = set()
        for rank, hit in enumerate(result.hits, start=1):
            if not hit.content.strip():
                continue
            key = _source_key(hit)
            entry = fused.get(key)
            if key in seen:
                if query is not None and entry is not None:
                    passage_match = _passage_match_score(query, hit.content)
                    entry["passages"].append((passage_match, hit))
                continue
            seen.add(key)
            contribution = 1.0 / (rrf_k + rank)
            if entry is None:
                fused[key] = {
                    "score": contribution,
                    "best_rank": rank,
                    "first_seen": len(fused),
                    "hit": hit,
                    "passages": [(_passage_match_score(query, hit.content), hit)] if query is not None else [],
                }
            else:
                entry["score"] = float(entry["score"]) + contribution
                if query is not None:
                    passage_match = _passage_match_score(query, hit.content)
                    entry["passages"].append((passage_match, hit))
                if rank < int(entry["best_rank"]):
                    entry["best_rank"] = rank
                    if query is None:
                        entry["hit"] = hit

    ordered = sorted(
        fused.values(),
        key=lambda item: (-float(item["score"]), int(item["first_seen"])),
    )[:top_k]
    hits = []
    for source_rank, item in enumerate(ordered):
        hit = item["hit"]
        if query is not None and source_rank < 3 and hit.source is not None:
            distinct_passages = []
            seen_content = {hit.content.strip()}
            for _, candidate in sorted(item["passages"], key=lambda pair: pair[0], reverse=True):
                content = candidate.content.strip()
                if not content or content in seen_content:
                    continue
                if any(content in existing or existing in content for existing in seen_content):
                    continue
                distinct_passages.append(candidate)
                seen_content.add(content)
                break
            if distinct_passages:
                additional = distinct_passages[0].content.strip()
                merged_content = f"{hit.content.strip()}\n\n[Additional relevant passage from the same source]\n\n{additional}"
                source = hit.source.model_copy(update={"excerpt": merged_content})
                hit = hit.model_copy(update={"content": merged_content, "source": source})
        hits.append(hit.model_copy(update={"score": float(item["score"])}))
    return RetrievalResult(hits=hits)


def rerank_with_rrf_guardrail(
    original: RetrievalResult,
    reranked: RetrievalResult,
    *,
    top_k: int,
    preserve_top_k: int,
    reranker_weight: float = 0.25,
    rrf_k: int = 60,
) -> RetrievalResult:
    """Blend cross-encoder ranks into the RRF tail while keeping its head fixed.

    ``reranked`` is expected to contain the full candidate pool sorted by the
    cross-encoder. The original RRF prefix is left in its original order; the
    remaining candidates are ordered by a weighted reciprocal-rank score.
    Model scores are retained on output hits for the evidence threshold gate.
    """
    if top_k < 1:
        raise ValueError("top_k must be at least 1")
    if preserve_top_k < 0 or preserve_top_k >= top_k:
        raise ValueError("preserve_top_k must be non-negative and less than top_k")
    if isinstance(reranker_weight, bool) or not isinstance(reranker_weight, int | float) or not math.isfinite(reranker_weight) or not 0 <= reranker_weight <= 1:
        raise ValueError("reranker_weight must be a finite number between 0 and 1")
    if rrf_k < 1:
        raise ValueError("rrf_k must be at least 1")
    if not original.hits:
        return RetrievalResult()

    model_ranks = {_source_key(hit): (rank, hit.score) for rank, hit in enumerate(reranked.hits, start=1)}
    prefix_count = min(preserve_top_k, len(original.hits), top_k - 1)
    prefix = [hit.model_copy(update={"score": model_ranks.get(_source_key(hit), (0, hit.score))[1]}) for hit in original.hits[:prefix_count]]
    tail = []
    for original_rank, hit in enumerate(original.hits[prefix_count:], start=prefix_count + 1):
        model_rank, model_score = model_ranks.get(_source_key(hit), (None, None))
        blended_score = 1.0 / (rrf_k + original_rank)
        if model_rank is not None:
            blended_score += float(reranker_weight) / (rrf_k + model_rank)
        tail.append((blended_score, original_rank, hit, model_score))
    tail.sort(key=lambda item: (-item[0], item[1]))
    selected = [hit.model_copy(update={"score": model_score if model_score is not None else hit.score}) for _, _, hit, model_score in tail[: max(0, top_k - len(prefix))]]
    return RetrievalResult(hits=prefix + selected)

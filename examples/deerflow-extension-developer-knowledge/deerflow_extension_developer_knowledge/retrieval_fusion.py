"""Rank fusion shared by the developer-knowledge extension and benchmarks."""

from __future__ import annotations

from collections import OrderedDict

from deerflow.knowledge import RetrievalResult


def reciprocal_rank_fusion(
    results: list[RetrievalResult],
    *,
    top_k: int,
    rrf_k: int = 60,
) -> RetrievalResult:
    """Fuse ranked results by source document with reciprocal-rank fusion.

    Each retriever contributes at most once per source title. The best-ranked
    excerpt for that source is retained, avoiding duplicate chunks from one
    document crowding the returned context.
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
            key = hit.source.title if hit.source is not None else f"unattributed:{hit.content}"
            if key in seen:
                continue
            seen.add(key)
            entry = fused.get(key)
            contribution = 1.0 / (rrf_k + rank)
            if entry is None:
                fused[key] = {
                    "score": contribution,
                    "best_rank": rank,
                    "first_seen": len(fused),
                    "hit": hit,
                }
            else:
                entry["score"] = float(entry["score"]) + contribution
                if rank < int(entry["best_rank"]):
                    entry["best_rank"] = rank
                    entry["hit"] = hit

    ordered = sorted(
        fused.values(),
        key=lambda item: (-float(item["score"]), int(item["first_seen"])),
    )[:top_k]
    hits = [item["hit"].model_copy(update={"score": float(item["score"])}) for item in ordered]
    return RetrievalResult(hits=hits)

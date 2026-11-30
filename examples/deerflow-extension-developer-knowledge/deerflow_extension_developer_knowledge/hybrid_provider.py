"""BM25 plus LlamaIndex/Qdrant retrieval with document-level RRF fusion."""

from __future__ import annotations

import asyncio
from typing import Any

from deerflow.knowledge import KnowledgeCapabilities, RetrievalResult

from .corpus import validate_int
from .llamaindex_provider import LlamaIndexDeveloperKnowledgeProvider
from .observability import finish_reranker_observation, finish_retrieval_observation, reranker_observation, retrieval_observation
from .provider import LocalDeveloperKnowledgeProvider
from .reranker import DEFAULT_MODEL, LocalCrossEncoderReranker
from .retrieval_fusion import focused_query_variant, reciprocal_rank_fusion, rerank_with_rrf_guardrail
from .retrieval_graph import build_bounded_retrieval_graph


class HybridDeveloperKnowledgeProvider:
    """Fuse one best passage per source document across lexical and dense search."""

    capabilities = KnowledgeCapabilities(operations=frozenset({"search", "sources"}))

    def __init__(self, config: dict[str, Any]):
        self.max_results = validate_int("max_results", config.get("max_results", 5), minimum=1, maximum=20)
        self.candidate_count = validate_int(
            "hybrid_candidate_count",
            config.get("hybrid_candidate_count", max(self.max_results, min(20, self.max_results * 4))),
            minimum=self.max_results,
            maximum=100,
        )
        self.rrf_k = validate_int("rrf_k", config.get("rrf_k", 60), minimum=1, maximum=10_000)
        self.retrieval_mode = config.get("retrieval_mode", "bounded_retry")
        if self.retrieval_mode not in {"single_pass", "bounded_retry"}:
            raise ValueError("retrieval_mode must be 'single_pass' or 'bounded_retry'")
        if config.get("minimum_similarity_score") is not None:
            raise ValueError("minimum_similarity_score is supported only by the llamaindex backend")
        self.reranker = None
        if config.get("reranker_enabled", False):
            self.reranker_fusion_weight = config.get("reranker_fusion_weight", 0.25)
            if isinstance(self.reranker_fusion_weight, bool) or not isinstance(self.reranker_fusion_weight, int | float) or not 0 <= self.reranker_fusion_weight <= 1:
                raise ValueError("reranker_fusion_weight must be a number between 0 and 1")
            self.reranker_preserve_top_k = validate_int(
                "reranker_preserve_top_k",
                config.get("reranker_preserve_top_k", min(5, self.max_results - 1)),
                minimum=0,
                maximum=self.max_results - 1,
            )
            self.reranker = LocalCrossEncoderReranker(
                model_name=config.get("reranker_model", DEFAULT_MODEL),
                device=config.get("reranker_device", "auto"),
                batch_size=config.get("reranker_batch_size", 8),
                max_length=config.get("reranker_max_length", 512),
            )
        self.minimum_reranker_score = config.get("minimum_reranker_score")

        lexical_config = {**config, "max_results": self.candidate_count, "retrieval_mode": "single_pass"}
        dense_config = {**config, "max_results": self.candidate_count, "retrieval_mode": "single_pass"}
        self.lexical = LocalDeveloperKnowledgeProvider(
            config["corpus_path"],
            include_paths=config.get("include_paths"),
            chunk_size=config.get("bm25_chunk_size", 1000),
            chunk_overlap=config.get("bm25_chunk_overlap", 120),
            max_results=lexical_config["max_results"],
            retrieval_mode="single_pass",
        )
        self.dense = LlamaIndexDeveloperKnowledgeProvider(dense_config)
        self._retrieval_graph = build_bounded_retrieval_graph(
            self._search_once,
            minimum_reranker_score=self.minimum_reranker_score,
        )

    async def search(self, query: str) -> RetrievalResult:
        normalized_query = query.strip()
        if self.retrieval_mode == "single_pass":
            with retrieval_observation(normalized_query, backend="hybrid_rrf", mode="single_pass", top_k=self.max_results) as observation:
                result = await self._search_once(normalized_query)
                finish_retrieval_observation(
                    observation,
                    result,
                    attempts=1,
                    evidence_status="sufficient" if result.hits else "insufficient",
                    candidate_count=self.candidate_count,
                )
                return result

        with retrieval_observation(normalized_query, backend="hybrid_rrf", mode="bounded_retry", top_k=self.max_results) as observation:
            state = await self._retrieval_graph.ainvoke({"query": normalized_query, "attempts": 0})
            result = state.get("result", RetrievalResult())
            finish_retrieval_observation(
                observation,
                result,
                attempts=state.get("attempts", 0),
                evidence_status=state.get("evidence_status"),
                retry_reason=state.get("retry_reason"),
                missing_query_anchors=state.get("missing_query_anchors"),
                candidate_count=self.candidate_count,
            )
            return result

    async def _search_once(self, query: str) -> RetrievalResult:
        focused_query = focused_query_variant(query)
        retrieval_results = await asyncio.gather(self.lexical.search(query), self.dense.search(query))
        if focused_query is not None:
            retrieval_results.append(await self.lexical.search(focused_query))
        fused = reciprocal_rank_fusion(
            retrieval_results,
            top_k=self.candidate_count,
            rrf_k=self.rrf_k,
            query=query,
        )
        if self.reranker is not None:
            with reranker_observation(
                query,
                model=self.reranker.model_name,
                device=self.reranker.device,
                candidate_count=len(fused.hits),
            ) as observation:
                reranked = await self.reranker.rerank(query, fused, top_k=len(fused.hits))
                result = rerank_with_rrf_guardrail(
                    fused,
                    reranked,
                    top_k=self.max_results,
                    preserve_top_k=self.reranker_preserve_top_k,
                    reranker_weight=float(self.reranker_fusion_weight),
                    rrf_k=self.rrf_k,
                )
                finish_reranker_observation(observation, result)
                return result
        return RetrievalResult(hits=fused.hits[: self.max_results])

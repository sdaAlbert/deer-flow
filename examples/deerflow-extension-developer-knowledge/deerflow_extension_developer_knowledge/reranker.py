"""Optional local cross-encoder reranking for hybrid retrieval candidates."""

from __future__ import annotations

import asyncio
import logging
import math
import threading
from collections.abc import Callable
from typing import Any

from deerflow.knowledge import RetrievalHit, RetrievalResult

from .corpus import validate_int

logger = logging.getLogger(__name__)
DEFAULT_MODEL = "cross-encoder/ms-marco-MiniLM-L-6-v2"
_AUTO_CUDA_MIN_FREE_BYTES = 1536 * 1024 * 1024


def _probability(logit: float) -> float:
    """Convert the common single-logit MS MARCO output to a stable [0, 1] score."""
    if logit >= 0:
        return 1.0 / (1.0 + math.exp(-logit))
    exp_value = math.exp(logit)
    return exp_value / (1.0 + exp_value)


class LocalCrossEncoderReranker:
    """Rerank a bounded candidate list with a lazily loaded local model.

    The model runs in a worker thread so prediction does not block DeerFlow's
    asyncio event loop. ``scorer`` is injectable for deterministic offline tests.
    """

    def __init__(
        self,
        *,
        model_name: str = DEFAULT_MODEL,
        device: str = "auto",
        batch_size: int = 8,
        max_length: int = 512,
        scorer: Callable[[list[tuple[str, str]]], Any] | None = None,
    ):
        if device not in {"auto", "cpu", "cuda"}:
            raise ValueError("reranker_device must be one of: auto, cuda, cpu")
        self.model_name = model_name
        self.device = device
        self.batch_size = validate_int("reranker_batch_size", batch_size, minimum=1, maximum=32)
        self.max_length = validate_int("reranker_max_length", max_length, minimum=64, maximum=512)
        self._scorer = scorer
        self._load_lock = threading.Lock()

    async def rerank(self, query: str, result: RetrievalResult, *, top_k: int) -> RetrievalResult:
        candidates = [hit for hit in result.hits if hit.content.strip()]
        if not candidates:
            return RetrievalResult()
        hits = await asyncio.to_thread(self._rerank_sync, query, candidates, top_k)
        return RetrievalResult(hits=hits)

    def _get_scorer(self) -> Callable[[list[tuple[str, str]]], Any]:
        if self._scorer is not None:
            return self._scorer
        with self._load_lock:
            if self._scorer is not None:
                return self._scorer
            try:
                import torch
                from sentence_transformers import CrossEncoder
            except ImportError as exc:
                raise RuntimeError("Cross-encoder reranking requires the extension's optional 'reranker' dependencies; install the extension with its [reranker] extra") from exc

            has_cuda = torch.cuda.is_available()
            if self.device == "cuda" and not has_cuda:
                raise RuntimeError("CUDA was requested for the cross-encoder but PyTorch cannot access a CUDA GPU")
            enough_free_cuda = False
            if has_cuda and self.device == "auto":
                try:
                    free_bytes, _total_bytes = torch.cuda.mem_get_info()
                    enough_free_cuda = free_bytes >= _AUTO_CUDA_MIN_FREE_BYTES
                except Exception:
                    logger.debug("Could not inspect free CUDA memory; using CPU for cross-encoder")
            device = "cuda" if self.device == "cuda" or (self.device == "auto" and enough_free_cuda) else "cpu"
            logger.info("Loading local cross-encoder %s on %s", self.model_name, device)
            model = CrossEncoder(self.model_name, device=device, max_length=self.max_length)
            self._scorer = lambda pairs: model.predict(
                pairs,
                batch_size=self.batch_size,
                show_progress_bar=False,
                convert_to_numpy=True,
            )
        return self._scorer

    def _rerank_sync(self, query: str, candidates: list[RetrievalHit], top_k: int) -> list[RetrievalHit]:
        scorer = self._get_scorer()
        pairs = [(query, hit.content) for hit in candidates]
        raw_scores = scorer(pairs)
        scored = []
        for index, (hit, raw_score) in enumerate(zip(candidates, raw_scores, strict=True)):
            value = float(raw_score.item()) if hasattr(raw_score, "item") else float(raw_score)
            score = _probability(value)
            scored.append((index, hit, score))
        scored.sort(key=lambda item: (-item[2], item[0]))
        return [hit.model_copy(update={"score": score}) for _, hit, score in scored[:top_k]]

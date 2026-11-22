"""LlamaIndex-backed local-embedding retriever stored in Qdrant."""

from __future__ import annotations

import asyncio
import logging
import re
import threading
from pathlib import Path
from typing import Any

from deerflow.knowledge import KnowledgeCapabilities, KnowledgeSource, RetrievalHit, RetrievalResult

from .corpus import validate_int
from .observability import finish_retrieval_observation, retrieval_observation
from .retrieval_graph import build_bounded_retrieval_graph

logger = logging.getLogger(__name__)

PROVIDER_NAME = "deerflow-developer-knowledge"
DATASET_NAME = "Selected DeerFlow developer documentation and source"
_COLLECTION_RE = re.compile(r"^[A-Za-z0-9_-]{1,128}$")


def _build_embedding_model(config: dict[str, Any]):
    try:
        import torch
        from llama_index.embeddings.huggingface import HuggingFaceEmbedding
    except ImportError as exc:
        raise RuntimeError("Install the extension's LlamaIndex and Hugging Face embedding dependencies") from exc

    requested_device = config.get("embedding_device", "auto")
    if requested_device not in {"auto", "cuda", "cpu"}:
        raise ValueError("embedding_device must be one of: auto, cuda, cpu")
    has_cuda = torch.cuda.is_available()
    if requested_device == "cuda" and not has_cuda:
        raise RuntimeError("CUDA was requested for local embeddings but PyTorch cannot access a CUDA GPU")
    device = "cuda" if requested_device == "cuda" or (requested_device == "auto" and has_cuda) else "cpu"

    model_kwargs = {"torch_dtype": torch.float16} if device == "cuda" else {}
    cache_folder = config.get("embedding_cache_dir")
    kwargs: dict[str, Any] = {
        "model_name": config.get("embedding_model", "BAAI/bge-m3"),
        "device": device,
        "embed_batch_size": validate_int("embedding_batch_size", config.get("embedding_batch_size", 2), minimum=1, maximum=32),
        "max_length": validate_int("embedding_max_length", config.get("embedding_max_length", 512), minimum=128, maximum=8192),
        "model_kwargs": model_kwargs,
        "trust_remote_code": False,
    }
    if isinstance(cache_folder, str) and cache_folder.strip():
        kwargs["cache_folder"] = cache_folder
    logger.info("Loading local knowledge embedding model %s on %s", kwargs["model_name"], device)
    return HuggingFaceEmbedding(**kwargs)


def _build_qdrant(config: dict[str, Any]):
    try:
        from llama_index.vector_stores.qdrant import QdrantVectorStore
        from qdrant_client import QdrantClient
    except ImportError as exc:
        raise RuntimeError("Install the extension's LlamaIndex Qdrant vector-store dependencies") from exc

    url = config.get("qdrant_url", "http://127.0.0.1:6333")
    if not isinstance(url, str) or not url.startswith(("http://127.0.0.1:", "http://localhost:", "https://")):
        raise ValueError("qdrant_url must use localhost/127.0.0.1 or an explicit HTTPS endpoint")
    collection = config.get("collection_name", "deerflow_developer_knowledge")
    if not isinstance(collection, str) or not _COLLECTION_RE.fullmatch(collection):
        raise ValueError("collection_name must contain 1-128 letters, digits, underscores, or hyphens")
    client = QdrantClient(url=url, timeout=5)
    return client, QdrantVectorStore(client=client, collection_name=collection), collection


class LlamaIndexDeveloperKnowledgeProvider:
    """Retrieve cited local-code evidence through LlamaIndex and Qdrant.

    The index is built by the companion CLI, not during Gateway startup. The
    provider checks that its collection exists, then loads the embedding model
    lazily on the first query.
    """

    capabilities = KnowledgeCapabilities(operations=frozenset({"search", "sources"}))

    def __init__(self, config: dict[str, Any]):
        self.root = Path(config["corpus_path"]).expanduser().resolve()
        if not self.root.is_dir():
            raise FileNotFoundError("Configured developer knowledge corpus does not exist")
        self.config = dict(config)
        self.max_results = validate_int("max_results", config.get("max_results", 5), minimum=1, maximum=100)
        self.retrieval_mode = config.get("retrieval_mode", "bounded_retry")
        if self.retrieval_mode not in {"single_pass", "bounded_retry"}:
            raise ValueError("retrieval_mode must be 'single_pass' or 'bounded_retry'")
        self.minimum_similarity_score = config.get("minimum_similarity_score")
        self.client, self.vector_store, self.collection_name = _build_qdrant(config)
        if not self.client.collection_exists(self.collection_name):
            raise RuntimeError(f"Qdrant collection {self.collection_name!r} is missing; run the developer-knowledge index command")
        info = self.client.get_collection(self.collection_name)
        if not info.points_count:
            raise RuntimeError(f"Qdrant collection {self.collection_name!r} is empty; rebuild the developer-knowledge index")
        self._index = None
        self._embed_model = None
        self._load_lock = threading.Lock()
        self._retrieval_graph = build_bounded_retrieval_graph(self._search_once, minimum_similarity_score=self.minimum_similarity_score)

    def _get_retriever(self):
        if self._index is not None:
            return self._index.as_retriever(similarity_top_k=self.max_results)
        with self._load_lock:
            if self._index is None:
                try:
                    from llama_index.core import VectorStoreIndex
                except ImportError as exc:
                    raise RuntimeError("Install llama-index-core to query the developer knowledge index") from exc
                self._embed_model = _build_embedding_model(self.config)
                self._index = VectorStoreIndex.from_vector_store(self.vector_store, embed_model=self._embed_model)
        return self._index.as_retriever(similarity_top_k=self.max_results)

    async def search(self, query: str) -> RetrievalResult:
        normalized_query = query.strip()
        with retrieval_observation(normalized_query, backend="bge_m3_qdrant", mode=self.retrieval_mode, top_k=self.max_results) as observation:
            if self.retrieval_mode == "single_pass":
                result = await self._search_once(normalized_query)
                attempts = 1
            else:
                state = await self._retrieval_graph.ainvoke({"query": normalized_query, "attempts": 0})
                result = state.get("result", RetrievalResult())
                attempts = state.get("attempts", 0)
            finish_retrieval_observation(observation, result, attempts=attempts)
            return result

    async def _search_once(self, query: str) -> RetrievalResult:
        return await asyncio.to_thread(self._search_sync, query)

    def _search_sync(self, query: str) -> RetrievalResult:
        retriever = self._get_retriever()
        hits = []
        for item in retriever.retrieve(query):
            node = item.node
            relative_path = node.metadata.get("relative_path") or node.metadata.get("file_name") or "unknown source"
            excerpt = node.get_content()
            if not excerpt.strip():
                continue
            source = KnowledgeSource(provider=PROVIDER_NAME, title=str(relative_path), excerpt=excerpt, dataset_name=DATASET_NAME)
            score = float(item.score) if item.score is not None else None
            hits.append(RetrievalHit(content=excerpt, source=source, score=score))
        return RetrievalResult(hits=hits)

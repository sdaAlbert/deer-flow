"""Offline BM25 and BGE-M3 retrieval ablation for NVIDIA TechQA-RAG-Eval."""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import heapq
import json
import math
import os
import re
import subprocess
import sys
import time
from collections import Counter, defaultdict
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any
from uuid import NAMESPACE_URL, uuid5

from huggingface_hub import snapshot_download
from llama_index.core import Document, VectorStoreIndex
from llama_index.core.node_parser import SentenceSplitter
from llama_index.core.storage import StorageContext
from llama_index.embeddings.huggingface import HuggingFaceEmbedding
from llama_index.vector_stores.qdrant import QdrantVectorStore
from qdrant_client import QdrantClient

from deerflow.knowledge import KnowledgeSource, RetrievalHit, RetrievalResult

REPO_ROOT = Path(__file__).resolve().parents[4]
EXTENSION_ROOT = REPO_ROOT / "examples" / "deerflow-extension-developer-knowledge"
sys.path.insert(0, str(EXTENSION_ROOT))

from deerflow_extension_developer_knowledge.chunking import create_sentence_splitter, load_embedding_tokenizer  # noqa: E402
from deerflow_extension_developer_knowledge.provider import _tokens  # noqa: E402
from deerflow_extension_developer_knowledge.reranker import DEFAULT_MODEL as DEFAULT_RERANKER_MODEL  # noqa: E402
from deerflow_extension_developer_knowledge.reranker import LocalCrossEncoderReranker  # noqa: E402
from deerflow_extension_developer_knowledge.retrieval_fusion import focused_query_variant, reciprocal_rank_fusion  # noqa: E402
from deerflow_extension_developer_knowledge.retrieval_graph import build_bounded_retrieval_graph  # noqa: E402

DATASET_ID = "nvidia/TechQA-RAG-Eval"
DATASET_REVISION = "0b5bbc84b7f07d6d09d063130e90b716d8d4a32a"
MODEL_ID = "BAAI/bge-m3"
MODEL_REVISION = "5617a9f61b028005a4858fdac845db406aefb181"
RERANKER_REVISION = "233902d25c440f23af6f7d6e94d2946bac0bee0a"
_COLLECTION_RE = re.compile(r"^[A-Za-z0-9_-]{1,128}$")
_K_VALUES = (1, 5, 10)


@dataclass(frozen=True)
class RankedChunk:
    path: str
    text: str
    score: float


class BM25Index:
    """BM25 over the exact same LlamaIndex nodes used by the dense index."""

    def __init__(self, nodes: list[Any], *, k1: float = 1.5, b: float = 0.75) -> None:
        self.k1 = k1
        self.b = b
        self.texts = [node.get_content() for node in nodes]
        self.paths = [str(node.metadata["relative_path"]) for node in nodes]
        self.term_counts = [Counter(_tokens(text)) for text in self.texts]
        self.lengths = [sum(counts.values()) for counts in self.term_counts]
        self.average_length = sum(self.lengths) / len(self.lengths) if self.lengths else 0.0
        self.postings: dict[str, list[tuple[int, int]]] = defaultdict(list)
        for node_id, counts in enumerate(self.term_counts):
            for term, frequency in counts.items():
                self.postings[term].append((node_id, frequency))

    def search(self, query: str, top_k: int) -> list[RankedChunk]:
        query_terms = set(_tokens(query))
        if not query_terms or not self.texts:
            return []
        total = len(self.texts)
        scores: dict[int, float] = defaultdict(float)
        for term in query_terms:
            term_postings = self.postings.get(term, ())
            document_frequency = len(term_postings)
            if not document_frequency:
                continue
            inverse_frequency = math.log(1 + (total - document_frequency + 0.5) / (document_frequency + 0.5))
            for node_id, term_frequency in term_postings:
                denominator = term_frequency + self.k1 * (1 - self.b + self.b * self.lengths[node_id] / max(self.average_length, 1))
                scores[node_id] += inverse_frequency * term_frequency * (self.k1 + 1) / denominator
        ranked = heapq.nlargest(top_k, scores, key=lambda node_id: (scores[node_id], self.paths[node_id], -node_id))
        return [RankedChunk(self.paths[node_id], self.texts[node_id], scores[node_id]) for node_id in ranked]


def _utc_now() -> str:
    return datetime.now(UTC).isoformat()


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        while block := stream.read(1024 * 1024):
            digest.update(block)
    return digest.hexdigest()


def _write_json(path: Path, value: Any) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)


def _load_rows(path: Path) -> list[dict[str, Any]]:
    snapshot = json.loads(path.read_text(encoding="utf-8"))
    if snapshot.get("dataset") != DATASET_ID or snapshot.get("revision") != DATASET_REVISION or snapshot.get("split") != "train":
        raise ValueError("Question snapshot does not match the pinned TechQA dataset revision and split")
    rows = snapshot.get("rows")
    if not isinstance(rows, list) or len(rows) != 910:
        raise ValueError(f"Expected 910 pinned TechQA rows, found {len(rows) if isinstance(rows, list) else 'invalid'}")
    ids = [row.get("id") for row in rows]
    if len(set(ids)) != len(rows) or any(not isinstance(item, str) or not item for item in ids):
        raise ValueError("Question IDs must be unique non-empty strings")
    answerable = [row for row in rows if row.get("is_impossible") is False]
    impossible = [row for row in rows if row.get("is_impossible") is True]
    if len(answerable) != 610 or len(impossible) != 300:
        raise ValueError(f"Expected 610 answerable and 300 impossible rows, found {len(answerable)} and {len(impossible)}")
    if any(len(row.get("contexts", [])) != 1 for row in answerable) or any(row.get("contexts") for row in impossible):
        raise ValueError("Expected one gold context per answerable row and no contexts for impossible rows")
    return rows


def _load_documents(corpus_dir: Path, rows: list[dict[str, Any]]) -> tuple[list[Document], int]:
    if not corpus_dir.is_dir():
        raise FileNotFoundError(f"Extracted corpus directory does not exist: {corpus_dir}")
    files = sorted(corpus_dir.rglob("*.txt"))
    if not files:
        raise ValueError("The TechQA corpus contains no .txt files")
    corpus_names = {path.name for path in files}
    gold_names = {context["filename"] for row in rows for context in row.get("contexts", []) if isinstance(context, dict) and isinstance(context.get("filename"), str)}
    missing = sorted(gold_names - corpus_names)
    if missing:
        raise ValueError(f"{len(missing)} gold context filenames are absent from corpus, for example {missing[:5]}")
    if len(corpus_names) != len(files):
        raise ValueError("Corpus contains duplicate filenames; the benchmark source mapping would be ambiguous")

    documents = []
    total_bytes = 0
    for path in files:
        relative_path = path.relative_to(corpus_dir).as_posix()
        text = path.read_text(encoding="utf-8", errors="replace").strip()
        if not text:
            continue
        total_bytes += path.stat().st_size
        documents.append(Document(text=text, metadata={"relative_path": relative_path, "file_name": relative_path}))
    if not documents:
        raise ValueError("All TechQA corpus documents were empty")
    return documents, total_bytes


def _stable_nodes(documents: list[Document], splitter: SentenceSplitter) -> list[Any]:
    nodes = splitter.get_nodes_from_documents(documents, show_progress=True)
    per_file = Counter()
    for node in nodes:
        relative_path = str(node.metadata["relative_path"])
        index = per_file[relative_path]
        per_file[relative_path] += 1
        node.metadata["chunk_index"] = index
        node.id_ = str(uuid5(NAMESPACE_URL, f"techqa:{relative_path}\0{index}"))
    if not nodes:
        raise ValueError("SentenceSplitter produced no nodes")
    return nodes


def _split_sentences(text: str) -> list[str]:
    """Split passages without invoking LlamaIndex's optional NLTK tokenizer."""
    parts = re.split(r"\n{2,}|(?<=[.!?。！？])\s+", text)
    return [part.strip() for part in parts if part.strip()]


def _load_embedding_model(cache_dir: Path, requested_device: str, batch_size: int, max_length: int):
    import torch

    if requested_device not in {"auto", "cuda", "cpu"}:
        raise ValueError("--device must be auto, cuda, or cpu")
    cuda_available = torch.cuda.is_available()
    if requested_device == "cuda" and not cuda_available:
        raise RuntimeError("CUDA was requested but PyTorch cannot access a CUDA GPU")
    device = "cuda" if requested_device == "cuda" or (requested_device == "auto" and cuda_available) else "cpu"
    model_path = snapshot_download(repo_id=MODEL_ID, revision=MODEL_REVISION, cache_dir=str(cache_dir))
    kwargs = {"model_name": model_path, "device": device, "embed_batch_size": batch_size, "max_length": max_length, "trust_remote_code": False}
    if device == "cuda":
        kwargs["model_kwargs"] = {"torch_dtype": torch.float16}
    return HuggingFaceEmbedding(**kwargs), device, MODEL_REVISION


def _scroll_qdrant_point_ids(client: QdrantClient, collection: str, *, page_size: int = 1000) -> set[str]:
    """Read every point ID without loading vectors or document payloads."""
    point_ids: set[str] = set()
    offset = None
    while True:
        points, offset = client.scroll(
            collection_name=collection,
            offset=offset,
            limit=page_size,
            with_payload=False,
            with_vectors=False,
        )
        point_ids.update(str(point.id) for point in points)
        if offset is None:
            return point_ids


def _missing_nodes(nodes: list[Any], existing_ids: set[str]) -> list[Any]:
    """Select nodes not yet stored, rejecting IDs outside this pinned index."""
    expected_ids = {str(node.id_) for node in nodes}
    unexpected_ids = existing_ids - expected_ids
    if unexpected_ids:
        raise ValueError(f"Qdrant collection contains {len(unexpected_ids)} point IDs not present in this pinned chunk set")
    return [node for node in nodes if str(node.id_) not in existing_ids]


def _to_retrieval_result(chunks: list[RankedChunk], provider: str) -> RetrievalResult:
    return RetrievalResult(
        hits=[
            RetrievalHit(
                content=chunk.text,
                source=KnowledgeSource(provider=provider, title=chunk.path, excerpt=chunk.text, dataset_name="NVIDIA TechQA-RAG-Eval corpus"),
                score=chunk.score,
            )
            for chunk in chunks
        ]
    )


def _ranked_nodes(items: list[Any]) -> list[RankedChunk]:
    output = []
    for item in items:
        node = item.node
        text = node.get_content().strip()
        relative_path = node.metadata.get("relative_path") or node.metadata.get("file_name")
        if text and isinstance(relative_path, str):
            output.append(RankedChunk(relative_path, text, float(item.score) if item.score is not None else 0.0))
    return output


def _ranked_nodes_from_result(result: RetrievalResult) -> list[RankedChunk]:
    return [RankedChunk(hit.source.title, hit.content.strip(), float(hit.score or 0.0)) for hit in result.hits if hit.source is not None and hit.content.strip()]


def _metric_for_row(
    retrieved: list[RankedChunk],
    gold_files: set[str],
    answerable: bool,
    *,
    k_values: tuple[int, ...] = _K_VALUES,
) -> dict[str, Any]:
    relevant_ranks = []
    seen_gold_files: set[str] = set()
    for rank, chunk in enumerate(retrieved, 1):
        filename = Path(chunk.path).name
        if filename in gold_files and filename not in seen_gold_files:
            relevant_ranks.append(rank)
            seen_gold_files.add(filename)
    first_rank = relevant_ranks[0] if relevant_ranks else None
    metrics: dict[str, Any] = {"answerable": answerable, "first_gold_rank": first_rank}
    for k in k_values:
        in_top_k = [rank for rank in relevant_ranks if rank <= k]
        hit = len(in_top_k) / len(gold_files) if gold_files else 0.0
        dcg = sum(1 / math.log2(rank + 1) for rank in in_top_k)
        ideal_relevant = min(k, len(gold_files))
        idcg = sum(1 / math.log2(rank + 1) for rank in range(1, ideal_relevant + 1))
        metrics[f"recall@{k}"] = hit if answerable else None
        metrics[f"mrr@{k}"] = 1 / first_rank if answerable and first_rank is not None and first_rank <= k else (0.0 if answerable else None)
        metrics[f"ndcg@{k}"] = dcg / idcg if answerable and idcg else (0.0 if answerable else None)
    return metrics


def _percentile(values: list[float], q: float) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    return ordered[min(len(ordered) - 1, max(0, math.ceil(q * len(ordered)) - 1))]


def _summarize_recorded_cases(path: Path) -> dict[str, Any]:
    """Recompute document-level metrics from an archived per-query JSONL."""
    cases: dict[str, list[dict[str, Any]]] = defaultdict(list)
    with path.open(encoding="utf-8") as stream:
        for line in stream:
            row = json.loads(line)
            key = f"{row['retriever']}_{row['retrieval_mode']}"
            cases[key].append(row)

    summary: dict[str, Any] = {
        "question_count": len({row["query_id"] for rows in cases.values() for row in rows}),
        "answerable_count": len({row["query_id"] for rows in cases.values() for row in rows if row["metrics"]["answerable"]}),
        "impossible_count": len({row["query_id"] for rows in cases.values() for row in rows if not row["metrics"]["answerable"]}),
        "top_k": 10,
        "metric_unit": "unique source document; duplicate chunks from one gold document count once",
        "arms": {},
    }
    for key, rows in cases.items():
        answerable = [row for row in rows if row["metrics"]["answerable"]]
        metric_rows = []
        for row in answerable:
            chunks = [RankedChunk(filename, "", float(score or 0.0)) for filename, score in zip(row["retrieved_filenames"], row["retrieval_scores"])]
            metric_rows.append(_metric_for_row(chunks, set(row["gold_filenames"]), answerable=True))
        latencies = [float(row["latency_ms"]) for row in rows if isinstance(row.get("latency_ms"), int | float)]
        attempts = [int(row.get("attempts", 1)) for row in rows]
        arm: dict[str, Any] = {"evaluated_answerable": len(answerable)}
        for metric in ("recall", "mrr", "ndcg"):
            for k in _K_VALUES:
                field = f"{metric}@{k}"
                arm[field] = sum(float(item[field]) for item in metric_rows) / len(metric_rows) if metric_rows else None
        arm["latency_ms_p50"] = _percentile(latencies, 0.50)
        arm["latency_ms_p95"] = _percentile(latencies, 0.95)
        arm["retry_rate"] = sum(attempt > 1 for attempt in attempts) / len(attempts) if attempts else 0.0
        arm["mean_attempts"] = sum(attempts) / len(attempts) if attempts else 0.0
        candidate_values = [float(row["candidate_recall"]) for row in rows if row.get("candidate_recall") is not None]
        if candidate_values:
            arm[f"candidate_recall@{rows[0].get('candidate_k', 10)}"] = sum(candidate_values) / len(candidate_values)
        summary["arms"][key] = arm
    return summary


def _git_commit(repo_root: Path) -> str | None:
    result = subprocess.run(["git", "rev-parse", "HEAD"], cwd=repo_root, capture_output=True, text=True, check=False)
    return result.stdout.strip() if result.returncode == 0 else None


async def _evaluate(
    rows: list[dict[str, Any]],
    bm25: BM25Index,
    dense_retriever: Any,
    output_path: Path,
    top_k: int,
    backends: tuple[str, ...] = ("bm25", "bge_m3_qdrant"),
    resume_existing: bool = False,
    candidate_k: int | None = None,
    reranker: LocalCrossEncoderReranker | None = None,
    single_pass_only: bool = False,
) -> dict[str, Any]:
    candidate_k = candidate_k or top_k
    answerable_count = sum(row["is_impossible"] is False for row in rows)
    modes = ("single_pass",) if single_pass_only else ("single_pass", "bounded_retry")
    accum: dict[str, list[dict[str, Any]]] = {f"{backend}_{mode}": [] for backend in backends for mode in modes}
    latencies: dict[str, list[float]] = {key: [] for key in accum}
    attempts: dict[str, list[int]] = {key: [] for key in accum}
    candidate_recalls: dict[str, list[float]] = {key: [] for key in accum}

    candidate_cache: dict[tuple[str, str], list[RankedChunk]] = {}

    async def bm25_search(query: str) -> RetrievalResult:
        candidates = bm25.search(query, candidate_k)
        candidate_cache[(query, "bm25")] = candidates
        return _to_retrieval_result(candidates[:top_k], "techqa-bm25")

    async def dense_search(query: str) -> RetrievalResult:
        candidates = _ranked_nodes(dense_retriever.retrieve(query))
        candidate_cache[(query, "bge_m3_qdrant")] = candidates
        return _to_retrieval_result(candidates[:top_k], "techqa-bge-m3-qdrant")

    async def _hybrid_candidates(query: str, cache_key: str) -> RetrievalResult:
        focused_query = focused_query_variant(query)
        lexical_and_dense = [
            _to_retrieval_result(bm25.search(query, candidate_k), "techqa-bm25"),
            _to_retrieval_result(_ranked_nodes(dense_retriever.retrieve(query)), "techqa-bge-m3-qdrant"),
        ]
        if focused_query is not None:
            lexical_and_dense.append(_to_retrieval_result(bm25.search(focused_query, candidate_k), "techqa-bm25-focused"))
        fused = reciprocal_rank_fusion(
            lexical_and_dense,
            top_k=candidate_k,
            rrf_k=60,
            query=query,
        )
        candidate_cache[(query, cache_key)] = _ranked_nodes_from_result(fused)
        return fused

    async def hybrid_search(query: str) -> RetrievalResult:
        candidates = await _hybrid_candidates(query, "hybrid_rrf")
        return RetrievalResult(hits=candidates.hits[:top_k])

    async def hybrid_reranker_search(query: str) -> RetrievalResult:
        if reranker is None:
            raise RuntimeError("Reranker backend was enabled without a reranker")
        candidates = await _hybrid_candidates(query, "hybrid_rrf_reranker")
        return await reranker.rerank(query, candidates, top_k=top_k)

    all_searchers = {"bm25": bm25_search, "bge_m3_qdrant": dense_search, "hybrid_rrf": hybrid_search}
    if reranker is not None:
        all_searchers["hybrid_rrf_reranker"] = hybrid_reranker_search
    searchers = {backend: all_searchers[backend] for backend in backends}
    graphs = {backend: build_bounded_retrieval_graph(search) for backend, search in searchers.items()}
    completed: set[tuple[str, str]] = set()
    if resume_existing and output_path.is_file():
        known_queries = {str(row["id"]) for row in rows}
        with output_path.open(encoding="utf-8") as previous:
            for line in previous:
                record = json.loads(line)
                query_id = str(record["query_id"])
                key = f"{record['retriever']}_{record['retrieval_mode']}"
                if query_id not in known_queries or key not in accum:
                    raise ValueError("Existing retrieval cases do not match the pinned question snapshot or retrieval arms")
                identity = (query_id, key)
                if identity in completed:
                    raise ValueError(f"Existing retrieval cases contain a duplicate arm for {query_id!r}/{key}")
                completed.add(identity)
                accum[key].append(record["metrics"])
                latencies[key].append(float(record["latency_ms"]))
                attempts[key].append(int(record["attempts"]))
                if record.get("candidate_recall") is not None:
                    candidate_recalls[key].append(float(record["candidate_recall"]))
    output_mode = "a" if completed else "w"
    with output_path.open(output_mode, encoding="utf-8", newline="\n") as output:
        for index, row in enumerate(rows, 1):
            question = row["question"]
            gold_files = {context["filename"] for context in row.get("contexts", []) if isinstance(context, dict) and isinstance(context.get("filename"), str)}
            answerable = row["is_impossible"] is False
            for backend in backends:
                search_once = searchers[backend]
                graph = graphs[backend]
                for mode in modes:
                    key = f"{backend}_{mode}"
                    if (str(row["id"]), key) in completed:
                        continue
                    start = time.perf_counter()
                    if mode == "single_pass":
                        result = await search_once(question)
                        attempt_count = 1
                    else:
                        state = await graph.ainvoke({"query": question, "attempts": 0})
                        result = state.get("result", RetrievalResult())
                        attempt_count = state.get("attempts", 0)
                    elapsed_ms = (time.perf_counter() - start) * 1000
                    retrieved = [RankedChunk(hit.source.title, hit.content, float(hit.score or 0.0)) for hit in result.hits if hit.source]
                    metric = _metric_for_row(retrieved, gold_files, answerable)
                    candidates = candidate_cache.get((question, backend), retrieved)
                    candidate_metric = _metric_for_row(candidates, gold_files, answerable, k_values=(candidate_k,))
                    accum[key].append(metric)
                    latencies[key].append(elapsed_ms)
                    attempts[key].append(attempt_count)
                    if candidate_metric["recall@" + str(candidate_k)] is not None:
                        candidate_recalls[key].append(float(candidate_metric["recall@" + str(candidate_k)]))
                    record = {
                        "query_id": row["id"],
                        "is_impossible": not answerable,
                        "retriever": backend,
                        "retrieval_mode": mode,
                        "gold_filenames": sorted(gold_files),
                        "retrieved_filenames": [chunk.path for chunk in retrieved],
                        "retrieval_scores": [chunk.score for chunk in retrieved],
                        "metrics": metric,
                        "candidate_k": candidate_k,
                        "candidate_recall": candidate_metric[f"recall@{candidate_k}"],
                        "candidate_filenames": [chunk.path for chunk in candidates],
                        "latency_ms": round(elapsed_ms, 3),
                        "attempts": attempt_count,
                    }
                    output.write(json.dumps(record, ensure_ascii=False) + "\n")
                    output.flush()
                    completed.add((str(row["id"]), key))
            if index % 25 == 0 or index == len(rows):
                print(f"Evaluated {index}/{len(rows)} questions across {len(backends) * len(modes)} retrieval arms", flush=True)

    summary: dict[str, Any] = {
        "question_count": len(rows),
        "answerable_count": answerable_count,
        "impossible_count": len(rows) - answerable_count,
        "top_k": top_k,
        "candidate_k": candidate_k,
        "metric_unit": "unique source document; duplicate chunks from one gold document count once",
        "arms": {},
    }
    for key, records in accum.items():
        arm: dict[str, Any] = {}
        for metric_name in ("recall@1", "recall@5", "recall@10", "mrr@1", "mrr@5", "mrr@10", "ndcg@1", "ndcg@5", "ndcg@10"):
            values = [record[metric_name] for record in records if record["answerable"]]
            arm[metric_name] = sum(values) / len(values) if values else None
        arm["evaluated_answerable"] = answerable_count
        arm["latency_ms_p50"] = _percentile(latencies[key], 0.50)
        arm["latency_ms_p95"] = _percentile(latencies[key], 0.95)
        arm["retry_rate"] = sum(attempt > 1 for attempt in attempts[key]) / len(attempts[key]) if attempts[key] else 0.0
        arm["mean_attempts"] = sum(attempts[key]) / len(attempts[key]) if attempts[key] else 0.0
        arm[f"candidate_recall@{candidate_k}"] = sum(candidate_recalls[key]) / len(candidate_recalls[key]) if candidate_recalls[key] else None
        summary["arms"][key] = arm
    return summary


def _parse_args() -> argparse.Namespace:
    local_app_data = Path(os.environ.get("LOCALAPPDATA", Path.home() / "AppData/Local"))
    dataset_root = local_app_data / "deerflow-benchmark-cache" / "TechQA-RAG-Eval" / DATASET_REVISION
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-cache", type=Path, default=dataset_root)
    parser.add_argument("--corpus-dir", type=Path, default=dataset_root / "work" / "corpus")
    parser.add_argument("--questions", type=Path, default=dataset_root / "train-rows-dataset-viewer.json")
    parser.add_argument("--output-root", type=Path, default=dataset_root / "runs")
    parser.add_argument("--qdrant-url", default="http://127.0.0.1:6333")
    parser.add_argument("--collection", default=None)
    parser.add_argument("--reuse-collection", action="store_true", help="Read an existing collection without changing vectors; requires --collection")
    parser.add_argument("--run-id", default=None)
    parser.add_argument("--resume-run-id", default=None, help="Resume an incomplete run, reusing its collection and embedding only missing stable chunk IDs")
    parser.add_argument("--device", choices=("auto", "cuda", "cpu"), default="auto")
    parser.add_argument("--top-k", type=int, default=10)
    parser.add_argument("--candidate-k", type=int, default=50, help="Initial BM25/dense candidate depth before final top-k selection")
    parser.add_argument("--hnsw-ef", type=int, default=100, help="Qdrant HNSW query breadth; ignored with --exact-search")
    parser.add_argument("--exact-search", action="store_true", help="Use exact vector search instead of HNSW approximation")
    parser.add_argument("--rerank", action="store_true", help="Add a hybrid RRF candidate-pool cross-encoder reranker arm")
    parser.add_argument("--reranker-device", choices=("auto", "cuda", "cpu"), default="auto")
    parser.add_argument("--reranker-batch-size", type=int, default=8)
    parser.add_argument("--reranker-max-length", type=int, default=512)
    parser.add_argument("--single-pass-only", action="store_true", help="Skip bounded-retry arms after the prior full benchmark showed no retries")
    parser.add_argument("--chunk-size", type=int, default=512)
    parser.add_argument("--chunk-overlap", type=int, default=64)
    parser.add_argument("--chunk-tokenizer", choices=("bge", "llamaindex-default"), default="bge")
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--insert-batch-size", type=int, default=256)
    parser.add_argument("--max-length", type=int, default=512)
    parser.add_argument("--model-cache", type=Path, default=dataset_root / "model-cache")
    parser.add_argument("--bm25-only", action="store_true", help="Run the two lexical arms without Qdrant or model downloads")
    return parser.parse_args()


def main() -> int:
    args = _parse_args()
    resuming = args.resume_run_id is not None
    if args.run_id and resuming:
        raise SystemExit("Use either --run-id or --resume-run-id, not both")
    if args.reuse_collection and (resuming or args.bm25_only or not args.collection):
        raise SystemExit("--reuse-collection requires --collection and cannot be combined with --resume-run-id or --bm25-only")
    if resuming and (args.collection or args.bm25_only):
        raise SystemExit("--resume-run-id reuses the collection in the incomplete run and cannot be combined with --collection or --bm25-only")
    invalid_retrieval = args.top_k < max(_K_VALUES) or args.candidate_k < args.top_k or args.hnsw_ef < 1
    invalid_reranker = args.reranker_batch_size < 1 or not 64 <= args.reranker_max_length <= 512
    invalid_chunking = args.chunk_size < 128 or not 0 <= args.chunk_overlap < args.chunk_size
    invalid_batching = args.batch_size < 1 or args.insert_batch_size < args.batch_size
    if invalid_retrieval or invalid_reranker or invalid_chunking or invalid_batching:
        raise SystemExit("top-k, chunking and batch settings are invalid")
    repo_root = REPO_ROOT
    args.dataset_cache = args.dataset_cache.expanduser().resolve()
    args.corpus_dir = args.corpus_dir.expanduser().resolve()
    args.questions = args.questions.expanduser().resolve()
    args.output_root = args.output_root.expanduser().resolve()
    args.model_cache = args.model_cache.expanduser().resolve()
    archive = args.dataset_cache / "corpus.zip"
    for path in (archive, args.questions):
        if not path.is_file():
            raise FileNotFoundError(f"Required TechQA input is missing: {path}")
    run_id = args.resume_run_id or args.run_id or datetime.now(UTC).strftime("techqa-%Y%m%dT%H%M%SZ")
    if not re.fullmatch(r"[A-Za-z0-9_-]{1,80}", run_id):
        raise ValueError("run-id must contain only letters, digits, underscores and hyphens")
    run_dir = args.output_root / run_id
    manifest_path = run_dir / "manifest.json"
    read_only_reuse = args.reuse_collection
    if resuming:
        if not manifest_path.is_file():
            raise FileNotFoundError(f"Cannot resume {run_id!r}: its manifest is missing")
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        if manifest.get("status") != "incomplete":
            raise ValueError(f"Cannot resume run with status {manifest.get('status')!r}; only incomplete runs may be resumed")
        expected_values = {
            "dataset": DATASET_ID,
            "dataset_revision": DATASET_REVISION,
            "dataset_split": "train",
            "question_snapshot_sha256": _sha256(args.questions),
            "corpus_zip_sha256": _sha256(archive),
            "chunk_size_tokens": args.chunk_size,
            "chunk_overlap_tokens": args.chunk_overlap,
            "chunk_tokenizer": args.chunk_tokenizer,
            "top_k": args.top_k,
            "candidate_k": args.candidate_k,
            "qdrant_hnsw_ef": None if args.exact_search else args.hnsw_ef,
            "qdrant_exact_search": args.exact_search,
            "reranker_enabled": args.rerank,
            "reranker_model": DEFAULT_RERANKER_MODEL if args.rerank else None,
            "reranker_revision": RERANKER_REVISION if args.rerank else None,
            "reranker_device_requested": args.reranker_device if args.rerank else None,
            "reranker_batch_size": args.reranker_batch_size if args.rerank else None,
            "reranker_max_length": args.reranker_max_length if args.rerank else None,
            "single_pass_only": args.single_pass_only,
            "embedding_model": MODEL_ID,
            "embedding_max_length": args.max_length,
        }
        mismatches = [key for key, expected in expected_values.items() if (manifest.get(key, "llamaindex-default") if key == "chunk_tokenizer" else manifest.get(key)) != expected]
        if mismatches:
            raise ValueError(f"Cannot resume run because pinned inputs/settings differ: {', '.join(mismatches)}")
        if manifest.get("run_id") != run_id or not isinstance(manifest.get("qdrant_collection"), str):
            raise ValueError("Resume manifest is missing its matching run ID or Qdrant collection")
        args.corpus_dir = Path(manifest["corpus_dir"]).expanduser().resolve()
        args.questions = Path(manifest["questions_path"]).expanduser().resolve()
        args.qdrant_url = manifest["qdrant_url"]
        collection = manifest["qdrant_collection"]
        read_only_reuse = bool(manifest.get("collection_reused_read_only", False))
        manifest["previous_error_type"] = manifest.get("error_type")
        manifest["resume_count"] = int(manifest.get("resume_count", 0)) + 1
        manifest["last_resume_started_at"] = _utc_now()
        manifest["status"] = "running"
        manifest["embedding_batch_size"] = args.batch_size
        manifest["insert_batch_size"] = args.insert_batch_size
        manifest.pop("error_type", None)
        manifest.pop("stopped_at", None)
    else:
        collection = args.collection or f"techqa_{DATASET_REVISION[:8]}_{run_id.replace('-', '_')}"
        if not _COLLECTION_RE.fullmatch(collection):
            raise ValueError("collection name must contain 1-128 letters, digits, underscores, or hyphens")
        run_dir.mkdir(parents=True, exist_ok=False)
        manifest = {
            "status": "running",
            "started_at": _utc_now(),
            "dataset": DATASET_ID,
            "dataset_revision": DATASET_REVISION,
            "dataset_split": "train",
            "question_snapshot_sha256": _sha256(args.questions),
            "corpus_zip_sha256": _sha256(archive),
            "corpus_dir": str(args.corpus_dir),
            "questions_path": str(args.questions),
            "run_id": run_id,
            "qdrant_url": args.qdrant_url,
            "qdrant_collection": collection,
            "chunk_size_tokens": args.chunk_size,
            "chunk_overlap_tokens": args.chunk_overlap,
            "chunk_tokenizer": args.chunk_tokenizer,
            "top_k": args.top_k,
            "candidate_k": args.candidate_k,
            "qdrant_hnsw_ef": None if args.exact_search else args.hnsw_ef,
            "qdrant_exact_search": args.exact_search,
            "reranker_enabled": args.rerank,
            "reranker_model": DEFAULT_RERANKER_MODEL if args.rerank else None,
            "reranker_revision": RERANKER_REVISION if args.rerank else None,
            "reranker_device_requested": args.reranker_device if args.rerank else None,
            "reranker_batch_size": args.reranker_batch_size if args.rerank else None,
            "reranker_max_length": args.reranker_max_length if args.rerank else None,
            "single_pass_only": args.single_pass_only,
            "embedding_model": MODEL_ID,
            "embedding_batch_size": args.batch_size,
            "embedding_max_length": args.max_length,
            "collection_reused_read_only": args.reuse_collection,
            "insert_batch_size": args.insert_batch_size,
            "git_commit": _git_commit(repo_root),
            "python": sys.version,
        }
    _write_json(manifest_path, manifest)
    client: QdrantClient | None = None
    try:
        if args.questions.stat().st_size == 0 or archive.stat().st_size == 0:
            raise ValueError("Pinned TechQA input file is empty")
        rows = _load_rows(args.questions)
        documents, corpus_bytes = _load_documents(args.corpus_dir, rows)
        manifest.update({"question_count": len(rows), "answerable_count": 610, "impossible_count": 300, "corpus_document_count": len(documents), "corpus_uncompressed_bytes": corpus_bytes})
        _write_json(manifest_path, manifest)

        if args.chunk_tokenizer == "bge":
            tokenizer = load_embedding_tokenizer(MODEL_ID, cache_dir=str(args.model_cache), revision=MODEL_REVISION)
            splitter = create_sentence_splitter(
                chunk_size=args.chunk_size,
                chunk_overlap=args.chunk_overlap,
                embedding_max_length=args.max_length,
                tokenizer=lambda text: tokenizer.encode(text, add_special_tokens=True),
            )
        else:
            splitter = SentenceSplitter(chunk_size=args.chunk_size, chunk_overlap=args.chunk_overlap, chunking_tokenizer_fn=_split_sentences)
        nodes = _stable_nodes(documents, splitter)
        bm25 = BM25Index(nodes)
        manifest["chunk_count"] = len(nodes)
        _write_json(manifest_path, manifest)

        if args.bm25_only:
            manifest.update({"index_status": "not_applicable_bm25_only"})
            _write_json(manifest_path, manifest)
            summary = asyncio.run(_evaluate(rows, bm25, None, run_dir / "retrieval_cases.jsonl", args.top_k, backends=("bm25",)))
            _write_json(run_dir / "summary.json", summary)
            manifest.update({"status": "complete", "completed_at": _utc_now(), "summary_path": str(run_dir / "summary.json"), "cases_path": str(run_dir / "retrieval_cases.jsonl")})
            _write_json(manifest_path, manifest)
            print(f"Completed BM25-only TechQA run: {run_dir}")
            print(json.dumps(summary, indent=2, ensure_ascii=False))
            return 0

        client = QdrantClient(url=args.qdrant_url, timeout=30)
        collection_exists = client.collection_exists(collection)
        if resuming and not collection_exists:
            raise RuntimeError(f"Cannot resume {run_id!r}: Qdrant collection {collection!r} is missing")
        if not resuming and collection_exists and not read_only_reuse:
            raise RuntimeError(f"Collection {collection!r} already exists; choose a new run ID/collection or inspect its archived manifest")
        if read_only_reuse and not collection_exists:
            raise RuntimeError(f"Read-only collection {collection!r} does not exist")
        vector_store = QdrantVectorStore(client=client, collection_name=collection)
        embed_model, device, model_revision = _load_embedding_model(args.model_cache, args.device, args.batch_size, args.max_length)
        manifest.update({"embedding_device": device, "embedding_revision": model_revision})
        _write_json(manifest_path, manifest)
        storage_context = StorageContext.from_defaults(vector_store=vector_store)
        if resuming or read_only_reuse:
            existing_ids = _scroll_qdrant_point_ids(client, collection)
            missing_nodes = _missing_nodes(nodes, existing_ids)
            if read_only_reuse and missing_nodes:
                raise RuntimeError(f"Read-only collection {collection!r} is missing {len(missing_nodes)} expected chunk vectors")
            manifest.update({"resume_existing_point_count": len(existing_ids), "resume_missing_chunk_count": len(missing_nodes)})
            print(f"Using {len(existing_ids)} existing points, {len(missing_nodes)} missing chunks", flush=True)
        else:
            missing_nodes = nodes
        index_start = time.perf_counter()
        if missing_nodes and read_only_reuse:
            raise RuntimeError("Read-only collection unexpectedly requires indexing")
        if missing_nodes:
            VectorStoreIndex(missing_nodes, storage_context=storage_context, embed_model=embed_model, show_progress=True, insert_batch_size=args.insert_batch_size)
        index_seconds = time.perf_counter() - index_start
        point_count = client.count(collection_name=collection, exact=True).count
        if point_count != len(nodes):
            raise RuntimeError(f"Qdrant has {point_count} points after indexing {len(nodes)} chunks")
        manifest.update({"index_status": "complete", "index_duration_seconds": round(index_seconds, 3), "qdrant_point_count": point_count, "index_completed_at": _utc_now()})
        if resuming:
            manifest["resumed_completed_at"] = _utc_now()
        _write_json(manifest_path, manifest)

        dense_index = VectorStoreIndex.from_vector_store(vector_store, embed_model=embed_model)
        search_params = {"exact": True} if args.exact_search else {"hnsw_ef": args.hnsw_ef}
        dense_retriever = dense_index.as_retriever(
            similarity_top_k=args.candidate_k,
            search_params=search_params,
        )
        reranker = None
        if args.rerank:
            reranker_path = snapshot_download(
                repo_id=DEFAULT_RERANKER_MODEL,
                revision=RERANKER_REVISION,
                cache_dir=str(args.model_cache),
            )
            reranker = LocalCrossEncoderReranker(
                model_name=reranker_path,
                device=args.reranker_device,
                batch_size=args.reranker_batch_size,
                max_length=args.reranker_max_length,
            )
            manifest["reranker_snapshot"] = Path(reranker_path).name
            _write_json(manifest_path, manifest)
        backends = ("bm25", "bge_m3_qdrant", "hybrid_rrf", "hybrid_rrf_reranker") if reranker else ("bm25", "bge_m3_qdrant", "hybrid_rrf")
        summary = asyncio.run(
            _evaluate(
                rows,
                bm25,
                dense_retriever,
                run_dir / "retrieval_cases.jsonl",
                args.top_k,
                backends=backends,
                resume_existing=resuming,
                candidate_k=args.candidate_k,
                reranker=reranker,
                single_pass_only=args.single_pass_only,
            )
        )
        _write_json(run_dir / "summary.json", summary)
        manifest.update({"status": "complete", "completed_at": _utc_now(), "summary_path": str(run_dir / "summary.json"), "cases_path": str(run_dir / "retrieval_cases.jsonl")})
        _write_json(manifest_path, manifest)
        print(f"Completed TechQA retrieval run: {run_dir}")
        print(json.dumps(summary, indent=2, ensure_ascii=False))
        return 0
    except BaseException as exc:
        manifest.update({"status": "incomplete", "stopped_at": _utc_now(), "error_type": type(exc).__name__})
        _write_json(manifest_path, manifest)
        raise
    finally:
        if client is not None:
            client.close()


if __name__ == "__main__":
    raise SystemExit(main())

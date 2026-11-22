"""Small, dependency-free BM25 index for local technical documentation."""

from __future__ import annotations

import asyncio
import math
import re
import unicodedata
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

from deerflow.knowledge import KnowledgeCapabilities, KnowledgeSource, RetrievalHit, RetrievalResult

from .corpus import load_corpus_documents, validate_int
from .observability import finish_retrieval_observation, retrieval_observation
from .retrieval_graph import build_bounded_retrieval_graph

PROVIDER_NAME = "deerflow-developer-knowledge"
DATASET_NAME = "Local DeerFlow repository"
_WORD_RE = re.compile(r"[a-z0-9]+(?:_[a-z0-9]+)*")
_CJK_RE = re.compile(r"[\u3400-\u9fff]+")
_CAMEL_BOUNDARY_RE = re.compile(r"([a-z0-9])([A-Z])")
_STOPWORDS = {
    "a",
    "about",
    "after",
    "all",
    "an",
    "and",
    "are",
    "as",
    "at",
    "be",
    "before",
    "but",
    "by",
    "can",
    "do",
    "does",
    "for",
    "from",
    "how",
    "i",
    "in",
    "into",
    "is",
    "it",
    "of",
    "on",
    "or",
    "the",
    "this",
    "to",
    "was",
    "what",
    "when",
    "where",
    "which",
    "with",
    "work",
}


@dataclass(frozen=True)
class _Chunk:
    relative_path: str
    content: str
    terms: tuple[str, ...]


def _tokens(text: str) -> tuple[str, ...]:
    normalized = unicodedata.normalize("NFKC", text)
    normalized = _CAMEL_BOUNDARY_RE.sub(r"\1 \2", normalized)
    lowered = normalized.casefold()
    terms: list[str] = []
    for word in _WORD_RE.findall(lowered):
        terms.append(word)
        terms.extend(part for part in word.split("_") if part != word and len(part) > 1)
    for run in _CJK_RE.findall(lowered):
        if len(run) == 1:
            terms.append(run)
        else:
            terms.extend(run[index : index + 2] for index in range(len(run) - 1))
    return tuple(term for term in terms if term not in _STOPWORDS)


def _chunks(text: str, *, size: int, overlap: int) -> list[str]:
    compact = text.replace("\r\n", "\n").replace("\r", "\n").strip()
    if not compact:
        return []
    result: list[str] = []
    start = 0
    while start < len(compact):
        end = min(start + size, len(compact))
        if end < len(compact):
            boundary = compact.rfind("\n", start + size // 2, end)
            if boundary > start:
                end = boundary
        excerpt = compact[start:end].strip()
        if excerpt:
            result.append(excerpt)
        if end >= len(compact):
            break
        start = max(start + 1, end - overlap)
    return result


class LocalDeveloperKnowledgeProvider:
    """Index operator-selected local text/code files and return cited chunks.

    The configured corpus is operator-trusted and shared with the Agent. The
    provider excludes common generated, credential and user-data locations, but
    operators must still point it only at content safe to show to the model.
    """

    capabilities = KnowledgeCapabilities(operations=frozenset({"search", "sources"}))

    def __init__(
        self,
        corpus_path: str | Path,
        *,
        include_paths: object | None = None,
        chunk_size: int = 1000,
        chunk_overlap: int = 120,
        max_results: int = 5,
        retrieval_mode: str = "bounded_retry",
    ):
        self.root = Path(corpus_path).expanduser().resolve()
        if not self.root.exists():
            raise FileNotFoundError("Configured developer knowledge corpus does not exist")
        if not self.root.is_dir():
            raise NotADirectoryError("Configured developer knowledge corpus must be a directory")
        self.chunk_size = validate_int("chunk_size", chunk_size, minimum=200, maximum=5000)
        self.chunk_overlap = validate_int("chunk_overlap", chunk_overlap, minimum=0, maximum=self.chunk_size // 2)
        self.max_results = validate_int("max_results", max_results, minimum=1, maximum=100)
        if retrieval_mode not in {"single_pass", "bounded_retry"}:
            raise ValueError("retrieval_mode must be 'single_pass' or 'bounded_retry'")
        self.retrieval_mode = retrieval_mode
        self._chunks = self._load_chunks(include_paths)
        self._term_frequencies = [Counter(chunk.terms) for chunk in self._chunks]
        # A term contributes once per document, not once per occurrence.
        self._document_frequencies = Counter(term for frequencies in self._term_frequencies for term in frequencies.keys())
        self._average_length = sum(len(chunk.terms) for chunk in self._chunks) / len(self._chunks) if self._chunks else 0.0
        self._retrieval_graph = build_bounded_retrieval_graph(self._search_once)

    def _load_chunks(self, include_paths: object | None) -> list[_Chunk]:
        chunks: list[_Chunk] = []
        for document in load_corpus_documents(self.root, include_paths=include_paths):
            for excerpt in _chunks(document.content, size=self.chunk_size, overlap=self.chunk_overlap):
                terms = _tokens(excerpt)
                if terms:
                    chunks.append(_Chunk(relative_path=document.relative_path, content=excerpt, terms=terms))
        return chunks

    async def search(self, query: str) -> RetrievalResult:
        normalized_query = query.strip()
        with retrieval_observation(normalized_query, backend="bm25", mode=self.retrieval_mode, top_k=self.max_results) as observation:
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
        query_terms = _tokens(query.strip())
        if not query_terms or not self._chunks:
            return RetrievalResult()

        unique_terms = set(query_terms)
        total = len(self._chunks)
        k1 = 1.5
        b = 0.75
        scored: list[tuple[float, int]] = []
        for index, (chunk, frequencies) in enumerate(zip(self._chunks, self._term_frequencies, strict=True)):
            length = len(chunk.terms)
            score = 0.0
            for term in unique_terms:
                term_frequency = frequencies.get(term, 0)
                if not term_frequency:
                    continue
                document_frequency = self._document_frequencies[term]
                inverse_frequency = math.log(1 + (total - document_frequency + 0.5) / (document_frequency + 0.5))
                denominator = term_frequency + k1 * (1 - b + b * length / max(self._average_length, 1))
                score += inverse_frequency * term_frequency * (k1 + 1) / denominator
            if score > 0:
                scored.append((score, index))

        scored.sort(key=lambda item: (-item[0], self._chunks[item[1]].relative_path, item[1]))
        hits = []
        for score, index in scored[: self.max_results]:
            chunk = self._chunks[index]
            source = KnowledgeSource(provider=PROVIDER_NAME, title=chunk.relative_path, excerpt=chunk.content, dataset_name=DATASET_NAME)
            hits.append(RetrievalHit(content=chunk.content, source=source, score=score))
        return RetrievalResult(hits=hits)

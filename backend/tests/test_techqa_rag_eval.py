"""Offline tests for the TechQA retrieval benchmark helpers."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
from types import SimpleNamespace
from uuid import UUID

import pytest
from llama_index.core import Document
from llama_index.core.node_parser import SentenceSplitter


def _load_benchmark(monkeypatch):
    root = Path(__file__).resolve().parents[1]
    monkeypatch.syspath_prepend(str(root / "scripts/benchmark/techqa_rag_eval"))
    import evaluate

    return evaluate


def _load_generation_runner(monkeypatch):
    root = Path(__file__).resolve().parents[1]
    monkeypatch.syspath_prepend(str(root / "scripts/benchmark/techqa_rag_eval"))
    monkeypatch.syspath_prepend(str(root.parent / "examples/deerflow-extension-developer-knowledge"))
    import run_generation_sample

    return run_generation_sample


def test_generation_runner_reuses_bm25_cache_for_identical_corpus(monkeypatch, tmp_path):
    runner = _load_generation_runner(monkeypatch)
    manifest = {
        "dataset_revision": "revision-1",
        "corpus_zip_sha256": "corpus-hash",
        "chunk_size_tokens": 512,
        "chunk_overlap_tokens": 64,
        "chunk_tokenizer": "bge",
        "embedding_model": "BAAI/bge-m3",
        "embedding_revision": "model-revision",
        "embedding_max_length": 512,
    }
    build_calls = []

    def build_index():
        build_calls.append(True)
        return {"bm25": "snapshot"}

    first, first_hit, cache_path = runner._load_or_build_bm25(manifest, tmp_path, build_index)
    second, second_hit, second_path = runner._load_or_build_bm25(manifest, tmp_path, build_index)

    assert first == second == {"bm25": "snapshot"}
    assert first_hit is False
    assert second_hit is True
    assert cache_path == second_path
    assert cache_path.is_file()
    assert len(build_calls) == 1


def test_generation_runner_bm25_cache_key_tracks_chunking_changes(monkeypatch, tmp_path):
    runner = _load_generation_runner(monkeypatch)
    manifest = {
        "dataset_revision": "revision-1",
        "corpus_zip_sha256": "corpus-hash",
        "chunk_size_tokens": 512,
        "chunk_overlap_tokens": 64,
        "chunk_tokenizer": "bge",
        "embedding_model": "BAAI/bge-m3",
        "embedding_revision": "model-revision",
        "embedding_max_length": 512,
    }
    build_calls = []

    def build_index():
        build_calls.append(True)
        return {"build": len(build_calls)}

    runner._load_or_build_bm25(manifest, tmp_path, build_index)
    changed = {**manifest, "chunk_size_tokens": 384}
    runner._load_or_build_bm25(changed, tmp_path, build_index)

    assert len(build_calls) == 2


def test_generation_benchmark_records_pending_review_without_calling_it_an_answer(monkeypatch):
    runner = _load_generation_runner(monkeypatch)
    from langchain_core.messages import AIMessage

    args = {
        "question": "How do I configure the service?",
        "draft": "Use the documented setting.",
        "review_reason": "The citation needs an engineer check.",
        "evidence": "[]",
    }
    pending = AIMessage(
        content="This answer needs engineer review.",
        tool_calls=[{"name": "request_answer_review", "args": args, "id": "review-1", "type": "tool_call"}],
    )

    result = runner.normalize_benchmark_response(
        pending,
        model_draft="Use the documented setting.",
        answer_review_tool_name="request_answer_review",
    )

    assert result == {
        "generated_answer": "Use the documented setting.",
        "delivery_status": "pending_engineer_review",
        "review_request": args,
    }


def test_stable_nodes_use_qdrant_compatible_uuid_ids(monkeypatch):
    evaluate = _load_benchmark(monkeypatch)
    splitter = SentenceSplitter(chunk_size=128, chunk_overlap=0, chunking_tokenizer_fn=evaluate._split_sentences)
    documents = [Document(text="A short technical support article about checkpoint persistence.", metadata={"relative_path": "guide/checkpoint.txt"})]

    first = evaluate._stable_nodes(documents, splitter)
    second = evaluate._stable_nodes(documents, splitter)

    assert len(first) == 1
    assert UUID(first[0].id_) == UUID(second[0].id_)
    assert first[0].metadata["relative_path"] == "guide/checkpoint.txt"


def test_sentence_splitter_uses_embedding_tokenizer_budget(monkeypatch):
    _load_benchmark(monkeypatch)
    from deerflow_extension_developer_knowledge.chunking import create_sentence_splitter

    def tokenizer(text):
        return text.split()

    splitter = create_sentence_splitter(
        chunk_size=4,
        chunk_overlap=1,
        embedding_max_length=4,
        tokenizer=tokenizer,
    )

    chunks = splitter.split_text("one two three four five six seven eight")

    assert len(chunks) > 1
    assert all(len(tokenizer(chunk)) <= 4 for chunk in chunks)


def test_sentence_splitter_rejects_chunks_larger_than_embedding_limit(monkeypatch):
    _load_benchmark(monkeypatch)
    from deerflow_extension_developer_knowledge.chunking import create_sentence_splitter

    with pytest.raises(ValueError, match="embedding_max_length"):
        create_sentence_splitter(chunk_size=5, chunk_overlap=1, embedding_max_length=4, tokenizer=str.split)


def test_bm25_indexes_chunks_and_ranks_matching_support_first(monkeypatch):
    evaluate = _load_benchmark(monkeypatch)
    splitter = SentenceSplitter(chunk_size=128, chunk_overlap=0, chunking_tokenizer_fn=evaluate._split_sentences)
    nodes = evaluate._stable_nodes(
        [
            Document(text="The gateway runs the lead agent and streams messages.", metadata={"relative_path": "guide/gateway.txt"}),
            Document(text="LangGraph checkpoint persistence stores thread state.", metadata={"relative_path": "guide/checkpoints.txt"}),
        ],
        splitter,
    )
    index = evaluate.BM25Index(nodes)

    results = index.search("Where is LangGraph checkpoint state stored?", top_k=2)

    assert results[0].path == "guide/checkpoints.txt"
    assert results[0].score > 0


def test_retrieval_metrics_use_gold_document_rank(monkeypatch):
    evaluate = _load_benchmark(monkeypatch)
    retrieved = [
        evaluate.RankedChunk("other.txt", "unrelated", 2.0),
        evaluate.RankedChunk("gold.txt", "reference evidence", 1.0),
    ]

    metrics = evaluate._metric_for_row(retrieved, {"gold.txt"}, answerable=True)

    assert metrics["recall@1"] == 0.0
    assert metrics["recall@5"] == 1.0
    assert metrics["mrr@5"] == 0.5
    assert metrics["ndcg@5"] == pytest.approx(1 / 1.584962500721156)


def test_retrieval_metrics_do_not_count_duplicate_chunks_as_multiple_gold_documents(monkeypatch):
    evaluate = _load_benchmark(monkeypatch)
    retrieved = [
        evaluate.RankedChunk("gold.txt", "first relevant chunk", 3.0),
        evaluate.RankedChunk("gold.txt", "overlapping relevant chunk", 2.0),
        evaluate.RankedChunk("other.txt", "unrelated", 1.0),
    ]

    metrics = evaluate._metric_for_row(retrieved, {"gold.txt"}, answerable=True)

    assert metrics["recall@5"] == 1.0
    assert metrics["mrr@5"] == 1.0
    assert metrics["ndcg@5"] == 1.0


def test_candidate_pool_recall_is_recorded_separately_from_final_top_k(monkeypatch, tmp_path):
    evaluate = _load_benchmark(monkeypatch)
    candidates = [
        evaluate.RankedChunk("first.txt", "unrelated", 3.0),
        evaluate.RankedChunk("second.txt", "unrelated", 2.0),
        evaluate.RankedChunk("gold.txt", "supporting evidence", 1.0),
    ]

    class FakeBM25:
        def search(self, _query, top_k):
            return candidates[:top_k]

    summary = asyncio.run(
        evaluate._evaluate(
            [{"id": "q-1", "question": "question", "is_impossible": False, "contexts": [{"filename": "gold.txt"}]}],
            FakeBM25(),
            None,
            tmp_path / "retrieval_cases.jsonl",
            top_k=1,
            candidate_k=3,
            backends=("bm25",),
            single_pass_only=True,
        )
    )

    case = json.loads((tmp_path / "retrieval_cases.jsonl").read_text(encoding="utf-8"))
    arm = summary["arms"]["bm25_single_pass"]
    assert case["candidate_recall"] == 1.0
    assert case["metrics"]["recall@1"] == 0.0
    assert arm["candidate_recall@3"] == 1.0


def test_resume_selects_only_nodes_missing_from_qdrant(monkeypatch):
    evaluate = _load_benchmark(monkeypatch)
    nodes = [SimpleNamespace(id_=item) for item in ("chunk-a", "chunk-b", "chunk-c")]

    missing = evaluate._missing_nodes(nodes, {"chunk-a", "chunk-c"})

    assert [node.id_ for node in missing] == ["chunk-b"]


def test_resume_rejects_unexpected_existing_qdrant_ids(monkeypatch):
    evaluate = _load_benchmark(monkeypatch)
    nodes = [SimpleNamespace(id_="expected")]

    with pytest.raises(ValueError, match="not present in this pinned chunk set"):
        evaluate._missing_nodes(nodes, {"unexpected"})


def test_scroll_qdrant_point_ids_reads_all_pages(monkeypatch):
    evaluate = _load_benchmark(monkeypatch)

    class FakeClient:
        def __init__(self):
            self.offsets = []

        def scroll(self, **kwargs):
            self.offsets.append(kwargs["offset"])
            if kwargs["offset"] is None:
                return [SimpleNamespace(id="id-a")], "next-page"
            return [SimpleNamespace(id="id-b")], None

    client = FakeClient()

    ids = evaluate._scroll_qdrant_point_ids(client, "collection", page_size=1)

    assert ids == {"id-a", "id-b"}
    assert client.offsets == [None, "next-page"]


def test_resume_evaluation_skips_existing_question_arms(monkeypatch, tmp_path):
    evaluate = _load_benchmark(monkeypatch)
    rows = [{"id": "q-1", "question": "question", "is_impossible": False}]
    existing = {
        "query_id": "q-1",
        "is_impossible": False,
        "retriever": "bm25",
        "retrieval_mode": "single_pass",
        "gold_filenames": ["gold.txt"],
        "retrieved_filenames": ["gold.txt"],
        "retrieval_scores": [1.0],
        "metrics": evaluate._metric_for_row([evaluate.RankedChunk("gold.txt", "evidence", 1.0)], {"gold.txt"}, True),
        "latency_ms": 2.0,
        "attempts": 1,
    }
    output_path = tmp_path / "retrieval_cases.jsonl"
    output_path.write_text(json.dumps(existing) + "\n", encoding="utf-8")
    calls = {"bm25": 0, "dense": 0}

    async def fake_graph_invoke(state):
        return {"result": evaluate.RetrievalResult(), "attempts": 1}

    monkeypatch.setattr(evaluate, "build_bounded_retrieval_graph", lambda search: SimpleNamespace(ainvoke=fake_graph_invoke))

    class FakeBM25:
        def search(self, query, top_k):
            calls["bm25"] += 1
            return []

    class FakeDenseRetriever:
        def retrieve(self, query):
            calls["dense"] += 1
            return []

    summary = asyncio.run(evaluate._evaluate(rows, FakeBM25(), FakeDenseRetriever(), output_path, top_k=10, resume_existing=True))

    records = [json.loads(line) for line in output_path.read_text(encoding="utf-8").splitlines()]
    assert len(records) == 4
    assert calls == {"bm25": 0, "dense": 1}
    assert summary["arms"]["bm25_single_pass"]["recall@10"] == 1.0

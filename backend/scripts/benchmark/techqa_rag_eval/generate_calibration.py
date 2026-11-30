"""Run a small, traced MiniMax answer-generation calibration on TechQA."""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from huggingface_hub import snapshot_download
from llama_index.core import VectorStoreIndex
from llama_index.core.storage import StorageContext
from llama_index.vector_stores.qdrant import QdrantVectorStore
from qdrant_client import QdrantClient

REPO_ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(REPO_ROOT / "backend" / "packages" / "harness"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import evaluate  # noqa: E402
from deerflow_extension_developer_knowledge.reranker import LocalCrossEncoderReranker  # noqa: E402
from langchain_core.messages import HumanMessage, SystemMessage  # noqa: E402

from deerflow.config.app_config import get_app_config  # noqa: E402
from deerflow.config.tracing_config import get_tracing_config  # noqa: E402
from deerflow.models import create_chat_model  # noqa: E402


def _read_cases(path: Path) -> dict[str, dict[str, dict[str, Any]]]:
    by_question: dict[str, dict[str, dict[str, Any]]] = {}
    with path.open(encoding="utf-8") as stream:
        for line in stream:
            row = json.loads(line)
            if row.get("retrieval_mode") != "single_pass":
                continue
            by_question.setdefault(row["query_id"], {})[row["retriever"]] = row
    return by_question


def _select_questions(rows: list[dict[str, Any]], cases: dict[str, dict[str, dict[str, Any]]], answerable_id: str | None, impossible_id: str | None) -> tuple[dict[str, Any], dict[str, Any]]:
    by_id = {row["id"]: row for row in rows}
    if answerable_id is None:
        candidates = []
        for query_id, arms in cases.items():
            row = by_id.get(query_id)
            if not row or row.get("is_impossible") or not {"bm25", "bge_m3_qdrant"}.issubset(arms):
                continue
            bm25_rank = arms["bm25"].get("metrics", {}).get("first_gold_rank")
            dense_rank = arms["bge_m3_qdrant"].get("metrics", {}).get("first_gold_rank")
            if bm25_rank != dense_rank:
                candidates.append((query_id, bm25_rank, dense_rank))
        if not candidates:
            raise ValueError("No answerable question with differing BM25 and BGE-M3 ranks was found")
        # Favor a question where exactly one retriever finds gold evidence in top 5.
        answerable_id = next(
            (qid for qid, bm25_rank, dense_rank in candidates if (bm25_rank is not None and bm25_rank <= 5) != (dense_rank is not None and dense_rank <= 5)),
            candidates[0][0],
        )
    if impossible_id is None:
        impossible_id = next(row["id"] for row in rows if row.get("is_impossible") is True)
    answerable = by_id[answerable_id]
    impossible = by_id[impossible_id]
    if answerable.get("is_impossible") or not impossible.get("is_impossible"):
        raise ValueError("Calibration sample IDs must select one answerable and one impossible question")
    return answerable, impossible


def _content_text(content: Any) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return "\n".join(str(item.get("text", "")) if isinstance(item, dict) else str(item) for item in content)
    return str(content)


def _context(chunks: list[evaluate.RankedChunk]) -> str:
    if not chunks:
        return "[No retrieved evidence.]"
    return "\n\n".join(f"[source: {chunk.path}]\n{chunk.text}" for chunk in chunks)


def _build_nodes(source_manifest: dict[str, Any], docs: list[Any], model_cache: Path) -> list[Any]:
    if source_manifest.get("chunk_tokenizer", "llamaindex-default") == "bge":
        tokenizer = evaluate.load_embedding_tokenizer(
            evaluate.MODEL_ID,
            cache_dir=str(model_cache),
            revision=evaluate.MODEL_REVISION,
        )
        splitter = evaluate.create_sentence_splitter(
            chunk_size=source_manifest["chunk_size_tokens"],
            chunk_overlap=source_manifest["chunk_overlap_tokens"],
            embedding_max_length=source_manifest["embedding_max_length"],
            tokenizer=lambda text: tokenizer.encode(text, add_special_tokens=True),
        )
    else:
        splitter = evaluate.SentenceSplitter(
            chunk_size=source_manifest["chunk_size_tokens"],
            chunk_overlap=source_manifest["chunk_overlap_tokens"],
            chunking_tokenizer_fn=evaluate._split_sentences,
        )
    return evaluate._stable_nodes(docs, splitter)


def _usage(message: Any) -> dict[str, int | None]:
    usage = getattr(message, "usage_metadata", None) or {}
    return {
        "input_tokens": usage.get("input_tokens"),
        "output_tokens": usage.get("output_tokens"),
        "total_tokens": usage.get("total_tokens"),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--retrieval-run", type=Path, required=True, help="Completed full-corpus retrieval run directory")
    parser.add_argument("--answerable-id")
    parser.add_argument("--impossible-id")
    parser.add_argument("--output-root", type=Path, default=None)
    parser.add_argument("--model", default="minimax-m3")
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--max-tokens", type=int, default=768)
    parser.add_argument("--reranker-device", choices=("auto", "cpu", "cuda"), default="auto")
    args = parser.parse_args()

    run_dir = args.retrieval_run.expanduser().resolve()
    source_manifest = json.loads((run_dir / "manifest.json").read_text(encoding="utf-8"))
    if source_manifest.get("status") != "complete" or source_manifest.get("index_status") != "complete":
        raise ValueError("The retrieval run and its Qdrant index must both be complete")
    dataset_root = Path(source_manifest["questions_path"]).parent
    rows = evaluate._load_rows(Path(source_manifest["questions_path"]))
    questions, no_answer = _select_questions(
        rows,
        _read_cases(Path(source_manifest["cases_path"])),
        args.answerable_id,
        args.impossible_id,
    )
    selected = [questions, no_answer]

    docs, _ = evaluate._load_documents(Path(source_manifest["corpus_dir"]), rows)
    model_cache = dataset_root / "model-cache"
    nodes = _build_nodes(source_manifest, docs, model_cache)
    bm25 = evaluate.BM25Index(nodes)

    qdrant = QdrantClient(url=source_manifest["qdrant_url"], timeout=30)
    if not qdrant.collection_exists(source_manifest["qdrant_collection"]):
        raise RuntimeError("The completed run's Qdrant collection is missing")
    embedding, _, _ = evaluate._load_embedding_model(
        dataset_root / "model-cache",
        source_manifest.get("embedding_device", "auto"),
        source_manifest.get("embedding_batch_size", 4),
        source_manifest.get("embedding_max_length", 512),
    )
    vector_store = QdrantVectorStore(client=qdrant, collection_name=source_manifest["qdrant_collection"])
    dense_index = VectorStoreIndex.from_vector_store(
        vector_store,
        embed_model=embedding,
        storage_context=StorageContext.from_defaults(vector_store=vector_store),
    )
    candidate_k = int(source_manifest.get("candidate_k", args.top_k))
    search_params = {"exact": True} if source_manifest.get("qdrant_exact_search") else {"hnsw_ef": source_manifest.get("qdrant_hnsw_ef", 100)}
    dense_retriever = dense_index.as_retriever(
        similarity_top_k=candidate_k,
        search_params=search_params,
    )

    reranker = None
    reranker_model = None
    if source_manifest.get("reranker_enabled"):
        reranker_model = snapshot_download(
            repo_id=evaluate.DEFAULT_RERANKER_MODEL,
            revision=evaluate.RERANKER_REVISION,
            cache_dir=str(model_cache),
        )
        reranker = LocalCrossEncoderReranker(
            model_name=reranker_model,
            device=args.reranker_device,
            batch_size=int(source_manifest.get("reranker_batch_size", 8)),
            max_length=int(source_manifest.get("reranker_max_length", 512)),
        )

    config = get_app_config()
    tracing = get_tracing_config()
    if not tracing.langfuse.is_configured:
        raise RuntimeError("Langfuse is not fully configured; refusing to run untraced model calls")
    if args.max_tokens < 1:
        raise ValueError("--max-tokens must be positive")
    model = create_chat_model(args.model, thinking_enabled=False, app_config=config, model_overrides={"max_tokens": args.max_tokens})
    output_root = (args.output_root or run_dir.parent).expanduser().resolve()
    output_dir = output_root / f"generation-calibration-{datetime.now(UTC).strftime('%Y%m%dT%H%M%SZ')}"
    output_dir.mkdir(parents=True, exist_ok=False)
    manifest = {
        "status": "running",
        "started_at": datetime.now(UTC).isoformat(),
        "source_retrieval_run": str(run_dir),
        "dataset": source_manifest["dataset"],
        "dataset_revision": source_manifest["dataset_revision"],
        "model_profile": args.model,
        "sample_ids": [row["id"] for row in selected],
        "arms": ["no_rag", "bm25", "hybrid_rrf"] + (["hybrid_rrf_reranker"] if reranker else []),
        "planned_calls": len(selected) * (4 if reranker else 3),
        "top_k": args.top_k,
        "candidate_k": candidate_k,
        "reranker_model": str(reranker_model) if reranker_model else None,
        "max_output_tokens": args.max_tokens,
        "langfuse_configured": tracing.langfuse.is_configured,
        "token_plan_cost_estimate": None,
        "results_path": str(output_dir / "generation_cases.jsonl"),
    }
    manifest_path = output_dir / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    results_path = output_dir / "generation_cases.jsonl"
    calls = 0

    try:
        with results_path.open("w", encoding="utf-8") as output:
            for sample in selected:
                query = sample["question"]
                focused_query = evaluate.focused_query_variant(query)
                candidates = [
                    evaluate._to_retrieval_result(bm25.search(query, candidate_k), "techqa-bm25"),
                    evaluate._to_retrieval_result(
                        evaluate._ranked_nodes(dense_retriever.retrieve(query)),
                        "techqa-bge-m3-qdrant",
                    ),
                ]
                if focused_query is not None:
                    candidates.append(
                        evaluate._to_retrieval_result(
                            bm25.search(focused_query, candidate_k),
                            "techqa-bm25-focused",
                        )
                    )
                hybrid_candidates = evaluate.reciprocal_rank_fusion(
                    candidates,
                    top_k=candidate_k,
                    rrf_k=60,
                    query=query,
                )
                hybrid_hits = evaluate._ranked_nodes_from_result(hybrid_candidates)[: args.top_k]
                arms = {
                    "no_rag": [],
                    "bm25": bm25.search(query, candidate_k)[: args.top_k],
                    "hybrid_rrf": hybrid_hits,
                }
                if reranker is not None:
                    reranked = asyncio.run(reranker.rerank(query, hybrid_candidates, top_k=args.top_k))
                    arms["hybrid_rrf_reranker"] = evaluate._ranked_nodes_from_result(reranked)
                for arm, hits in arms.items():
                    session_id = f"techqa-final-generation-{run_dir.name}-{sample['id']}-{arm}"
                    started = time.perf_counter()
                    response = model.invoke(
                        [
                            SystemMessage(
                                content=(
                                    "Answer the technical-support question using only the supplied evidence. "
                                    "If the evidence is empty or insufficient, say that you cannot answer from the available evidence. "
                                    "Cite source filenames for factual claims. Do not use outside knowledge."
                                )
                            ),
                            HumanMessage(content=f"Question:\n{query}\n\nEvidence:\n{_context(hits)}"),
                        ],
                        config={
                            "run_name": f"TechQA {arm} {sample['id']}",
                            "metadata": {
                                "langfuse_session_id": session_id,
                                "langfuse_trace_name": f"TechQA {arm} {sample['id']}",
                                "langfuse_tags": ["techqa", "generation-calibration", arm],
                            },
                        },
                    )
                    calls += 1
                    row = {
                        "query_id": sample["id"],
                        "is_impossible": sample["is_impossible"],
                        "arm": arm,
                        "retrieved_sources": [hit.path for hit in hits],
                        "retrieval_scores": [hit.score for hit in hits],
                        "reference_answer": sample["answer"],
                        "generated_answer": _content_text(response.content),
                        "latency_ms": round((time.perf_counter() - started) * 1000, 2),
                        "usage": _usage(response),
                        "langfuse_session_id": session_id,
                    }
                    output.write(json.dumps(row, ensure_ascii=False) + "\n")
                    output.flush()
                    print(json.dumps({"query_id": row["query_id"], "arm": arm, "usage": row["usage"], "latency_ms": row["latency_ms"]}, ensure_ascii=False))

        from langfuse import get_client

        get_client().flush()
        manifest["langfuse_flushed"] = True
        manifest.update({"status": "complete", "completed_at": datetime.now(UTC).isoformat(), "completed_calls": calls})
        manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        print(f"Completed {calls} calibration calls: {output_dir}")
        return 0
    except BaseException as exc:
        manifest.update({"status": "incomplete", "stopped_at": datetime.now(UTC).isoformat(), "completed_calls": calls, "error_type": type(exc).__name__})
        manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        raise
    finally:
        qdrant.close()


if __name__ == "__main__":
    raise SystemExit(main())

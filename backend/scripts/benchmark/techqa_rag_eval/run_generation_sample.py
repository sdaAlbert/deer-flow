"""Run the fixed answerable TechQA sample through DeerFlow RAG variants."""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import pickle
import re
import sys
import time
from collections import Counter
from datetime import UTC, datetime
from pathlib import Path
from types import SimpleNamespace
from typing import Any

from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage
from llama_index.core import VectorStoreIndex
from llama_index.core.storage import StorageContext
from llama_index.vector_stores.qdrant import QdrantVectorStore
from qdrant_client import QdrantClient

REPO_ROOT = Path(__file__).resolve().parents[4]
EXTENSION_ROOT = REPO_ROOT / "examples" / "deerflow-extension-developer-knowledge"
sys.path.insert(0, str(REPO_ROOT / "backend" / "packages" / "harness"))
sys.path.insert(0, str(REPO_ROOT / "backend" / "scripts" / "benchmark" / "techqa_rag_eval"))
sys.path.insert(0, str(EXTENSION_ROOT))

import evaluate  # noqa: E402
from deerflow_extension_developer_knowledge.grounding import GroundingMiddleware  # noqa: E402
from deerflow_extension_developer_knowledge.reranker import DEFAULT_MODEL as DEFAULT_RERANKER_MODEL  # noqa: E402
from deerflow_extension_developer_knowledge.reranker import LocalCrossEncoderReranker  # noqa: E402
from deerflow_extension_developer_knowledge.retrieval_fusion import focused_query_variant, rerank_with_rrf_guardrail  # noqa: E402
from deerflow_extension_developer_knowledge.retrieval_graph import build_bounded_retrieval_graph  # noqa: E402

from deerflow.config.app_config import get_app_config  # noqa: E402
from deerflow.config.tracing_config import get_tracing_config  # noqa: E402
from deerflow.knowledge import RetrievalResult  # noqa: E402
from deerflow.knowledge.sources import format_result  # noqa: E402
from deerflow.models import create_chat_model  # noqa: E402

_CITATION_RE = re.compile(r"\[citation:.*?\]\(#knowledge-source-([a-f0-9]{32})\)")
_ANSWER_RE = re.compile(r"\b(a|an|the)\b", re.IGNORECASE)
_GENERATION_PROMPT_VERSION = "entity-scope-coverage-v2"
_GROUNDING_REVIEW_PROMPT_VERSION = "entity-scope-coverage-v4"
_EVIDENCE_BUDGET_VERSION = "full-chunk-2200-total-12000-v1"
_BM25_CACHE_SCHEMA = 1


def load_sample(path: Path) -> list[dict[str, Any]]:
    """Load a fixed answerable-only JSONL sample without silently dropping rows."""
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    if not rows:
        raise ValueError("The generation sample is empty")
    ids: set[str] = set()
    sources: set[str] = set()
    for row in rows:
        query_id = row.get("query_id")
        contexts = row.get("gold_contexts")
        if not isinstance(query_id, str) or not query_id or query_id in ids:
            raise ValueError("Sample query IDs must be unique non-empty strings")
        if row.get("is_impossible") is not False:
            raise ValueError(f"Sample row {query_id} is not labeled answerable")
        if not isinstance(row.get("question"), str) or not row["question"].strip():
            raise ValueError(f"Sample row {query_id} has an empty question")
        if not isinstance(row.get("reference_answer"), str) or not row["reference_answer"].strip():
            raise ValueError(f"Sample row {query_id} has an empty reference answer")
        if not isinstance(contexts, list) or len(contexts) != 1:
            raise ValueError(f"Sample row {query_id} must have exactly one gold context")
        context = contexts[0]
        if not isinstance(context, dict) or not context.get("filename") or not context.get("text", "").strip():
            raise ValueError(f"Sample row {query_id} has an invalid gold context")
        if context["filename"] in sources:
            raise ValueError("Sample gold source filenames must be unique")
        ids.add(query_id)
        sources.add(context["filename"])
    return rows


def _message_text(content: Any) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return "\n".join(str(item.get("text", "")) if isinstance(item, dict) else str(item) for item in content)
    return str(content)


def normalize_benchmark_response(message: Any, *, model_draft: str, answer_review_tool_name: str) -> dict[str, Any]:
    """Keep a pending approval card distinct from a user-ready final answer."""
    for call in getattr(message, "tool_calls", []) or []:
        if isinstance(call, dict) and call.get("name") == answer_review_tool_name:
            args = call.get("args")
            return {
                "generated_answer": model_draft,
                "delivery_status": "pending_engineer_review",
                "review_request": args if isinstance(args, dict) else {},
            }
    return {
        "generated_answer": _message_text(getattr(message, "content", "")),
        "delivery_status": "ready",
        "review_request": None,
    }


def _token_f1(prediction: str, reference: str) -> float:
    def tokens(value: str) -> list[str]:
        normalized = _ANSWER_RE.sub(" ", value.lower())
        normalized = re.sub(r"[^\w\s]", " ", normalized)
        return normalized.split()

    predicted = Counter(tokens(prediction))
    expected = Counter(tokens(reference))
    common = sum((predicted & expected).values())
    if common == 0:
        return 0.0
    precision = common / sum(predicted.values())
    recall = common / sum(expected.values())
    return 2 * precision * recall / (precision + recall)


def _usage(message: Any) -> dict[str, int | None]:
    usage = getattr(message, "usage_metadata", None) or {}
    return {
        "input_tokens": usage.get("input_tokens"),
        "output_tokens": usage.get("output_tokens"),
        "total_tokens": usage.get("total_tokens"),
    }


def _to_retrieval_result(chunks: list[evaluate.RankedChunk], provider: str) -> RetrievalResult:
    return evaluate._to_retrieval_result(chunks, provider)


def _load_or_build_bm25(
    source_manifest: dict[str, Any],
    cache_root: Path,
    build_index: Any,
) -> tuple[Any, bool, Path]:
    """Reuse a local BM25 snapshot for this exact corpus/chunking configuration."""
    identity = {
        "schema": _BM25_CACHE_SCHEMA,
        "dataset_revision": source_manifest["dataset_revision"],
        "corpus_zip_sha256": source_manifest["corpus_zip_sha256"],
        "chunk_size_tokens": source_manifest["chunk_size_tokens"],
        "chunk_overlap_tokens": source_manifest["chunk_overlap_tokens"],
        "chunk_tokenizer": source_manifest["chunk_tokenizer"],
        "embedding_model": source_manifest["embedding_model"],
        "embedding_revision": source_manifest["embedding_revision"],
        "embedding_max_length": source_manifest["embedding_max_length"],
    }
    cache_key = hashlib.sha256(json.dumps(identity, sort_keys=True).encode("utf-8")).hexdigest()
    cache_path = cache_root / f"bm25-{cache_key}.pkl"
    cache_root.mkdir(parents=True, exist_ok=True)
    try:
        with cache_path.open("rb") as stream:
            cached = pickle.load(stream)
        if isinstance(cached, dict) and cached.get("cache_key") == cache_key and cached.get("index") is not None:
            return cached["index"], True, cache_path
    except (OSError, EOFError, pickle.PickleError, AttributeError, ValueError):
        pass

    index = build_index()
    temporary_path = cache_path.with_suffix(cache_path.suffix + ".tmp")
    with temporary_path.open("wb") as stream:
        pickle.dump({"cache_key": cache_key, "index": index}, stream, protocol=pickle.HIGHEST_PROTOCOL)
    temporary_path.replace(cache_path)
    return index, False, cache_path


def _generation_messages(question: str, evidence: str) -> list[Any]:
    return [
        SystemMessage(
            content=(
                "Answer the technical-support question using only the supplied excerpts. "
                "If they do not support an answer, say the evidence is insufficient. "
                "First identify the product/component, version, platform, error code, configuration name, "
                "and requested action stated in the question; preserve those constraints in the answer. "
                "Use an excerpt only when it addresses this same product/version and problem. "
                "Do not substitute a neighboring product's procedure, merge unrelated incidents, or turn a "
                "possible cause into a confirmed diagnosis. Answer the requested cause or procedure directly, "
                "include all essential supported steps, and state any missing evidence explicitly. "
                "Keep the answer focused and omit related advice that the evidence does not establish. "
                "Cite factual claims only with the exact supplied [citation:...](#knowledge-source-...) links. "
                "Place the citation next to the claim it supports. Do not cite filenames in another format "
                "and do not use outside knowledge."
            )
        ),
        HumanMessage(content=f"Question:\n{question}\n\nRetrieved evidence:\n{evidence}"),
    ]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--retrieval-run", type=Path, required=True)
    parser.add_argument("--sample-file", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--model", default="minimax-m3")
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--max-tokens", type=int, default=1024)
    parser.add_argument("--reranker-fusion-weight", type=float, default=None, help="Enable a local cross-encoder blended into the RRF tail; 0 disables its contribution")
    parser.add_argument("--reranker-preserve-top-k", type=int, default=5, help="Keep this many original RRF results in their original order")
    parser.add_argument("--reranker-device", choices=("auto", "cuda", "cpu"), default="auto")
    parser.add_argument("--reranker-batch-size", type=int, default=8)
    parser.add_argument(
        "--arms",
        nargs="+",
        choices=("dense_direct", "hybrid_rrf_direct", "hybrid_rrf_grounding_guard"),
        default=("dense_direct", "hybrid_rrf_direct", "hybrid_rrf_grounding_guard"),
        help="Answer-generation arms to run; defaults to all three.",
    )
    args = parser.parse_args()

    run_dir = args.retrieval_run.expanduser().resolve()
    sample_path = args.sample_file.expanduser().resolve()
    source_manifest = json.loads((run_dir / "manifest.json").read_text(encoding="utf-8"))
    if source_manifest.get("status") != "complete" or source_manifest.get("index_status") != "complete":
        raise ValueError("The source retrieval run and Qdrant index must both be complete")
    sample = load_sample(sample_path)
    if args.top_k < 1 or args.max_tokens < 1:
        raise ValueError("--top-k and --max-tokens must be positive")
    if args.reranker_fusion_weight is not None:
        if not 0.0 <= args.reranker_fusion_weight <= 1.0:
            raise ValueError("--reranker-fusion-weight must be between 0 and 1")
        if not 0 <= args.reranker_preserve_top_k < args.top_k:
            raise ValueError("--reranker-preserve-top-k must be non-negative and less than --top-k")
        if args.reranker_batch_size < 1:
            raise ValueError("--reranker-batch-size must be positive")

    dataset_root = Path(source_manifest["questions_path"]).parent
    output_root = args.output_root.expanduser().resolve()
    output_root.mkdir(parents=True, exist_ok=True)

    def build_bm25_index():
        docs, _ = evaluate._load_documents(
            Path(source_manifest["corpus_dir"]),
            evaluate._load_rows(Path(source_manifest["questions_path"])),
        )
        nodes = evaluate._build_nodes_for_manifest(source_manifest, docs, dataset_root / "model-cache") if hasattr(evaluate, "_build_nodes_for_manifest") else None
        if nodes is None:
            # Reuse the same tokenizer-aware node construction used by the prior calibration runner.
            from generate_calibration import _build_nodes

            nodes = _build_nodes(source_manifest, docs, dataset_root / "model-cache")
        return evaluate.BM25Index(nodes)

    bm25, bm25_cache_hit, bm25_cache_path = _load_or_build_bm25(
        source_manifest,
        output_root / ".techqa-cache" / "bm25",
        build_bm25_index,
    )

    qdrant = QdrantClient(url=source_manifest["qdrant_url"], timeout=30)
    if not qdrant.collection_exists(source_manifest["qdrant_collection"]):
        qdrant.close()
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
    dense_retriever = dense_index.as_retriever(similarity_top_k=candidate_k, search_params=search_params)

    app_config = get_app_config()
    tracing = get_tracing_config()
    if not tracing.langfuse.is_configured:
        qdrant.close()
        raise RuntimeError("Langfuse is not fully configured; refusing to run untraced model calls")
    model = create_chat_model(args.model, thinking_enabled=False, app_config=app_config, model_overrides={"max_tokens": args.max_tokens})
    grounding_middleware = GroundingMiddleware(model_name=args.model)
    reranker = None
    if args.reranker_fusion_weight is not None:
        reranker_path = evaluate.snapshot_download(
            repo_id=DEFAULT_RERANKER_MODEL,
            revision=evaluate.RERANKER_REVISION,
            cache_dir=str(dataset_root / "model-cache"),
        )
        reranker = LocalCrossEncoderReranker(
            model_name=reranker_path,
            device=args.reranker_device,
            batch_size=args.reranker_batch_size,
        )

    async def hybrid_once(query: str) -> RetrievalResult:
        focused_query = focused_query_variant(query)
        candidates = [
            evaluate._to_retrieval_result(bm25.search(query, candidate_k), "techqa-bm25"),
            evaluate._to_retrieval_result(
                evaluate._ranked_nodes(dense_retriever.retrieve(query)),
                "techqa-bge-m3-qdrant",
            ),
        ]
        if focused_query is not None:
            candidates.append(evaluate._to_retrieval_result(bm25.search(focused_query, candidate_k), "techqa-bm25-focused"))
        fused = evaluate.reciprocal_rank_fusion(
            candidates,
            top_k=candidate_k,
            rrf_k=60,
            query=query,
        )
        if reranker is not None:
            cross_encoder_order = await reranker.rerank(query, fused, top_k=len(fused.hits))
            fused = rerank_with_rrf_guardrail(
                fused,
                cross_encoder_order,
                top_k=len(fused.hits),
                preserve_top_k=args.reranker_preserve_top_k,
                reranker_weight=args.reranker_fusion_weight,
            )
        return fused

    async def graph_search(query: str) -> RetrievalResult:
        return await hybrid_once(query)

    evidence_graph = build_bounded_retrieval_graph(graph_search)
    output_dir = output_root / f"generation-sample-eval-{datetime.now(UTC).strftime('%Y%m%dT%H%M%SZ')}"
    output_dir.mkdir(parents=True, exist_ok=False)
    results_path = output_dir / "generation_cases.jsonl"
    manifest_path = output_dir / "manifest.json"
    manifest = {
        "status": "running",
        "started_at": datetime.now(UTC).isoformat(),
        "source_retrieval_run": str(run_dir),
        "bm25_cache_path": str(bm25_cache_path),
        "bm25_cache_hit": bm25_cache_hit,
        "sample_file": str(sample_path),
        "sample_ids": [row["query_id"] for row in sample],
        "dataset_revision": source_manifest["dataset_revision"],
        "model_profile": args.model,
        "generation_prompt_version": _GENERATION_PROMPT_VERSION,
        "grounding_review_prompt_version": _GROUNDING_REVIEW_PROMPT_VERSION,
        "evidence_budget_version": _EVIDENCE_BUDGET_VERSION,
        "arms": args.arms,
        "questions": len(sample),
        "top_k": args.top_k,
        "reranker_fusion_weight": args.reranker_fusion_weight,
        "reranker_preserve_top_k": args.reranker_preserve_top_k if args.reranker_fusion_weight is not None else None,
        "reranker_model": DEFAULT_RERANKER_MODEL if reranker is not None else None,
        "candidate_k": candidate_k,
        "hnsw_ef": source_manifest.get("qdrant_hnsw_ef", 100),
        "max_output_tokens": args.max_tokens,
        "grounding_guard_review_calls_max": len(sample) if "hybrid_rrf_grounding_guard" in args.arms else 0,
        "planned_generation_calls": len(sample) * len(args.arms),
        "planned_model_calls_max": len(sample) * (len(args.arms) + ("hybrid_rrf_grounding_guard" in args.arms)),
        "engineer_approval_policy": "not_simulated; review cards remain pending and checkpoint resume is covered by integration tests",
        "langfuse_configured": tracing.langfuse.is_configured,
        "results_path": str(results_path),
        "limitations": [
            f"The {len(sample)} selected questions are answerable-only and do not measure abstention.",
            "Token F1 is a lexical diagnostic, not a semantic correctness score.",
            "The grounded arm uses the real DeerFlow bounded retrieval graph and GroundingMiddleware around the same benchmark retrieval functions; it does not run the full Lead Agent tool-selection loop.",
            "Native engineer-review cards are recorded as pending; the benchmark never auto-approves or fabricates engineer decisions.",
        ],
    }
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    generation_calls = 0
    grounding_reviews = 0
    delivery_status_counts: Counter[str] = Counter()
    try:
        with results_path.open("w", encoding="utf-8", newline="\n") as output:
            for sample_row in sample:
                query_id = sample_row["query_id"]
                question = sample_row["question"]
                reference = sample_row["reference_answer"]
                arms = []
                if "dense_direct" in args.arms:
                    dense_chunks = evaluate._ranked_nodes(dense_retriever.retrieve(question))[: args.top_k]
                    arms.append(("dense_direct", dense_chunks, None))
                if "hybrid_rrf_direct" in args.arms:
                    rrf_chunks = evaluate._ranked_nodes_from_result(asyncio.run(hybrid_once(question)))[: args.top_k]
                    arms.append(("hybrid_rrf_direct", rrf_chunks, None))
                if "hybrid_rrf_grounding_guard" in args.arms:
                    bounded_state = asyncio.run(evidence_graph.ainvoke({"query": question, "attempts": 0}))
                    guarded_chunks = evaluate._ranked_nodes_from_result(bounded_state.get("result", RetrievalResult()))[: args.top_k]
                    arms.append(("hybrid_rrf_grounding_guard", guarded_chunks, bounded_state))
                for arm, chunks, graph_state in arms:
                    provider = "techqa-bge-m3-qdrant" if arm == "dense_direct" else "techqa-bm25-bge-m3-rrf"
                    result = _to_retrieval_result(chunks, provider)
                    evidence_text, artifact = format_result(result, max_chars_per_chunk=2200, max_total_chars=12000)
                    source_ids = {source["id"] for source in artifact.get("knowledge_sources", [])}
                    session_id = f"techqa-answerable30-{query_id}-{arm}"
                    started = time.perf_counter()
                    response = model.invoke(
                        _generation_messages(question, evidence_text),
                        config={
                            "run_name": f"TechQA {arm} {query_id}",
                            "metadata": {
                                "langfuse_session_id": session_id,
                                "langfuse_trace_name": f"TechQA {arm} {query_id}",
                                "langfuse_tags": ["techqa", "generation-sample-30", arm] + (["rrf-cross-encoder-tail-fusion"] if reranker is not None else []),
                                "query_id": query_id,
                                "generation_prompt_version": _GENERATION_PROMPT_VERSION,
                                "reranker_fusion_weight": args.reranker_fusion_weight,
                                "reranker_preserve_top_k": args.reranker_preserve_top_k if reranker is not None else None,
                            },
                        },
                    )
                    generation_calls += 1
                    draft = _message_text(response.content)
                    final_answer = draft
                    grounding_outcome = None
                    grounding_latency_ms = None
                    delivery_status = "ready"
                    review_request = None
                    if arm == "hybrid_rrf_grounding_guard":
                        tool_message = ToolMessage(
                            name="knowledge_search",
                            tool_call_id=f"search-{query_id}",
                            content=evidence_text,
                            artifact=artifact,
                        )
                        runtime = SimpleNamespace(
                            context={"app_config": app_config},
                            config={
                                "metadata": {
                                    "langfuse_session_id": session_id,
                                    "langfuse_trace_name": f"TechQA grounding review {query_id}",
                                    "langfuse_tags": ["techqa", "generation-sample-30", arm],
                                    "query_id": query_id,
                                    "grounding_review_prompt_version": _GROUNDING_REVIEW_PROMPT_VERSION,
                                }
                            },
                        )
                        review_started = time.perf_counter()
                        reviewed = asyncio.run(
                            grounding_middleware.aafter_model(
                                {"messages": [HumanMessage(content=question), tool_message, AIMessage(content=draft)]},
                                runtime,
                            )
                        )
                        grounding_latency_ms = round((time.perf_counter() - review_started) * 1000, 2)
                        grounding_reviews += 1
                        if reviewed and reviewed.get("messages"):
                            final_message = reviewed["messages"][0]
                            normalized = normalize_benchmark_response(
                                final_message,
                                model_draft=draft,
                                answer_review_tool_name=grounding_middleware.answer_review_tool_name,
                            )
                            final_answer = normalized["generated_answer"]
                            delivery_status = normalized["delivery_status"]
                            review_request = normalized["review_request"]
                            grounding_outcome = final_message.additional_kwargs.get("deerflow_grounding_outcome")
                    delivery_status_counts[delivery_status] += 1
                    citations = set(_CITATION_RE.findall(final_answer))
                    retrieval_sources = [chunk.path for chunk in chunks]
                    gold_sources = {context["filename"] for context in sample_row["gold_contexts"]}
                    row = {
                        "query_id": query_id,
                        "arm": arm,
                        "generation_prompt_version": _GENERATION_PROMPT_VERSION,
                        "evidence_budget_version": _EVIDENCE_BUDGET_VERSION,
                        "grounding_review_prompt_version": _GROUNDING_REVIEW_PROMPT_VERSION if arm == "hybrid_rrf_grounding_guard" else None,
                        "question": question,
                        "reference_answer": reference,
                        "retrieved_sources": retrieval_sources,
                        "generation_context_top_k": args.top_k,
                        "gold_document_in_generation_context": bool(set(retrieval_sources) & gold_sources),
                        "generation_source_ids": sorted(source_ids),
                        "citation_ids": sorted(citations),
                        "citations_valid": bool(citations) and citations.issubset(source_ids),
                        "draft_answer": draft,
                        "generated_answer": final_answer,
                        "delivery_status": delivery_status,
                        "answer_is_final": delivery_status == "ready",
                        "review_request": review_request,
                        "token_f1_diagnostic": round(_token_f1(final_answer, reference), 4),
                        "generation_latency_ms": round((time.perf_counter() - started) * 1000, 2),
                        "grounding_latency_ms": grounding_latency_ms,
                        "grounding_outcome": grounding_outcome,
                        "retrieval_attempts": graph_state.get("attempts") if graph_state else 1,
                        "evidence_status": graph_state.get("evidence_status") if graph_state else None,
                        "retry_reason": graph_state.get("retry_reason") if graph_state else None,
                        "missing_query_anchors": graph_state.get("missing_query_anchors") if graph_state else None,
                        "generation_usage": _usage(response),
                        "langfuse_session_id": session_id,
                    }
                    output.write(json.dumps(row, ensure_ascii=False) + "\n")
                    output.flush()
                    progress = {
                        "query_id": query_id,
                        "arm": arm,
                        "token_f1_diagnostic": row["token_f1_diagnostic"],
                        "grounding_outcome": grounding_outcome,
                        "generation_usage": row["generation_usage"],
                        "latency_ms": row["generation_latency_ms"],
                    }
                    print(json.dumps(progress, ensure_ascii=False))

        from langfuse import get_client

        get_client().flush()
        manifest.update(
            {
                "status": "complete",
                "completed_at": datetime.now(UTC).isoformat(),
                "completed_generation_calls": generation_calls,
                "completed_grounding_reviews": grounding_reviews,
                "delivery_status_counts": dict(delivery_status_counts),
                "langfuse_flushed": True,
            }
        )
        manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        print(f"Completed sample generation evaluation: {output_dir}")
        return 0
    except BaseException as exc:
        manifest.update(
            {
                "status": "incomplete",
                "stopped_at": datetime.now(UTC).isoformat(),
                "completed_generation_calls": generation_calls,
                "completed_grounding_reviews": grounding_reviews,
                "delivery_status_counts": dict(delivery_status_counts),
                "error_type": type(exc).__name__,
            }
        )
        manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        raise
    finally:
        qdrant.close()


if __name__ == "__main__":
    raise SystemExit(main())

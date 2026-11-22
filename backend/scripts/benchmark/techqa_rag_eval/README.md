# TechQA retrieval ablation

Run the offline retrieval benchmark over the NVIDIA TechQA-RAG-Eval questions
and corpus. The benchmark never calls a generation API. It compares the
extension's BM25 implementation, LlamaIndex/Qdrant, and source-document-level
BM25+dense RRF with the same LlamaIndex `SentenceSplitter` chunks:

1. BM25, one retrieval pass
2. BM25, bounded retry
3. BGE-M3/Qdrant, one retrieval pass
4. BGE-M3/Qdrant, bounded retry
5. BM25+BGE-M3/Qdrant RRF, one retrieval pass
6. BM25+BGE-M3/Qdrant RRF, bounded retry

The bounded workflow is the production graph in
`examples/deerflow-extension-developer-knowledge/deerflow_extension_developer_knowledge/retrieval_graph.py`.
It retries once only when the retriever returns no citable excerpts. That gate
does not determine semantic answer support.

## Inputs

Keep dataset assets and run outputs outside the Git checkout. For the pinned
revision, the expected local files are:

```text
%LOCALAPPDATA%\deerflow-benchmark-cache\TechQA-RAG-Eval\0b5bbc84b7f07d6d09d063130e90b716d8d4a32a\corpus.zip
%LOCALAPPDATA%\deerflow-benchmark-cache\TechQA-RAG-Eval\0b5bbc84b7f07d6d09d063130e90b716d8d4a32a\train-rows-dataset-viewer.json
```

Extract the corpus to the adjacent `work\corpus` directory. The runner validates
the pinned revision, question IDs, context filename mapping, archive safety and
file hashes before indexing. It never downloads dataset files.

## Run

From the repository root:

```powershell
uv run --no-sync --project backend python backend/scripts/benchmark/techqa_rag_eval/evaluate.py
```

The runner uses `http://127.0.0.1:6333` and creates a unique collection per run.
It refuses to overwrite an existing collection. A completed collection and all
run artifacts must be archived before any cleanup; if an index or run stops
early, keep its collection and files and treat that run as incomplete.

For the tokenizer-aware comparison, use a larger candidate pool, enable the
local reranker, and skip bounded-retry arms because the earlier full benchmark
showed that the retry gate never activates:

```powershell
uv run --no-sync --project backend python backend/scripts/benchmark/techqa_rag_eval/evaluate.py `
  --run-id techqa-bge-tokenizer-final-20261121 `
  --output-root C:\dev\deerflow-benchmark-results\techqa-final-20261121 `
  --collection techqa_0b5bbc84_bge_tokenizer_final_20261121 `
  --device cuda --batch-size 2 --insert-batch-size 256 `
  --chunk-size 512 --chunk-overlap 64 --chunk-tokenizer bge `
  --top-k 10 --candidate-k 50 --hnsw-ef 100 `
  --rerank --reranker-device auto --reranker-batch-size 8 `
  --single-pass-only
```

This compares BM25, dense, RRF, and RRF followed by the pinned local
cross-encoder. Each arm reports final top-k metrics and candidate-pool
gold-document recall separately. `--exact-search` and a different `--hnsw-ef`
can be tested in later read-only runs against the same collection; they do not
rebuild or mutate vectors. The full TechQA train split is a comparative
benchmark result, not a hidden held-out test score.

An incomplete dense run can be resumed with its original run ID. Resume scrolls
the existing collection's point IDs, validates them against the deterministic
chunk IDs for the pinned corpus, embeds only missing chunks, and then reruns all
910 retrieval questions. Do not resume a run whose dataset, chunking settings,
or model configuration differs from its manifest. For the paused v4 run:

```powershell
uv run --no-sync --project backend python backend/scripts/benchmark/techqa_rag_eval/evaluate.py `
  --resume-run-id techqa-dense-v4-20261118 `
  --device cuda --batch-size 8 --insert-batch-size 2048
```

Model weights for the pinned BAAI/bge-m3 revision
`5617a9f61b028005a4858fdac845db406aefb181` are downloaded to the external
benchmark cache if missing. BGE-M3 embeddings run locally on CUDA when
available, otherwise CPU. Generation APIs are not called.

New indexes count chunks with the pinned BGE-M3 tokenizer, including special
tokens, and require `chunk_size <= embedding_max_length`. To run retrieval
against an already completed collection without changing its vectors, pass
`--reuse-collection --collection <name>`. The runner verifies every
deterministic chunk ID before querying. The old v4 collection used LlamaIndex's
default tokenizer; reproduce its exact chunks with
`--chunk-tokenizer llamaindex-default` when reading v4.

To compare source-document-level RRF against the archived v4 baseline without
rebuilding or modifying the v4 collection:

```powershell
uv run --no-sync --project backend python backend/scripts/benchmark/techqa_rag_eval/evaluate.py `
  --run-id techqa-hybrid-rrf-v1-20261119 `
  --output-root C:\dev\deerflow-benchmark-results\techqa-v4-20261118 `
  --collection techqa_0b5bbc84_techqa_dense_v4_20261118 `
  --reuse-collection --chunk-tokenizer llamaindex-default
```

This run reads the existing 74,564-point collection and writes a separate
archive; it does not create another index. The v4 chunk-length audit is stored
outside the repository beside the run archive as `chunk-audit-v4.json`.

## Outputs

Each run writes an external `manifest.json`, `retrieval_cases.jsonl`, and
`summary.json`. Case rows contain benchmark IDs, result ranks, candidate/final
source filenames, scores, candidate recall, latency and retry count, but not
questions, answers or document text.
The summary reports Recall@k, MRR@k and nDCG@k on answerable questions only,
plus run-level latency and retry statistics. Impossible questions are run and
retained as cases but are not counted as retrieval misses because they have no
gold evidence. Relevance is measured at the source-document level: overlapping
chunks from one gold file count once.

To rebuild the summary from a completed run's preserved per-query records:

```powershell
uv run --no-sync --project backend python backend/scripts/benchmark/techqa_rag_eval/recompute_summary.py `
  "$env:LOCALAPPDATA\deerflow-benchmark-cache\TechQA-RAG-Eval\0b5bbc84b7f07d6d09d063130e90b716d8d4a32a\runs\<completed-run-id>"
```

## MiniMax answer calibration

After a complete retrieval run, an optional, deliberately small generation
calibration selects one answerable question where BM25 and dense ranks differ
and one impossible question. It compares no context, BM25, hybrid RRF and,
when enabled in the source run, hybrid plus cross-encoder reranking (8 MiniMax
calls for two questions). The configured Langfuse project is required; the
runner saves one session per question/arm, token usage, latency, retrieved
filenames and generated/reference answers. It reconstructs the exact tokenizer
and Qdrant search settings from the retrieval manifest. This small sample is
for human inspection of answer behavior and trace quality, not a statistically
meaningful TechQA generation score. Model calls default to at most 768 output
tokens each; use `--max-tokens` to set another cap.

```powershell
uv run --no-sync --project backend python backend/scripts/benchmark/techqa_rag_eval/generate_calibration.py `
  --retrieval-run "C:\dev\deerflow-benchmark-results\techqa-final-20261121\techqa-bge-tokenizer-final-20261121" `
  --output-root C:\dev\deerflow-benchmark-results\techqa-final-20261121 `
  --max-tokens 768
```

The generated run is stored beside the retrieval run under a separate
`generation-calibration-*` directory. Do not publish its outputs as benchmark
scores without a larger fixed sample and a defined answer scorer.

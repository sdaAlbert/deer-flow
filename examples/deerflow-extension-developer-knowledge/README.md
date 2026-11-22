# LlamaIndex developer knowledge search

A read-only DeerFlow knowledge provider that indexes selected DeerFlow source
with LlamaIndex, local Hugging Face embeddings and Qdrant. The existing
`knowledge_search` tool returns ranked excerpts with repository-relative paths.
Embedding runs locally; answer generation still uses DeerFlow's configured LLM.

The extension also keeps BM25 as a lexical baseline. Choose the retrieval
implementation with `retrieval_backend` and the graph path with `retrieval_mode`;
this package does not create a second Agent. DeerFlow's LangGraph `lead_agent`
calls `knowledge_search` and receives evidence for its existing answer flow.

The example now includes an optional DeerFlow-native repository investigation
workflow: a public Skill, read-only specialist subagents, host-enforced approval
for shell commands, and the existing thread checkpoint for resuming after user
approval. See [WORKFLOW_ACCEPTANCE.md](WORKFLOW_ACCEPTANCE.md) and merge
[workflow-config.example.yaml](workflow-config.example.yaml) into the operator's
`config.yaml`. The snippet is intentionally separate from extension config
because approval and checkpoint policy belong to the Gateway operator.

The extension also registers `prepare_customer_reply`. When the Lead Agent is
asked to prepare a customer response, the support engineer can review the full
draft in DeerFlow's native tool approval card, edit it, approve it, or reject it.
The approval middleware pauses the same Lead Agent thread and resumes from its
checkpoint. The tool returns the approved text for the engineer to send; it does
not send email or chat. To enforce this gate, merge the workflow config's
`hitl_approval.always_ask_tools` entry and keep `hitl_approval.enabled: true`.
The extension tool name is stable: `ext_deerflow_developer_k_prepare_customer_reply_be21c8921077`.

When `retrieval_mode` is `bounded_retry` (the default), the provider runs a small,
stateless LangGraph graph: retrieve once, check for a non-empty excerpt with a
source, and check whether exact technical identifiers in the query (such as CVE,
ORA, or APAR-style IDs) appear in the returned titles or excerpts. If evidence
is unusable, a configured score is too low, or an identifier is missing, it
retries once with a targeted query that puts missing identifiers first and
removes conversational filler. If the second attempt still fails these checks,
the provider returns an empty result and DeerFlow's knowledge tool tells the
Agent that no relevant content was found. Exact identifier presence is a useful
recall safeguard, but it does not judge semantic relevance or prove that an
excerpt supports the answer. No model call is used for the check or retry.

Set `retrieval_mode: single_pass` to disable the graph and run a single retrieval.
This is the ablation setting for measuring whether the bounded retry helps. The
graph is invoked inside the extension's provider; it does not add a node to or
change DeerFlow's core `lead_agent` graph.

## Install

From the DeerFlow checkout root:

```sh
make extension-install SOURCE="$(pwd)/examples/deerflow-extension-developer-knowledge"
```

The extension manager installs a deployable snapshot and adds a `plugins:`
entry to `config.yaml`. Start local Qdrant first. The named volume keeps its
data outside the repository, and both ports bind only to loopback:

```powershell
docker volume create deerflow_developer_knowledge_qdrant
docker run -d --name deerflow-developer-knowledge-qdrant `
  -p 127.0.0.1:6333:6333 -p 127.0.0.1:6334:6334 `
  -v deerflow_developer_knowledge_qdrant:/qdrant/storage `
  qdrant/qdrant:v1.20.2
```

Configure the plugin to index a narrow corpus: DeerFlow guides and backend docs,
Lead Agent code, middleware, tools, knowledge/extensions code, and a few
knowledge-related tests/examples. This avoids embedding the entire repository.
For Windows:

```yaml
plugins:
  - name: developer-knowledge
    package: deerflow-extension-developer-knowledge
    use: deerflow_extension_developer_knowledge:install
    enabled: true
    required: true
    config:
      corpus_path: C:/dev/BACKEND/bytedance/deer-flow
      retrieval_backend: llamaindex
      retrieval_mode: bounded_retry
      # Set only after calibrating on labeled queries; leave unset initially.
      # minimum_similarity_score: 0.68
      grounding_guard_enabled: false
      include_paths:
        - docs/guide
        - backend/docs
        - backend/packages/harness/deerflow/agents/lead_agent
        - backend/packages/harness/deerflow/agents/middlewares
        - backend/packages/harness/deerflow/tools
        - backend/packages/harness/deerflow/knowledge
        - backend/packages/harness/deerflow/extensions
        - backend/packages/harness/deerflow/config/tool_config.py
        - backend/packages/harness/deerflow/config/app_config.py
        - backend/tests/test_knowledge_contract.py
        - backend/tests/test_knowledge_citation_budget.py
        - backend/tests/test_ragflow_tools.py
        - examples/deerflow-extension-knowledge
        - config.example.yaml
      chunk_size: 512
      chunk_overlap: 64
      max_results: 5
      qdrant_url: http://127.0.0.1:6333
      collection_name: deerflow_developer_knowledge
      embedding_model: BAAI/bge-m3
      embedding_device: auto
      embedding_batch_size: 2
      embedding_max_length: 512
```

To try hybrid retrieval, change the backend to `hybrid_rrf` and optionally set
`hybrid_candidate_count` (1–100) and `rrf_k` (default 60). The provider queries
the local BM25 and LlamaIndex/Qdrant retrievers, fuses ranks by source path,
and keeps one best-ranked excerpt per source. It does not require another
embedding model or collection. The similarity threshold is not supported in
hybrid mode because BM25 and vector similarity scores use different scales.

To rerank the fused candidate pool with a local cross-encoder, install the
optional dependency into the same Python environment used by the Gateway:

```powershell
Set-Location examples/deerflow-extension-developer-knowledge
uv pip install --python ..\..\backend\.venv\Scripts\python.exe ".[reranker]"
```

Then configure hybrid retrieval:

```yaml
retrieval_backend: hybrid_rrf
max_results: 10
hybrid_candidate_count: 50
reranker_enabled: true
reranker_model: cross-encoder/ms-marco-MiniLM-L-6-v2
reranker_device: auto # auto, cuda, or cpu
reranker_batch_size: 8
reranker_max_length: 512
# Leave unset until calibrated on labeled development questions.
# minimum_reranker_score: 0.70
```

On first use, the model weights are downloaded to the Hugging Face cache unless
already present. `auto` selects CUDA only when PyTorch sees at least 1.5 GiB of
free GPU memory when loading the reranker, and CPU otherwise. This accounts for
the embedding model that may already be resident on the GPU. For a 4 GB laptop
GPU, MiniLM and a batch size of 8 with 50 candidates are a reasonable starting
point; lower the batch size to 4 or 2 if the shared GPU is under memory
pressure. The reranker adds no hosted model API call. Scores are
sigmoid-transformed model logits for ranking and optional thresholding; they
are not calibrated probabilities that an answer is correct.

Merge these entries with existing settings, replacing any current
`knowledge_search` entry instead of adding a duplicate:

```yaml
knowledge_base:
  enabled: true

tool_groups:
  - name: knowledge

tools:
  - name: knowledge_search
    group: knowledge
    use: deerflow.knowledge.tools:knowledge_search_tool
    provider: deerflow-developer-knowledge
```

Build the index once before restarting Gateway:

```powershell
uv run --no-sync --project backend deerflow-developer-knowledge-index
```

After editing the selected source files, rebuild with
`uv run --no-sync --project backend deerflow-developer-knowledge-index --recreate`. This deletes
only the configured collection for this extension. Then restart Gateway and ask
a repository question; check that the citations point to the expected relative
file paths.

## Retrieval behavior

- Reads UTF-8 Markdown, reStructuredText, text, Python, YAML, TOML, and JSON
  files under the configured corpus paths. Files above 1 MB, unreadable files,
  and symlinks are skipped. Credentials and local runtime config files are
  excluded.
- LlamaIndex's `SentenceSplitter` makes overlapping chunks using the selected
  embedding model's tokenizer, including special tokens, so each chunk fits
  `embedding_max_length`. A local Hugging Face embedding model creates vectors,
  which LlamaIndex stores and retrieves through Qdrant. Source path metadata is
  retained for citations.
- `embedding_device: auto` uses CUDA when the installed PyTorch build can access
  a compatible GPU, and CPU otherwise. Batch size 2 and maximum sequence length
  512 are conservative defaults for GPUs with limited VRAM.
- Set `retrieval_backend: bm25` to run the zero-embedding-cost lexical baseline.
- Set `retrieval_backend: hybrid_rrf` to fuse BM25 and dense ranks by source
  path. Set `hybrid_candidate_count` independently of `max_results` to let RRF
  preserve a wider candidate pool. The hybrid result contains one excerpt per
  file to avoid duplicate chunks crowding the evidence list.
- Set `reranker_enabled: true` only with `retrieval_backend: hybrid_rrf` to
  apply a local cross-encoder after RRF and before evidence assessment. The
  reranker can reorder candidates it receives but cannot recover documents
  absent from the BM25/dense candidate pool. `minimum_reranker_score` is
  optional and should remain unset until calibrated; below-threshold evidence
  triggers the graph's single deterministic query-cleanup retry, then returns
  empty if evidence remains insufficient.
- Set `retrieval_mode: single_pass` to compare against the bounded-retry graph.
- For the LlamaIndex backend, `minimum_similarity_score` can make the bounded
  retrieval graph treat low-scoring results as insufficient and try one
  compacted query. Similarity scores depend on the model and corpus; leave this
  unset until calibrated on labeled queries. It is not a semantic proof that a
  chunk answers the question.
- Set `grounding_guard_enabled: true` to enable the optional lead-agent
  post-generation grounding reviewer. It validates citations against evidence
  returned in the current turn, asks the configured model to check factual
  claims, and permits one grounded rewrite. It makes one additional model call
  per knowledge-backed final answer; malformed, unsupported, or unverifiable
  answers fail closed to a short abstention. Keep it disabled for cost-sensitive
  runs until you explicitly want this behavior.
- Empty retrieval returns no evidence. Without the optional grounding guard,
  final abstention still depends on the Agent following the tool instructions.
- The knowledge tool instructs the Agent to use only claims supported by
  returned excerpts and to say when evidence is insufficient. This instruction
  is paired with the optional post-generation reviewer above; without that
  setting, the grounding instruction alone is not enforcement.

## Langfuse trace fields

When DeerFlow Langfuse tracing is enabled, the existing Lead Agent trace can
show the `knowledge_search` tool call and its nested
`developer_knowledge_retrieval` retriever observation. The observation records
the query, backend, mode, top-k, returned source IDs/titles/scores, hit count,
attempt count, final evidence status, first retry reason, missing exact query
identifiers, and hybrid candidate pool size. Hybrid retrieval adds nested BM25
and dense retriever observations, so the fused result can be compared with each
channel in the same trace.

With reranking enabled, the retrieval trace contains a nested
`developer_knowledge_cross_encoder_rerank` span with the selected model/device,
candidate count, output source IDs/titles/scores, and duration. It omits passage
text. With `grounding_guard_enabled: true`, the final turn also contains a
`rag_grounding_guard` span and the `rag_grounding_review` model generation
inside it. The guard span records the draft, source identifiers/titles and
excerpt lengths, then the outcome (`grounded`, `repaired_once`, or a fail-closed
reason) and final answer. It does not copy retrieved excerpt text into the
span. In Langfuse, open the trace for a knowledge-backed conversation and
expand its observation tree: retrieval is before the final answer, while the
grounding span and reviewer generation appear around the final-answer check.

Local embedding and local Qdrant do not incur hosted embedding charges. The
embedding weights use local disk, GPU/CPU memory and compute time. Answer
generation still uses the model configured in DeerFlow.

## LangGraph retrieval flow

```mermaid
flowchart LR
    A[Start with query] --> B[Retrieve]
    B --> R[RRF merge and deduplicate]
    R --> X{Cross-encoder enabled?}
    X -- yes --> X2[Rerank candidate pool]
    X -- no --> C{Evidence gate}
    X2 --> C
    C -- sufficient --> D[Return evidence to lead agent]
    C -- insufficient, first attempt --> E[Remove conversational filler]
    E --> B
    C -- insufficient after retry --> F[Return empty result]
```

The retry is deterministic and bounded so it adds no LLM cost and cannot loop.
The single-pass mode keeps a direct baseline for an ablation. Neither mode
decides answer correctness; TechQA gold answers and evidence are used for that
evaluation.

The configured corpus is visible to the Agent. Point it only at files safe to
send to the model; the exclusion list reduces accidental inclusion but is not a
general-purpose secret scanner or an authorization boundary.

## Offline checks

From the backend directory:

```sh
uv run pytest tests/test_developer_knowledge_extension.py -q
uv run --project . --no-sync python ../scripts/check_extension.py ../examples/deerflow-extension-developer-knowledge
```

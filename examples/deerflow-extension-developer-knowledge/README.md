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

When `grounding_guard_enabled: true`, the post-generation reviewer checks
product/version alignment, whether the core request was answered, and citation
support. A supported answer that still cannot resolve the requested version,
cause, or fix is routed through `request_answer_review`; DeerFlow's native
tool approval card presents the question, draft, review reason, and retrieved
evidence in the chat. The engineer can edit, approve, or reject the draft. The
approval middleware pauses the Lead Agent thread and resumes from its
checkpoint. An approved or edited answer is returned verbatim; a rejected draft
is not presented as verified. This tool never sends a message externally.
Configure `hitl_approval.always_ask_tools` with
`ext_deerflow_developer_k_request_answer_review_c42802f7f6b4` and keep
`hitl_approval.enabled: true`.

The extension also registers `prepare_customer_reply` for the separate case
where an engineer explicitly asks to review a customer-facing response. It
uses the same native approval card but is not the automatic uncertain-answer
path; it returns the approved text for the engineer to send and does not send
email or chat. Its stable tool name is
`ext_deerflow_developer_k_prepare_customer_reply_be21c8921077`.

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
      # Runs an LLM evidence review after knowledge-backed answers and routes
      # uncertain drafts to the native DeerFlow approval card.
      grounding_guard_enabled: true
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
`hybrid_candidate_count` (1–100) and `rrf_k` (default 60). The provider runs
BM25 and LlamaIndex/Qdrant retrieval on the full question, then adds one extra
BM25 search for a focused variant made from its first line plus short technical
identifiers such as versions and error codes. These ranks are fused by source
path. For the top three sources it keeps the highest-ranked excerpt and can
append one query-relevant sibling excerpt from the same source. This does not
require another embedding model or collection. The similarity threshold is not
supported in hybrid mode because BM25 and vector similarity scores use
different scales.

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
reranker_fusion_weight: 0.25
reranker_preserve_top_k: 5
# Leave unset until calibrated on labeled development questions.
# minimum_reranker_score: 0.70
```

The reranker scores the full RRF candidate pool. The default fusion keeps the
first five RRF results in place and uses a weighted reciprocal-rank score to
reorder the remaining candidates. Set `max_results` above
`reranker_preserve_top_k` (10 is a useful evaluation setting) for the reordered
tail to enter the evidence context. This guardrail avoids replacing the entire
RRF ranking with the generic cross-encoder ranking.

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
  preserve a wider candidate pool. Hybrid search also tries a BM25-focused query
  made from the issue's first line and short exact technical identifiers. A
  read-only Dense pilot on the failure subset showed that adding a second Dense
  query could hurt as well as help ranking. The final
  evidence keeps one ranked source per file and may attach one sibling passage
  for each of the top three sources, preserving source attribution while
  reducing the chance that a single incomplete chunk hides the answer.
- Set `reranker_enabled: true` only with `retrieval_backend: hybrid_rrf` to
  apply a local cross-encoder after RRF and before evidence assessment. The
  default rank fusion preserves the RRF prefix and only reorders its tail. The
  reranker can reorder candidates it receives but cannot recover documents
  absent from the BM25/dense candidate pool. `reranker_fusion_weight` controls
  its rank contribution (0–1), while `reranker_preserve_top_k` sets the stable
  RRF prefix. `minimum_reranker_score` is optional and should remain unset until
  calibrated; below-threshold evidence triggers the graph's single deterministic
  query-cleanup retry, then returns empty if evidence remains insufficient.
- Set `retrieval_mode: single_pass` to compare against the bounded-retry graph.
- For the LlamaIndex backend, `minimum_similarity_score` can make the bounded
  retrieval graph treat low-scoring results as insufficient and try one
  compacted query. Similarity scores depend on the model and corpus; leave this
  unset until calibrated on labeled queries. It is not a semantic proof that a
  chunk answers the question.
- Set `grounding_guard_enabled: true` to enable the optional lead-agent
  post-generation grounding reviewer. It validates citations against evidence
  returned in the current turn, asks the configured model to check factual
  claims, and permits one grounded rewrite. If the reviewer cannot verify the
  answer, the middleware submits the question, draft, reason, and retrieved
  excerpts through the native `request_answer_review` approval card. The engineer
  can edit, approve, or reject; approved text resumes in the same thread. It
  makes up to one additional model call per knowledge-backed answer, plus an
  approval pause when needed. Keep it disabled for cost-sensitive runs until
  you explicitly want this behavior.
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

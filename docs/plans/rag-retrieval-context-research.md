# RAG 检索排序与证据上下文：公开做法及本项目取舍

日期：2026-11-23

## 当前失败面

固定 30 题的人工快速复核把 12 题标为实质问题。其中约 6 题的 gold 文档没进入生成 Top 5；另约 6 题虽然 gold 文档在 Top 5，最终证据仍缺关键步骤、参数、版本或问题适配性。这两类问题要分开量：source Recall@5 衡量文档是否出现，证据完整性与答案审阅衡量出现的文档是否真的包含所需事实。

## 可借鉴的公开做法

1. **用词法和向量召回互补，并做排序融合。** Anthropic 对技术标识符举例说明 BM25 能补语义向量的精确词匹配；其 Contextual Retrieval 流程也是 BM25 与 embedding 分别召回，再去重和融合。适合保留本项目的 BM25 + BGE-M3 + RRF 主干，不应因为一轮 Cross-Encoder 的小样本表现就删掉 BM25。[Anthropic：Contextual Retrieval](https://www.anthropic.com/research/contextual-retrieval)
2. **重排是检索后的步骤，不要求重建向量索引。** LlamaIndex 将 node postprocessor 定义为检索后、合成回答前的排序、过滤或转换层；其 reranker 可接收已有候选与 query 后重排。Cohere 也明确说明 rerank 能叠加在既有 keyword/vector/hybrid search 上、无需 re-index。对本项目，先调整候选排序/上下文选择，不重算 BGE 向量是合理路径。[LlamaIndex：Node Postprocessors](https://developers.llamaindex.ai/python/framework/module_guides/querying/node_postprocessors/node_postprocessors/)，[Cohere：Rerank](https://docs.cohere.com/docs/rerank)
3. **检索小块，生成时补上下文。** LlamaIndex 的 `PrevNextNodePostprocessor` 根据节点关系取前后节点；`AutoMergingRetriever` 则在多个子块命中同一父节点时合并父块。前者适合给命中 chunk 补邻近段落；后者依赖预先构造并存储 parent-child hierarchy，意味着本项目当前 Qdrant 数据不含该结构时需要另建 docstore/索引。[LlamaIndex：Node Postprocessors](https://developers.llamaindex.ai/python/framework/module_guides/querying/node_postprocessors/node_postprocessors/)，[LlamaIndex：Auto Merging Retriever](https://developers.llamaindex.ai/python/framework/integrations/retrievers/auto_merging_retriever/)，[LlamaIndex：Node Parser Modules](https://developers.llamaindex.ai/python/framework/module_guides/loading/node_parsers/modules/)
4. **按问题选择证据，而不是一味扩大 prompt。** Anthropic 报告其测试中从 Top 5/10 扩到 Top 20 帮助了 Recall，但也提醒更多上下文会分散模型注意力；其重排实验用宽候选再缩到较小的最终上下文。这支持“候选集稍宽、最终证据精排并受 token budget 限制”，不支持无上限追加同文档 chunk。[Anthropic：Contextual Retrieval](https://www.anthropic.com/research/contextual-retrieval)
5. **技术问答要检查标识符与证据完整性。** LlamaIndex 官方列出关键词过滤、cross-encoder、LLM rerank 等 postprocessor；当前 MS MARCO MiniLM reranker 是速度优先的通用候选，可将 Qwen3-Reranker-0.6B 作为本地、免 API 的待评选项，但官方描述不等于它会在 TechQA 上更好。需在失败子集上看 Recall@5、关键标识符覆盖和延迟，再决定是否启用。[LlamaIndex：Node Postprocessors](https://developers.llamaindex.ai/python/framework/module_guides/querying/node_postprocessors/node_postprocessors/)

## 本项目建议

- **短期，不重建 Qdrant：** 保留 BM25 + Dense + RRF。先在候选池中对 chunk 本身做 query-aware rerank；根据版本号、错误码、产品名等明确锚点加精确匹配特征，避免只按文档去重后丢掉同文档的答案段。对进入最终 Top 5 的来源，最多补少量同文档候选片段，并限制总上下文 token 数；主段与补充段共享同一个可验证来源。
- **排序需有护栏：** 不用未经 TechQA 验证的 Cross-Encoder 分数替换 RRF 头部。候选文档排序和同文档片段选择分开做，避免 passage rerank 把 source Recall@5 的提升混淆掉。
- **阶段指标分开记：** 对失败 12 题分别记录：gold source 是否进入 Top 50、Top 10、Top 5；所选片段是否出现 reference answer 的关键步骤/值/版本；引用是否有效；人工判定答案是否切题、完整且有据。Token F1 只留作词面诊断，不作为准确率。
- **暂缓需要重建的方案：** Anthropic 的 Contextual Embeddings/Contextual BM25 要对每个 chunk 加上下文后重建对应 embedding/BM25 表征；LlamaIndex AutoMerging 需要 parent-child 节点层级和 docstore。都可作为独立后续实验，但不应混进当前低成本失败题迭代。
- **商业 rerank 暂不直接接入：** Cohere Context Focus 可从文档中返回相关 span，但需要 API；当前阶段优先用已有本地候选片段实现并评测，避免额外调用成本和部署依赖。

## 只读失败题探针（2026-11-23）

先对 12 个 bad case 复用现有 Qdrant collection，只比较原始 Dense 与“原始 Dense + 聚焦标题/锚点 Dense，再做 RRF”。没有重建或写入向量。结果是 Dense 的 gold 文档 Top 5 从 6/12 降为 5/12；聚焦查询让 2 题名次前进、4 题后退。聚焦标题能帮 `TRAIN_Q287`，但长错误栈也会把 `TRAIN_Q254` 的聚焦查询扩成大量日志 token。故不把第二路 Dense 默认加入生产召回；代码改为仅对 BM25 增加短标题/技术标识符查询，以利用词法检索的精确匹配优势，同时避免给 Dense 增加噪声 query。这个 BM25-only 变体尚未通过同一失败集完整重测，不能宣称提升。

诊断归档：`C:\dev\deerflow-benchmark-results\techqa-final-20261121\focused-query-dense-diagnostic-failure12-20261123.json`。

以上公开方案的论文/厂商指标不能直接当作本项目预期提升；最后仍需用同一固定失败题和生成样本做消融比较。

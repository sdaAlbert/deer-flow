# TechQA 最终检索与生成校准记录（2026-11-21）

## 本次运行

- 数据：NVIDIA TechQA-RAG-Eval 固定 revision `0b5bbc84b7f07d6d09d063130e90b716d8d4a32a`，完整 train split，910 题（610 可回答、300 标记为不可回答）。这是公开开发集比较，不是隐藏 held-out 测试分数。
- 修正切分：BGE-M3 tokenizer 计数，chunk size 512、overlap 64；28,481 篇文档产生 85,236 chunks，最长 488 tokens，没有超过模型 512-token 上限的 chunk。
- 向量库：Docker Qdrant 新 collection `techqa_0b5bbc84_bge_tokenizer_final_20261121`；HNSW `ef=100`，dense/RRF 候选池 50，最终 top-10。v4 collection 未修改。
- 完整结果、manifest、逐题记录：`C:\dev\deerflow-benchmark-results\techqa-final-20261121\techqa-bge-tokenizer-final-20261121`。

## 可回答题的检索指标

指标单位为“是否至少命中一个该题标注的 gold source document”，分母 610。延迟是本机本轮运行值，不代表线上服务 SLA。

| 检索方案 | Candidate Recall@50 | Recall@10 | MRR@10 | nDCG@10 | p50 / p95 延迟 |
|---|---:|---:|---:|---:|---:|
| BM25 | 0.8049 | 0.6459 | 0.5051 | 0.5390 | 255 / 688 ms |
| BGE-M3 dense | 0.8164 | **0.7262** | 0.5611 | 0.6012 | **67 / 128 ms** |
| BM25 + dense RRF | **0.8721** | 0.7230 | **0.5627** | **0.6013** | 308 / 775 ms |
| RRF + `ms-marco-MiniLM-L-6-v2` reranker | 0.8721 | 0.6869 | 0.5063 | 0.5498 | 744 / 1,949 ms |

### 解读与决定

1. Dense 在 Recall@10 上明显超过 BM25（+8.0 个百分点）；RRF 的 Recall@10 为 72.3%，略低于 dense 的 72.6%，MRR/nDCG 与 dense 基本持平。RRF 将候选池召回提高到 87.2%，比 dense 高约 5.6 个百分点，说明混合召回主要补充了候选覆盖，但本轮融合排序没有把它转化为更高的最终 Recall@10。
2. 这个 cross-encoder 在 TechQA 上没有带来收益：相对 RRF，Recall@10 下降 3.6 个百分点、MRR@10 与 nDCG@10 也下降，p50 延迟增加约 436 ms。**本项目默认关闭它**。这说明不能因“加了 reranker”就推定效果变好；下一步应检查错误排序样本及模型与领域的匹配，而不是立刻继续调参或重建索引。
3. Candidate Recall@50 仍为 87.2%，即约 12.8% 的可回答题在候选池阶段仍没取到 gold source；reranker 无法修复候选池之外的漏召回。
4. 这次固定 `candidate_k=50`、`hnsw_ef=100`，没有额外扫 20/100 候选深度或 `ef=256` / exact search；因此不对这些设置下结论，也不触发第二次索引重建。

## 生成校准与 Langfuse

使用 MiniMax M3 对一条可回答题（`TRAIN_Q003`）和一条不可回答题（`TRAIN_Q002`）分别跑 no-RAG、BM25、RRF、RRF+reranker，共 8 次调用。结果保存在：

`C:\dev\deerflow-benchmark-results\techqa-final-20261121\generation-calibration-20261121T044419Z`

本轮总 usage 为 13,769 input tokens、2,650 output tokens、16,419 tokens。provider 未返回可核验费用，故不估算人民币金额。这是人工校准样例，不是生成质量分数：

- 可回答的 IHS mutual SSL 问题：BM25/RRF 给出步骤并附检索文件名；no-RAG 拒答合理；RRF+reranker 反而拒答，符合本轮 reranker 漏掉相关证据的检索回归。
- 标记为不可回答的 IBM MQ 2189 问题：no-RAG 拒答；RAG 方案给出诊断。**不能只凭标签就判定它们是幻觉**：TechQA 的 `is_impossible` 是针对标注候选/证据的可回答性判断，不代表整个 28,481 篇语料或互联网中绝无答案。此题 `contexts=[]`，但我们的全 corpus 检索命中了包含 MQRC 2189/cluster-resolution 相关内容的文档；它们是否充分支持这道题描述的跨 cluster 回复场景，尚需人工逐条核对。该样本说明标签和当前语料边界需要审计，不能直接用它给拒答率打分。
- 生成脚本是受控的直接检索 + MiniMax 校准调用，不等于 DeerFlow Lead Agent 完整编排运行，也没有运行自动 gold-answer scorer。因此不能据这 2 题声称总体生成正确率提升。

Langfuse 配置检查通过，SDK `flush()` 完成；每题/方案有独立 session 名，保存在 `generation_cases.jsonl` 的 `langfuse_session_id` 字段。当前只验证了本地配置与 flush，没有通过 Langfuse 服务端 API 独立核实 trace 已入库。可在 Langfuse 项目的 Traces/Sessions 页面按以下前缀筛选：

```text
techqa-final-generation-techqa-bge-tokenizer-final-20261121-
```

## 30 题生成与证据门控实验（2026-11-21）

在固定的 30 道可回答题上，对每题配对运行 Dense direct、BM25+Dense RRF direct，以及 RRF + DeerFlow 有界检索子图 + `GroundingMiddleware`。MiniMax M3、top-5、生成最大 512 tokens；RRF 子图最多两次检索，但本轮题目大多一次就有可引用结果。不是完整 Lead Agent 工具选择流程。

完整逐题输出和 manifest：

`C:\dev\deerflow-benchmark-results\techqa-final-20261121\generation-sample-eval-20261121T053100Z`

| 方案 | 样本数 | Gold source 命中@5 | Token F1 诊断均值 / 中位数 | 有效引用 | 生成阶段耗时均值 / p50 |
|---|---:|---:|---:|---:|---:|
| Dense direct | 30 | 23/30 (76.7%) | 0.2323 / 0.2238 | 30/30 | 3.29 / 2.39 秒 |
| RRF direct | 30 | 23/30 (76.7%) | 0.2090 / 0.2053 | 30/30 | 2.60 / 2.21 秒 |
| RRF + retrieval graph + grounding guard | 30 | 23/30 (76.7%) | 0.1967 / 0.1690 | 23/30 最终回答；23/23 非拒答答案引用有效 | 7.10 / 5.68 秒 |
| RRF + retrieval graph + grounding guard v2 | 30 | 23/30 (76.7%) | 0.2116 / 0.2078 | 29/30 最终回答有有效引用 | 6.02 秒均值 |

旧 guard 结果：`grounded=8`、`repaired_once=15`、`insufficient_evidence=7`。按审查结果修改输出协议后，只重跑 guard arm，未重复 Dense/RRF 生成：guard v2 为 `grounded=7`、`repaired_once=22`、`citation_missing_or_invalid=1`。旧版 7 个拒答中 6 个被改成带引用的限缩修订，`TRAIN_Q466` 因草稿没有可验证引用仍安全拒答。新版 Token F1 诊断均值比旧 guard 提高 0.0149，但仍低于 Dense（0.2323），只比 RRF direct（0.2090）高 0.0026；这不是语义正确率提升的证据。Dense/RRF/guard v2 gold-source 命中均为 23/30，样本检索命中没有变化。

旧版共 90 次生成 + 30 次 reviewer。guard v2 另有 30 次生成调用、29 次 reviewer 调用（1 题因没有可用引用未调用 reviewer）；Langfuse v2 Observations 服务端核实到 59 条记录。新版 generation 记录 51,937 tokens；reviewer 记录 50,390 input、10,636 output、5,001 cache-read tokens（Langfuse total 66,027）。provider 的人民币费用没有返回，也不在这里估算。session 前缀仍是 `techqa-answerable30-`。每条耗时只计模型生成及 guard（guard 组），不含检索过程。

### 对 7 次拒答的审查

Grounding guard 不会拿 TechQA 的参考答案判对错。它先检查草稿引用是否来自本轮检索 artifacts，再让 MiniMax reviewer 对照检索片段检查事实支撑；这是模型审阅，不是严格的逻辑证明。此次 7 个拒答的 Langfuse reviewer 输出均为 `grounded=false`：

| 题目 | Gold 来源是否在 top-5 | 审查结果 |
|---|---:|---|
| `DEV_Q021` | 是 | 检索到的片段不足以支持草稿关于 `local:///` WSDL cache 的操作建议；reviewer 自己也没有给出带引用的可用修订。拒答较合理，暴露了 chunk/证据不足。 |
| `TRAIN_Q060` | 是 | 草稿把“一个可能原因”说成“最可能原因”，还推导了禁用设置/批准后必然恢复等动作。reviewer 提出了带引用的限缩回答，但标记 `grounded=false`；middleware 因此丢弃修订并显示通用拒答。 |
| `TRAIN_Q087` | 是 | 草稿有一处引用错配，并把 GPF 与 GTK 问题建立了证据未证明的因果关系。reviewer 提出了删除因果断言后的带引用修订，却仍标 `grounded=false`，middleware 丢掉了可用部分。 |
| `TRAIN_Q338` | 是 | 草稿把“文档记载的排查办法”扩写成“本题迁移场景已证实修复成功”。reviewer 清除了这个过度断言、保留了大小写检查步骤，但仍标 `grounded=false`；middleware 又把该修订丢掉。这是清晰的过度拒答。 |
| `DEV_Q305` | 是 | reviewer 认为主诊断和目录修复有来源支撑，但草稿还附加了一个支持不足的原因；修订里仍残留不够严谨的补充，因此拒答有安全动机，不过可以进一步删去那句不确定内容后回答核心步骤。 |
| `DEV_Q116` | 否 | top-5 没找到该 8.5→8.5.5 升级路径的 gold source。检索到的升级资料涉及其他 BPM 版本/前后置事项；不应只因 benchmark 标为可回答就编出肯定结论。 |
| `TRAIN_Q466` | 否 | top-5 没找到 ISDS 对应 gold source，只有 ISDM seed/salt 文档和 SDS webcast 资料。跨产品类推不能当作该题答案，拒答合理。 |

所以这 7 条**不是 7 个同类“幻觉”**：2 条首先是检索漏了 gold source，1 条检索片段不足；其余草稿有超出证据的断言。已将 reviewer 协议拆为 `draft_grounded` 和 `corrected_answer_grounded`，并只在修订答案通过且引用来自本轮证据时返回修订。相应单测已通过，30 题 guard v2 已重跑。

这次修复减少了明显过度拒答，但 LLM reviewer 仍可能自相矛盾：`DEV_Q116` 的 gold source 没有进入 top-5，reviewer 的 `reason` 明确说证据没有直接建立 8.5→8.5.5 路径，却把修订答案 `corrected_answer_grounded` 标为 true；修订仍称“升级到 8.5.5 是可能的”。因此 v2 不能被宣称已可靠消除幻觉。`corrected_answer_grounded` 仍是同一个模型给出的判断，不是形式化证明；后续质量结论还要人工检查这种 false-accept。

**结果解释边界：** Token F1 是词面重叠诊断，不等于语义正确率；这些题来自公开 train split 中的分层 30 题，不是 hidden test；每题只有一个 gold source，不能证明多文档推理；其后已对 guard v2 的固定 30 题进行人工逐题复核，结果及失败机制见下文；该小样本仍不是隐藏测试，也不足以证明总体生成质量或防幻觉能力。

## 后续结论

- 保留并只读使用 v4 基线；本次 corrected-chunk collection 也保留，作为后续同库只读比较的基础。
- 默认采用 BGE-M3 dense 或继续分析 RRF 的候选覆盖/融合排序；本轮没有证明 RRF 最终 top-10 一定优于 dense。
- reranker 默认关闭。先用逐题结果分析其回归样本，再决定是否换模型或改候选策略；不继续重建 chunk。
- 已完成固定 30 题的人工复核；下一步优先修正证据相关性门控、reviewer 的实体/版本校验与答案覆盖检查，再对同一固定样本做配对复测。在改进前，不宣称本项目的防幻觉效果已胜出。若增加不可回答题，应先人工核对语料证据并单独作为拒答评估集，不混进这 30 题的 answerable 正确性统计。

## 生成样本定义（已用于本轮）

用户决定先不把 TechQA 的 `is_impossible=true` 行纳入生成正确性样本，因为这只是数据集标注，且部分标注与当前全语料的可检索证据范围可能不一致。已从 `is_impossible=false` 中筛出 30 题：要求参考答案非空、恰有一个非空 gold context、对应语料文件存在；按问题长度三分位分层，每层 10 题，固定随机种子 20261121，并保证来源文件各不相同。该 split 中有 610 行标记为可回答，其中 2 行参考答案为空，故抽样池为 608 题；这 610 题都只有一个 gold context，因此这份 benchmark 不能证明多文档推理能力。

抽样文件在外部归档目录：

- `generation-sample-30-answerable-manifest.json`：规则、seed、ID 和数据集 revision。
- `generation-sample-30-answerable.jsonl`：逐题输入和 gold context。
- `generation-sample-30-answerable-review.md`：便于人工检查的问题、参考答案和源文件。

这 30 题已按 **Dense direct、RRF direct、RRF + DeerFlow evidence-gate 子图及 GroundingMiddleware** 三组配对运行，模型与生成约束相同。该 answerable-only 样本不测拒答能力；如需验证拒答，应另设少量可控的“无证据”用例，或先人工审计并确认 impossible 标签与本地 corpus 一致，不把它们混成这 30 题的答案正确率。


## 30 题生成答案人工复核与链路诊断

外部逐题记录：`C:\dev\deerflow-benchmark-results\techqa-final-20261121\generation-sample-eval-20261121T093706Z\manual-review-30.md`。这是基于固定 30 题、最终答案、检索来源、TechQA reference 与 IBM 原文的人工 Bad Case 审阅，不是 Token F1，也不是完整 benchmark 的统计估计。

复核结论：17/30 与标准答案或可由本轮来源支持的替代修复相符；4/30 部分符合；4/30 错误或引用错配；5/30 未完整覆盖标准答案。只有 1/30 是运行时显式拒答（`citation_missing_or_invalid`）；人工判定的“未完整回答”不能当成系统拒答率。#13 的系统答案虽与 TechQA gold 的 IIS 匿名访问步骤不同，但检索到的 IBM Cognos 迁移文档恰好对应题目给出的 11.0.3 图片症状，应按有效替代修复看待。#22 的升级结论在 IBM 官方资料中可验证，但本次回答引用的文档没有证明该结论，应标为证据引用不足。

### 观察到的失败机制

- 30/30 检索只执行一次，`retrieval_attempts` 均为 1。当前有界检索图的门控主要判断是否存在带标题、可引用的 chunk；未配置分数阈值时，一个主题相近但不回答问题的 chunk 也会被视为足够，因此“最多重试一次”在本样本没有实际触发。
- gold source top-5 命中为 23/30，但这个标记只衡量是否命中标注文档，不等价于答案必然正确或错误。#8、#10 属于明确漏召回；#19 和 #27 则是更值得修的生成选择错误：相关/正确文档已在 top-5，模型却引用了相邻主题文档。#27 的 top-5 已含 `swg22004607`（版本兼容问题），答案却采纳 `swg21977151` 的相近 32-bit glibc 说法，造成根因和处置建议错位。
- 29/30 citation ID 有效只说明链接指向本轮 source artifact，不证明该 source 支持该句、产品/版本相符或回答覆盖了提问。当前 reviewer 与生成共用 MiniMax M3，主要做整段判断及一次改写；即便 `repaired_once`，也不能作为答案正确率。
- 当前答案提示要求“只用 excerpts 并引用”，reviewer 提示虽提到答题相关性，却没有强制产出产品/版本/错误码约束核对表、逐项回答覆盖清单和 claim-to-source 对齐结果。因此相邻产品/版本错误、漏答关键处置步骤和有引用但引用不支持结论仍可能通过。

### 下一次链路迭代

#### 已完成：生成与审核提示迭代（2026-11-22）

- TechQA 生成提示增加了产品/组件、版本、平台、错误码和配置项约束，并要求直接回答所问原因/步骤、保留必要操作步骤、删除无来源的邻近建议。
- `GroundingMiddleware` reviewer 提示明确拆分实体与版本匹配、问题覆盖、逐项事实支撑及推断标记；只有完整通过这些检查才应将草稿/修订标记为 grounded。
- bounded retrieval gate 增加了精确技术标识符检查（例如 CVE/ORA/APAR 编号及带下划线的配置项/符号）：如果初次候选里没有这些原样标识符，会把缺失标识符前置后做最多一次定向重检；Langfuse metadata 与逐题 JSONL 记录缺失锚点和重试原因。
- 在 Langfuse metadata、逐题 JSONL 和 manifest 写入 `entity-scope-coverage-v2` prompt version，便于新旧 trace 对照。
- 此变更调整了同一 reviewer 的判断标准，尚未改变结果 schema；仍由 MiniMax 自己生成并复核答案，reviewer 不是独立真值。

#### 仍待完成：完整的检索相关性门控

当前 bounded graph 仍不能判断候选材料是否回答当前产品/版本/故障；它只对精确技术标识符缺失做定向重试。没有标识符的问题及“产品相近、版本冲突、症状相似但不是同一故障”的资料仍需更完整的相关性判断。因此同一 30 题复测能测 prompt 改进及 exact-anchor retry，但不能证明通用语义相关性门控已经解决。所有对照应固定样本与 Qdrant collection，只跑 `hybrid_rrf_grounding_guard` arm，复用此前 Dense/RRF 基线。

后续如需验证完整链路，再把 evidence gate 从“有可引用结果/缺精确标识符”扩展为“候选证据与用户意图一致”：核对产品、版本、症状和请求动作；关键实体冲突或缺少回答核心问题的来源时，最多带缺失约束重检一次。要进一步加强 reviewer，可将 verdict 细化为 `product_version_match`、`question_coverage`、`claim_support`、`missing_points` 和 `corrected_answer`，并在 middleware 中按字段拒绝未通过的修订。

复测对照至少报告：gold source hit@5、人工完整正确率、部分覆盖率、错误肯定率、引用实际支撑率、显式拒答数、p50 延迟及模型调用数；不以 reviewer 自报的 `grounded` 或 citation-ID 有效率代替答案正确率。

## 2026-11-22 工作流验收补充

在上述检索与生成校准之后，另用隔离的 DeerFlow Gateway 做了工作流 API 验收：Lead Agent 委派文档与代码调查、执行 `knowledge_search` 核对；`prepare_customer_reply` 暂停在 HITL 审批点，经编辑决定后从同一线程恢复。另一条线程在 Bash 执行前暂停，经审批恢复后运行定向 pytest，工具回执为 `1 passed in 6.98s`。相关 Langfuse trace 已通过 Observations API v2 查到。

审批决定由本地 acceptance harness 通过 Gateway API 提交；本次没有模拟浏览器上的人工点击，没有发送客户消息，也没有验证 Gateway 重启后的持久恢复。因此可以描述为“已验证 Gateway API 上的审批中断与同线程 checkpoint 恢复”，不能声称网页人工审批或跨重启恢复已验收。检索与答案质量结论仍以本报告前文的 TechQA 数据和小样本校准范围为准。

## 2026-11-23 不确定答案转工程师核验

调整了答案审核的失败路径：GroundingMiddleware 在无来源、自动 reviewer 无法确认依据、无效引用或 reviewer 服务异常时，不再直接返回拒答文本，而是生成 `request_answer_review` 工具调用。该工具必须加入 Gateway 的 `hitl_approval.always_ask_tools`，因此会使用 DeerFlow 原生审批中断，在聊天审批卡中展示问题、答案草稿、审核原因和检索证据；工程师可编辑、批准或拒绝。批准/编辑后，主线程从 checkpoint 恢复，并将批准稿原样作为最终回答；拒绝后会明确显示仍未核验，不把草稿作为确定答案。

这不是对外消息发送。它也不代表 reviewer 能自动判断答案正确：升级依据仍由模型 reviewer 和引用检查产生；human review 是低把握答案的人工兜底。固定 TechQA 30 题及新提示版本尚未重跑，因此暂不宣称答案正确率或幻觉率改善。离线集成测试验证原生 approval interrupt、卡片字段、编辑后恢复及按原文返回；真实 Gateway 聊天界面的人工点击验收仍需单独完成。

## 2026-11-24 固定 30 题证据预算迭代

本轮只运行固定 30 题的 `hybrid_rrf_grounding_guard`，没有运行 910 题评测，也没有重建 Qdrant 的 85,236 个向量。检查 TechQA 的 tokenizer-aware BM25 chunks 后发现：85,236 个 chunk 中 83.7% 长于知识工具原来的 800 字符单 chunk 上限，99.2% 不超过 2,200 字符。`DEV_Q290` 的结论句就在第 800 字符之后，旧输出把它截掉并触发人工审核。

将知识来源格式化与委派证据转发预算提高为每块 2,200 字符、每次 12,000 字符；grounding 审核提示和人工审核卡也保留到 2,200 字符。针对固定 30 题的复测中，审核结果为 17/30 `ready`、13/30 `pending_engineer_review`，标准来源仍为 18/30 命中 Top 5，citation ID 有效率为 30/30。相较之前同一 30 题运行的 15/30 ready、15/30 pending 和 29/30 有效 citation ID，证据预算修复只带来有限的可交付状态变化，不能据此宣称 17/30 都答对。

本轮还对 12 道输出接近旧 512-token 上限的题做了定向复测。runner 默认生成上限提高到 1,024 tokens；新批次 12/12 引用 ID 有效，生成输出均未触及 1,024 上限，6/12 通过 reviewer，6/12 仍需工程师核验。定向样本有随机生成波动，不能将状态变化全部归因于 token 上限；其中 `TRAIN_Q182`、`TRAIN_Q107`、`TRAIN_Q490`、`TRAIN_Q504` 从上一轮人工审核转为 reviewer 接受，`TRAIN_Q353` 仍因检索证据没有回答 CQWEB 登录页仓库下拉框问题而转审。

同一组 30 题的本地 cross-encoder 排序对照仍为 18/30 gold 文档进入 Top 5；6 题名次改善、6 题变差、18 题不变，未提高整体命中数，因此暂不把 reranker 作为本轮答案质量修复。更直接的短板是候选材料的任务/版本相关性和证据覆盖：即使来源文件命中，片段也可能讲不同症状或相邻版本。下一步应在不重建向量的前提下检查 `chunk_index` 邻块上下文与查询版本锚点约束，并对失败题做逐题正确性复核。`ready`、审核器 verdict、citation ID 有效率和 Token F1 均不能替代人工答案正确率。

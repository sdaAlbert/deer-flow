# DeerFlow 开发者知识助手：项目计划与实现记录

> 当前定位：面向开发者技术支持问题的证据驱动知识助手，以 TechQA 技术问答 benchmark 验证检索与生成质量，DeerFlow 提供 Agent 运行、工具和可扩展工作流能力。DeerFlow 仓库问答可以作为演示语料之一，不是产品必须限定的领域。下文已有 TechQA 检索分数只代表 RAG 检索层，不是完整问答质量分。
>
> **2026-11-21 最终单次建库实验已完成**：corrected chunking 建立 85,236 vectors；完整 910 题评测中 dense Recall@10=0.7262，RRF=0.7230，reranker=0.6869（reranker 回退，默认关闭）。两题 × 四方案的 MiniMax 生成校准也已完成。标记为 impossible 的样本在本地语料中检索到相关文档，须先审计标注边界，不能直接把生成结果判为幻觉或计入拒答准确率。详见 [最终评测报告](techqa-final-evaluation-report-2026-11-21.md)，原始 run archive 位于 `C:\dev\deerflow-benchmark-results\techqa-final-20261121`。
>
> 历史 v4 检索基线：610 条可回答题上 hybrid Recall@10=0.7443、dense=0.7180、BM25=0.6459；hybrid MRR@10=0.5594、nDCG@10=0.6039，本机 CPU 查询 p50 延迟约 469ms（dense 264ms）。v4 collection 在当时的实验中保持 74,564 点且只读复用；该旧 collection 已于 2026-11-24 清理，历史报告仍保留。修正切分预估为 85,236 chunks、最长 488 tokens、超 512 的为 0（比 v4 多 14.3%）。这些是旧 collection 的历史结果；2026-11-21 corrected-chunk 完整索引及对比以本页下方的最终运行报告为准。RRF benchmark 在相同旧 chunks 上做受控融合；live extension BM25 可用独立 lexical chunker，生产对齐仍需验证。检索指标不代表生成答案质量。

## 一句话目标

基于 DeerFlow 构建一个**面向技术支持问题的证据驱动开发者知识助手**：从技术文档中检索依据，给出可核对来源；证据不足时明确拒答。用公开技术问答 benchmark 测检索和回答质量，用 DeerFlow 工作流测试验证工具调用、观测与可选的人机审批能力。

## 业务问题与产品边界

目标用户是需要查阅技术手册、故障说明和开发者支持资料的开发者。真实痛点是技术资料分散且术语密集，通用模型可能回答得像真的却没有对应依据；普通检索又可能只找到关键词相似、实际不能支持答案的文档。用户需要的不只是“会搜”，还要知道答案依据在哪、资料是否足够、何时应该承认查不到。

TechQA-RAG-Eval 来自真实 IBM 开发者论坛技术支持问答，含问题、参考答案、可回答标签和来源 context，适合检验这个核心场景。它不是所有开发者知识领域的代表，因此项目结论应限定在该数据集及技术支持问答设定内。数据卡将其描述为面向 RAG 与技术支持评测的精简 TechQA 版本；当前 Viewer 显示 910 行，卡片正文的 908 行描述有差异，正式报告需固定实际快照和样本数。[TechQA-RAG-Eval 数据卡](https://huggingface.co/datasets/nvidia/TechQA-RAG-Eval)

一条核心用户旅程：用户询问某个技术产品配置或故障处理问题，Agent 检索相关支持文档，基于片段组织步骤并标出来源；如果找到的资料不支持结论，就说明证据不足。只有当用户进一步要求运行诊断脚本、测试或修改环境时，才进入 DeerFlow 的工具审批和恢复流程。

本项目不是“只查 DeerFlow 自己代码”的仓库助手，也不是自动修复 Agent。DeerFlow 是 Agent harness/运行平台，项目要检验的是它承载技术知识问答时，检索、证据约束、工具编排和观测如何配合。LlamaIndex 是 RAG 实现选型，Langfuse 是观测工具；二者都不是业务价值本身。

## 生产四要素

| 方面 | 要回答的业务问题 | 当前基础 | 仍需取得的证据 |
|---|---|---|---|
| **评测 Eval** | 能否找到支持答案的资料、忠实作答，并在无依据时拒答？ | TechQA 上已完成 BM25、BGE-M3/Qdrant、RRF 检索对照；有 grounding 组件测试。 | 在固定 TechQA 样本上补生成层评测：no-RAG/BM25/hybrid 对比，答案正确性、faithfulness、引用有效率、impossible 拒答率、时延和调用成本。检查有界重试是否带来收益；目前 benchmark retry rate=0，不能宣传它有效。审批/恢复另作 workflow conformance，不混成 QA 分数。 |
| **可观测 Trace** | 一次问答检索了什么、调用了几次模型、为什么回答或拒答，哪里耗时/失败？ | DeerFlow 已有 Langfuse tracing；已有检索/grounding observation 字段实现和六条校准 trace 的云端核验。 | 用真实 Gateway 技术问答核对根 trace、检索/融合、生成、grounding reviewer、耗时/token/错误是否串起来。记录数据集题目 ID、配置版本和结果；不把密钥或不必要的整段敏感语料写入 trace。 |
| **部署 Deploy** | 如何把问答 Agent 配置到 DeerFlow 并稳定运行？ | 知识检索扩展示例、索引 CLI 和 Qdrant 本地持久化已实现。 | 验证 Gateway 能加载扩展、模型和索引，写清索引更新与运行配置；若启用长流程工具任务，再核验 checkpoint 和持久化。 |
| **安全 Security** | 会不会泄漏资料，或把检索内容里的恶意指令当成系统命令？ | 有来源范围、grounding reviewer 和 DeerFlow 工具审批能力基础。 | 检查检索内容按不可信数据处理、语料范围和访问权限明确、trace 不记录密钥；只有运行命令等副作用行为才要求审批，并验证拒批时零执行。 |

## 当前实现与接下来要做的事

已完成的是 RAG 底座和检索评测：BM25 与 LlamaIndex/Qdrant 检索、BGE-M3 本地 embedding、hybrid RRF、检索后有界重试、引用/grounding 检查和 TechQA 检索对照。另已准备一份 DeerFlow 仓库调查 Skill、子 Agent 和审批配置示例；它可作为 DeerFlow 工作流演示，但不应取代技术支持问答这个主产品定义。

**目前还不能说完整技术问答质量已经验证。**下一步优先固定一小组 TechQA 生成评测样本，比较 no-RAG、BM25 和 hybrid 三组，人工核对回答正确性、证据忠实度、引用和拒答，并记录 API 费用；先做小批量成本试跑再扩样。随后用真实 Gateway 对话确认 Langfuse 能否读到检索、生成与 grounding observations。仓库问题调查、审批和 checkpoint 恢复放在 DeerFlow 特性演示与补充 workflow 验收中，不作为 TechQA QA 分数的解释。

### 实现结构

1. **DeerFlow Lead Agent** 接收技术支持问题，判断是否需要知识检索或工具调用，并组织最终回答。
2. **现有 `knowledge_search` 扩展**提供限定语料的检索；内部 LangGraph 子图执行 retrieve → evidence check → 最多一次有限重试。BM25、Qdrant dense、RRF 与可选 reranker 是可比较的检索策略。
3. **Grounding 层**将回答约束到检索证据，校验 citation 是否有效；资料不支持结论时说明不足。需要通过 TechQA 生成评测确认是否减少无依据回答。
4. **DeerFlow 编排特性作为扩展展示**：复杂问题可按需交给只读子 Agent；只有用户要求运行诊断/测试等副作用动作时才启用 HITL 审批和主图 checkpoint。子 Agent checkpoint history 仅供检查，不等价于自动恢复。
5. **可观测结果**包括检索配置、来源、回答/拒答、耗时、token、grounding 结果和失败类型；不把密钥或敏感全文写入 trace。

## 当前阶段计划

| 阶段 | 工作与验收 | 状态 |
|---|---|---|
| 0. 定义业务场景和边界 | 以技术支持问答为主场景；仓库问题调查只是可选演示；回答标来源、证据不足不猜。 | **已重新对齐** |
| 1. 建好检索底座 | 限定语料、BM25 与 LlamaIndex/Qdrant、RRF、grounding；公开 TechQA 检索层对照并归档。 | **已完成首轮**；结果只代表检索层 |
| 2. 评测完整回答 | 固定 TechQA 小样本比较 no-RAG、BM25、hybrid，衡量正确性、faithfulness、引用、impossible 拒答、时延和成本；先做 API 成本 pilot。 | **下一步主任务** |
| 3. 验证 DeerFlow 集成与 Trace | 真实 Lead Agent 对话中查看检索、生成、grounding observations；确认扩展、模型、索引部署流程。 | **需 Gateway 实跑** |
| 4. 展示 DeerFlow 编排能力 | 复杂技术问题可选展示只读子 Agent；测试/执行动作才触发审批，验证拒绝和批准后恢复。 | **配置草案已准备；不作为 TechQA QA 分数** |
| 5. 部署与 PR 收口 | 写清安装/配置/持久化/升级步骤，确认权限边界和日志脱敏；跑相关测试与扩展打包检查；只挑本功能文件形成干净 diff。 | **部分完成**；需真实配置验收和干净 PR diff |

### 端到端验收矩阵

| 场景 | 预期结果 | 关键观测 |
|---|---|---|
| TechQA 可回答题 | 找回 gold context；答案关键事实正确，引用有效 | Recall/MRR/nDCG、答案评分、citation validity、延迟/成本 |
| TechQA impossible 题 | 拒答或说明证据不足，不编造 | correct abstention / false answer rate |
| 有/无 grounding reviewer | 比较事实支持、错误内容和引用，同时报告额外调用成本 | 人工复核结果、token/延迟、修正/拒答比例 |
| 空证据或检索失败 | 有界重试后仍不足则说明未知 | 重试次数/原因、最终拒答状态 |
| 可选执行诊断命令 | 拒绝审批时零执行；批准后只执行一次并如实报告 | approval outcome、执行次数、thread/checkpoint、退出码 |

TechQA 是主问答 benchmark，但不覆盖 DeerFlow 的审批、委派和 checkpoint；这些只作为框架 workflow 补充验收。反过来，pytest 通过也不能当作检索或答案质量高分。

## 想练到什么

这个项目不是“把几个热门框架都接进来”，而是围绕可评测的技术支持问答，练习 Agent 应用开发中的关键环节：

1. **LangGraph/DeerFlow 工作流**：理解 Agent 如何组织状态、工具、条件分支和扩展；只在多步问答需要时使用子 Agent、人工中断和 checkpoint。
2. **技术 RAG**：理解技术语料摄取、chunk、检索、证据不足判断、带引用回答，以及检索错误怎样影响答案。
3. **工具和安全边界**：纯问答保持只读；只有用户要求运行诊断、测试等副作用工具时，才经过审批并验证拒绝/批准路径。
4. **分层评测**：用 TechQA 测检索和最终回答；用少量确定性用例测 DeerFlow 编排、安全与恢复，不能混成一个分数。
5. **运行观察与交付**：用 Langfuse 定位检索、生成和 grounding 的失败，并把配置、持久化、权限和复现步骤写清楚。

## 先弄清楚 DeerFlow 已经有什么

DeerFlow 已经基于 LangGraph 运行 `lead_agent`，并提供工具、中间件和扩展机制。仓库也已有 LangSmith、Langfuse tracing 支持，以及知识库相关扩展示例。因此实现前应先检查现有接口能否覆盖目标，避免重复实现已有能力。

- `backend/README.md`：Lead Agent、工具系统和 tracing 配置说明。
- `examples/deerflow-extension-knowledge/`、`examples/deerflow-extension-knowledge-management/`、`examples/deerflow-extension-knowledge-platform/`：现有知识库扩展示例。
- `AGENTS.md`：要求新功能优先评估扩展实现；只有扩展接口无法表达需求时，再考虑核心代码改动。

## 几个技术的分工

| 技术 | 在这个项目里的作用 | 当前决定 |
|---|---|---|
| LangGraph | DeerFlow 已有的 Agent 运行与工作流基础 | 重点学习和利用，不是新增依赖 |
| LlamaIndex | 负责文档摄取、切分、向量索引和检索 | 本项目的 RAG 实践选型；通过 DeerFlow `knowledge_search` 扩展提供证据检索，使用本地 embedding 和持久化索引控制费用，但它本身不是项目业务亮点 |
| 自定义 LangGraph 子图 | 检查检索是否返回可引用片段；没有时清理口语填充词并有界重试 | 已实现 `bounded_retry` 与 `single_pass` 消融模式；不调用 LLM，也不改 DeerFlow 核心 `lead_agent` 图 |
| Langfuse | 查看 Agent 运行轨迹、模型调用和工具步骤 | DeerFlow 已支持；可作为观察手段，不作为本项目的新功能目标 |
| Qdrant / embedding 模型 | 向量存储与本地向量生成 | Qdrant 使用本地 Docker；BGE-M3 先在 RTX 3050 上以小批量运行，检索数据不发给 embedding API |

LlamaIndex 和 Langfuse 不是同一层的东西：LlamaIndex 负责“摄取和找资料”，Langfuse 负责“观察运行”。LlamaIndex 是本项目的明确学习目标；项目价值还要靠检索问答和对比实验来证明。

## 核心问答范围

用户针对技术手册或开发者支持资料提问时，Agent 能：

1. 调用检索能力查找相关资料；
2. 将检索到的片段和来源交给回答步骤；
3. 在回答中给出可核对的来源；
4. 找不到足够证据时说明资料不足，而不是把猜测写成确定答案。

当前通过扩展内部的独立 LangGraph 子图练习状态和条件分支。它由 `knowledge_search` provider 调用；公开扩展契约没有通用的 Lead Agent graph-node 注册钩子，因此没有把业务逻辑放进 DeerFlow 核心。DeerFlow 仓库语料可用于开发演示和回归问题，不应与 TechQA 主 benchmark 混为一套结果。

### 当前本地检索基线

当前实现放在 `examples/deerflow-extension-developer-knowledge/`，通过 DeerFlow 已有的 `knowledge_search` 接口接入。BM25 对本地 Markdown、文本、Python 和配置源码做词法检索，是零 embedding 成本的对照基线。LlamaIndex 版本沿用同一扩展接口和来源格式，使用 `SentenceSplitter`、本地 Hugging Face embedding 和 Qdrant collection；单独运行索引命令，不在 Gateway 启动时扫描和 embedding 文档。

此前的 DeerFlow 开发知识 collection 已按用户要求清空；Qdrant 容器和持久化卷保留。TechQA 语料已由用户放入外部缓存并通过 ZIP CRC、文件映射、路径安全和 SHA256 校验。BM25 完整检索 run 已完成；BGE-M3/Qdrant 的独立 v4 benchmark collection 已完成 74,564 个 chunk 索引和全量评测，没有复用或覆盖 DeerFlow 开发知识 collection。

语料范围限定为 `docs/guide`、`backend/docs`、Lead Agent、中间件、工具、知识检索、扩展代码及少量对应测试/示例，不索引整个仓库。当前机器为 RTX 3050 Laptop GPU，4 GB 显存、约 16 GB 系统内存。实际索引 199 个文件（约 3.31 MiB）得到 1,926 个 chunk，耗时约 2 分 12 秒；batch size 2、最大 512 tokens 时，显存峰值约 2.99 GB / 4 GB。该耗时是首次建索引实测，包含模型已下载后的推理与写入，不代表线上吞吐基准。

当前版本复用 DeerFlow 现有的 LangGraph Lead Agent 工具调用流程，并在知识扩展 provider 内实现自定义 LangGraph 子图。状态包含 query、尝试次数和检索结果；`retrieve` 节点执行 BM25 或 LlamaIndex 检索，`assess_evidence` 检查是否至少有一个带来源的非空片段，`prepare_retry` 清理常见口语填充词。首轮没有可引用片段时最多重试一次，之后返回证据或空结果。这个门只检查证据是否可引用，不判断证据在语义上是否足以支持答案，也不调用生成模型。`retrieval_mode: single_pass` 可关闭子图，作为消融对照。子图由扩展 provider 调用，不是 Lead Agent 图上的原生子图节点。已有定向测试覆盖首轮命中、空结果后重写并命中、重试后为空、query 未变化时不重试和单次模式。

Gateway 曾加载 LlamaIndex provider，`/docs` 返回 HTTP 200；MiniMax M3 在真实 Lead Agent 受控运行中调用一次 `knowledge_search`，收到检索片段及来源后生成最终回答，没有重复调用。该 smoke run 只证明工具链能跑通，不证明回答质量。

TechQA 数据核验结果：问题快照共 910 题，其中 610 题有 gold context，300 题标记为 impossible；语料 ZIP 有 28,481 篇文本、约 100 MiB 解压体积，所有 gold context 文件均存在。固定切分得到 74,564 个 chunk（512 token，64 overlap）。首个独立 BM25 run 已完成，且已按唯一 gold 来源文档修正去重：answerable 子集 Recall@1/5/10 = 0.430/0.597/0.646，MRR@10 = 0.500，nDCG@10 = 0.536，p50/p95 检索延迟约 159/392 ms。后续同一 v4 run 中 BM25 与 dense 的配对结果见阶段 4；不同 run 的延迟不应直接当作严格配对比较。BM25 bounded-retry 指标完全相同、retry rate 为 0，说明“只有空/不可引用结果才重试”的 gate 在该 benchmark 上没有触发。独立 BM25 run 的逐题文件位于外部缓存 `runs/techqa-20261118T023312Z/`，不进入 Git。

## 评测计划

### 评测要回答的问题

当前实现是一条通过 DeerFlow `knowledge_search` 工具接入的技术支持 RAG 路径。首要实验不是比较 LangGraph 和其他 Agent 框架，也不是只看 DeerFlow 仓库问题，而是回答：

1. 在同一语料和问题上，LlamaIndex + 本地 BGE-M3 + Qdrant 是否比 BM25 找到更多支持答案的证据？
2. 如果检索证据变好，固定生成模型后，最终回答正确性是否也变好？
3. 这项变化的运行代价是多少，Lead Agent 是否能稳定完成一次工具调用并结束？

**边界：**公开 RAG benchmark 能提供检索/RAG 方法的可复现对比，不会证明 DeerFlow 或 LangGraph 整体优于其他框架，也不能直接保证 DeerFlow 自身文档问答效果同步提升。自定义子图只处理检索结果可用性和一次有限重试；Agent 层仍评估现有 Lead Agent 的工具接入行为。

### 术语不要混用

| 类别 | 本项目中的例子 | 用途 |
|---|---|---|
| Benchmark / 数据集 | NVIDIA TechQA-RAG-Eval | 提供问题、答案、可回答标签、gold context 和配套语料 |
| 指标 / 评分器 | Recall@k、MRR、nDCG@k、答案 F1、拒答准确率；可选 RAGAS | 分别度量检索、回答与无答案处理；LLM 评分可能产生额外调用和费用 |
| 评测运行器 | 自己的 Python CLI；后续可选 DeepEval | 对固定数据集批量运行系统、收集和汇总结果 |
| Trace / 观测 | Langfuse | 查看一次 Agent 运行中的模型、工具、检索结果、耗时和错误；trace 本身不判定事实正确性 |
| 代码行为检查 | pytest | 检查索引、provider、工具契约和失败分支是否按代码约定工作；测试通过不代表答案质量好 |

RAGAS 是指标/评分工具，不是本项目的 benchmark 数据集；DeepEval 是可用于运行评测的框架，不自带最匹配本项目的题库；Langfuse 负责留存运行 trace 和评分结果。AgentCompass 面向更广泛的 Agent benchmark/harness/environment 组合，不作为本期 RAG 主 benchmark。

### 主 benchmark：NVIDIA TechQA-RAG-Eval

主集改为 [NVIDIA TechQA-RAG-Eval](https://huggingface.co/datasets/nvidia/TechQA-RAG-Eval)。它来自真实 IBM 开发者论坛的技术支持问题，包含 `question`、`answer`、`is_impossible`、`contexts`；官方用途明确包括技术领域 RAG 与检索评测，许可证标为 Apache-2.0。HF 当前 Viewer 和 Dataset Viewer API 都返回 910 行：610 条可回答问题且各带 1 条参考 context，300 条不可回答问题且 contexts 为空。README 正文却写 908 条，存在 2 条计数差异；正式运行固定 revision 并记录实际行数与 hash。

HF 仓库另有约 45.8 MB 的 `corpus.zip`，因此正式检索应在完整语料上建索引，再用 `contexts` 中的文件名/文本作为 gold evidence；不能把每题 context 直接交给生成模型，否则会绕过检索。该集合适合测技术支持答案质量、无答案时的拒答和检索召回；每个可回答问题提供一条 gold context。

固定数据 revision：`0b5bbc84b7f07d6d09d063130e90b716d8d4a32a`。问题行已通过 HF Dataset Viewer API 快照至项目外缓存 `C:\Users\86173\AppData\Local\deerflow-benchmark-cache\TechQA-RAG-Eval\0b5bbc84b7f07d6d09d063130e90b716d8d4a32a\train-rows-dataset-viewer.json`。本机命令行直连 `huggingface.co` 下载文件超时；完整 `corpus.zip` 尚未到本机缓存，不能开始正式检索实验。

TechQA 原论文的 IBM leaderboard 与当前 NVIDIA 精简数据不是同一个评测协议：原论文采用每题 50 个候选 Technote、提交 5 个答案 span，并报告 F1、HA_F1@1/@5；当前精简数据给出 `answer`、`is_impossible` 与单条 `contexts`，本项目需明确报告自己的检索与回答指标，不把两个榜单的数字直接等同。NVIDIA 公开技术文章还用原版 TechQA 与约 80 万 Technote 评估 embedding 模型，指标为 nDCG@10；其语料和评测设置也要与当前固定 revision 区分。

CRAG（多域动态检索）和 RAGBench（大规模带标签的 RAG 输出评估）暂不进入本期实验矩阵，避免增加数据准备和评测器复杂度。

### 对比实验设计

#### A. 检索层：全量、无生成模型调用

1. 固定 TechQA revision、完整语料 hash、910 个问题 ID、切分规则、top-k 与本地 embedding 模型版本。
2. 为实验单独建立 TechQA collection；BM25 与 LlamaIndex/Qdrant 检索完全相同的文档和问题。
3. 对 610 个可回答问题计算 gold-context Recall@k、MRR@k 和 nDCG@k；按 gold 文档 ID 优先匹配，另记录文本匹配以处理切分边界。300 个不可回答问题没有 gold context，不纳入检索召回分母，放到回答层测拒答。
4. 记录延迟、返回片段数、来源和索引规模。BM25 不用 embedding；稠密向量组用本地 BGE-M3 编码文档与 query，全部在本机 GPU/CPU 和本地 Qdrant 完成，不调用生成模型 API。四组消融分别是 BM25 单次、BM25 bounded retry、BGE-M3/Qdrant 单次和 BGE-M3/Qdrant bounded retry，以区分检索器与重试逻辑的影响。
5. TechQA 当前只有一个 `train` split；使用它作固定评测集时，不在同一批问题上反复调参后再宣称泛化提升。保留确定性抽样和完整逐题指标。

#### B. 回答层：固定生成模型和预算

比较三个配置：

1. **No-RAG**：问题直接交给生成模型，不提供检索上下文；
2. **BM25-RAG**：BM25 bounded-retry 模式返回 top-k 片段后交给模型；
3. **LlamaIndex-RAG**：BGE-M3 + Qdrant bounded-retry 模式返回相同 top-k 数量的片段后交给同一模型。

三组固定模型、system prompt、温度、问题顺序和输出格式：No-RAG、BM25-RAG、LlamaIndex-RAG。TechQA 先在完整 910 问题上做四组本地检索消融（不调用生成模型）；回答层先做 2 题成本校准（1 条可回答、1 条不可回答）× 3 组，共 6 个 Agent run。记录每题 token、耗时、费用（若 provider 返回）后，再决定是否扩成 6 题（4 可回答、2 不可回答）× 3 组，共 18 个 Agent run。按问题 ID 固定顺序和配置，保留逐题输出；回答层采用标准化 EM/Token-F1，加上不可回答题的拒答判定和少量人工复核。所有结果分数据集分别报告。

回答层对可回答问题报告 normalized answer F1，并对不可回答问题单独报告拒答准确率、precision/recall；主表同时给出两类结果，避免模型全答或全拒答取巧。IBM 原始 leaderboard 的 F1/HA_F1 是 span 抽取协议，不能直接套在当前 free-form RAG 生成上。可选 RAGAS `Faithfulness` 辅助分析答案是否受检索上下文支持；固定 evaluator 并记录成本，不能代替 gold answer 评分。[RAGAS Faithfulness](https://docs.ragas.io/en/stable/concepts/metrics/available_metrics/faithfulness/)

#### C. Agent 工作流与运行观察

对 DeerFlow 现有 Lead Agent 做小规模集成行为检查：检索工具能否被发现和调用、provider 是否返回片段与来源、工具异常/空结果时流程是否可控、模型是否能在工具结果后给出最终回答、是否发生重复检索或未完成。pytest 负责这些可重复的代码行为检查，不计入 RAG 质量分。

Langfuse 已连接，可记录 trace、工具输入输出、检索来源、模型调用、耗时和 token 用量，并用唯一 thread/session ID 关联 benchmark 样本。批量运行可使用 DeerFlow 自带的嵌入式 `DeerFlowClient.stream()` 直接驱动同一个 Lead Agent 图，绕过 UI 手工输入与本地 Gateway 的 CSRF；脚本需显式加载与 Gateway 相同的扩展快照。它不走 Gateway SSE/浏览器认证，trace 和逐题 JSONL 是结果依据，运行不会自动出现在聊天 UI 列表中。Langfuse 是观察记录，不会自动证明答案正确。

### 最终要产出的评测数据与报告

每次运行生成一个不含密钥、可复现的 run manifest，记录：代码 commit、数据集版本/文件 hash、语料 hash、样本 ID/抽样规则、模型与 prompt 版本、embedding/chunk/top-k 配置、执行时间和依赖版本。

逐题 JSONL 至少包含：

```json
{
  "query_id": "benchmark question ID",
  "retriever": "bm25 | bge_m3_qdrant | no_rag",
  "retrieval_mode": "single_pass | bounded_retry | not_applicable",
  "gold_evidence": [],
  "retrieved_sources": [],
  "retrieval_scores": {},
  "generated_answer": null,
  "answer_scores": {},
  "latency_ms": {},
  "input_tokens": null,
  "output_tokens": null,
  "estimated_api_cost": null,
  "langfuse_trace_id": null
}
```

汇总产物包括：

- 检索和回答的 `summary.json` / `metrics.csv`，分开报告不同阶段与问题类型；
- 三种配置的对比表，报告样本数、指标、耗时和 API 成本，不只报单个平均分；
- 失败样本分析：检索漏证据、无关片段过多、证据齐全但生成错误、应该拒答却猜答、工具循环/失败；
- README 中的下载/索引/运行/复现命令和评分定义；benchmark 原始文件依照其许可证管理，不默认把大语料复制进 Git。

最终可支持的结论应限定为：该检索实现相对 BM25 在指定公开 benchmark、固定配置和已报告样本上是否改善证据召回/答案质量，以及变化的成本。若结果没有提升或存在 trade-off，也如实报告；不把一次 smoke test 或 LangGraph 工作流测试写成答案正确率证据。

## 成本约束

- LLM API 预算约为人民币 100 元，实验需固定模型、控制问题数量并记录调用量。
- 评测早期不默认让另一个 LLM 为每个答案打分；先使用可复现的答案匹配、证据检查或少量人工复核。
- 若使用 embedding，优先评估本地 embedding 与本地向量存储，避免把 embedding 费用误算成免费。
- 任何公开数据集都先核对数据许可、所需语料和评测方式，再决定是否下载或运行。

## 已完成的 RAG 建设与实验记录

### 阶段 1：对齐现有能力（已完成）

读 Lead Agent、工具接入、扩展接口和知识库示例，画出最短调用链，确认现有实现与目标之间的缺口。此阶段不新增依赖。

### 阶段 2：实现最小功能（已完成初版）

已建立一个范围有限的技术资料检索问答路径，通过 DeerFlow 已有扩展点接入。BM25 保留作词法基线；LlamaIndex ingestion/index/retrieval 使用本地 BGE-M3 embedding 和 Qdrant，索引由显式 CLI 命令构建。语料白名单、来源路径和专用 collection 均已落实。

### 阶段 3：验证运行行为（BM25 与 LlamaIndex 最小流程已通过）

此前一次 MiniMax M3 Agent smoke run 验证了 Lead Agent 可完成多轮检索和最终回答，也暴露出回答中夹带错误事实的问题。该 smoke run 不属于 TechQA 数据，不计入 benchmark 指标。此前 blocking I/O 子集有 3 项失败（2 项 TLS context 计数，1 项因本地 subagent registry 不含 `bash` 类型），核心全仓测试分组因耗时中止，不能报告为通过。

### 阶段 4：运行 benchmark 对比（已完成首轮）

TechQA 是本期唯一公开 benchmark。固定的问题快照和完整 corpus 共 910 题，其中 610 题可回答、300 题不可回答。BM25 与 BGE-M3/Qdrant 在同一个完整 v4 run 上各跑单次与 bounded-retry 两臂，生成 3,640 条逐题记录。v4 collection 已从原有 51,200 点断点续建至 74,564 点；评测过程中又因一次 Qdrant `UnexpectedResponse` 中断，保留了已有记录并增加续跑时跳过已完成检索臂的能力，之后从已有记录成功完成全量评测。v5 误开 run 的 collection 已删除；先前列出的失败尝试目录当前已不在外部 `runs` 目录中，完整 BM25、v4 与 calibration run 均保留。

完整检索结果：BGE-M3/Qdrant 的 Recall@1/5/10 为 0.4525 / 0.6689 / 0.7180，BM25 为 0.4295 / 0.5967 / 0.6459；BGE-M3 的 Recall@10 提升 7.21 个百分点，MRR@10 从 0.5003 到 0.5447，nDCG@10 从 0.5355 到 0.5869。两种检索器的 bounded-retry 都没有触发（retry rate=0），所以本次数据证明的是 dense 相对 BM25 的检索变化，不能据此声称重试子图有效。BGE-M3 p50/p95 检索延迟为 77.9/167.0ms，BM25 为 133.9/330.6ms；这是当前本机实现和设置下的测量，不应外推到其他机器或服务部署。

随后完成 2 题 × 3 组的 6 次 MiniMax M3 答案校准（每次最多 1,200 输出 token），记录了输入/输出 token、延迟、引用来源、答案和参考答案。Langfuse 六个 session 均通过 Observations API v2 查到一条 observation，trace 已实际到达云端。此 2 题样本只用于人工检查证据使用和拒答行为，不是统计显著的 answer-quality benchmark；当前没有 EM/F1/RAGAS 全量生成分数，也不扩成 18 次调用。

### 阶段 5：整理成可展示成果（首轮已归档）



## 离一份扎实的上游 PR 还差什么

目前已经有可运行的扩展示例方向：BM25 与 LlamaIndex/Qdrant 两种检索后端、本地 BGE-M3 索引 CLI、`knowledge_search` 接入、受限语料和来源返回，以及 provider 内 bounded-retry LangGraph 子图和 `single_pass` 消融开关。它没有改 DeerFlow 核心 lead-agent 图，也没有声称模型效果提升。

合并前还需要补齐以下证据和收尾：

1. **子图行为验证：**已覆盖首轮命中、首轮无来源后重写并命中、重试后仍为空、重写结果与原 query 相同而不重试，以及 `single_pass` 只检索一次。2026-11-19 定向测试共 39 项通过，Ruff check 及 bundled extension packaging checks 通过。
2. **公开数据实验：**TechQA 全量 BM25、BGE-M3/Qdrant 与 hybrid RRF 六臂对比已完成，结果保存在归档目录；v4 collection 只读复用，核验仍为 74,564 点，六臂共 5,460 条逐题记录。
3. **效果与代价报告：**已完成 6 次 MiniMax M3 校准并保存 token、延迟、答案与 references。两题样本用于人工检查，不作为统计显著的答案质量分数；MiniMax Token Plan 无可靠逐次人民币价格时，只报告 token 数，不虚构 API 费用。
4. **可观测性核对：**Langfuse 六个 calibration session 均在 Observations API v2 中核实各有一条 observation；新增 retriever/grounding span 由离线测试验证字段与隐私边界。逐题检索 JSONL 记录 `attempts`。BM25、dense 与 hybrid 的 bounded-retry retry rate 都是 0；目前没有证据说明重试子图对该数据集有帮助。尚未把新增的 trace spans 通过一次真实 DeerFlow Gateway 对话读回云端验证。
5. **上游适配：**确认例子是否适合放在 DeerFlow 的 bundled extensions 目录、依赖锁定与 CI 是否支持该组合，并按当前 upstream 结构整理干净 diff。当前工作区还有其他未提交改动，不能把整个工作区直接作为这个 PR 的变更集。

在这些工作完成前，这更适合称为个人学习扩展的初版，不应说成已证明有效的上游功能 PR。即使测出子图提升，也应限定结论为该检索路径和该 TechQA 配置下的变化；没有提升时，保留负结果并说明是否值得维护重试逻辑。

## 暂不作为项目目标


- 在尚未跑通功能前宣称某个 benchmark 能证明改动有效；
- 把 pytest 的流程测试分数当作 Agent 答案质量分数；
- 把“Agent 自动改进 Skill”与技术知识问答合并成一个过大的首期项目。

## 生成链路的证据保护（已实现，验证范围受限）

目标是把提示约束升级为可观察、有限成本的证据保护链路：

1. **检索后门控：** 继续保留无可引用结果时的一次 query cleanup 重试；LlamaIndex provider 另支持可选 `minimum_similarity_score`，低分结果可触发同样的有界重试。该阈值按 embedding/corpus 分布校准，默认不设置；分数门槛只是检索信号，不是语义证明。
2. **来源绑定生成：** knowledge tool 明确要求仅依据返回片段、使用本轮有效 citation ID，资料不足时不猜。
3. **生成后 grounding reviewer：** developer-knowledge 插件可选注册 Lead Agent middleware。它只处理本轮实际调用 knowledge tool 的最终回答，校验引用 ID 来自本轮 artifact，并调用配置模型核对事实支持；模型可在同一次 reviewer 调用中尝试一次有据改写，失败或无效时 fail-closed 为拒答。Langfuse trace 标记 `rag_grounding_review`。

`grounding_guard_enabled` 默认关闭，开启后每个 knowledge-backed final answer 最多增加一次模型调用。组件测试覆盖 middleware 注册、当前轮 citation 校验、无效引用拒答、grounded 接受、一次修正和 reviewer 异常 fail-closed。2026-11-19 另用现有 v4 Qdrant collection 和 MiniMax 对一条 TechQA 问题跑过受控检索、生成及 reviewer 调用；Langfuse Observations API v2 读回了 `rag_controlled_answer` 与 `rag_grounding_review` 两条记录。该次是直接调用 provider/model/middleware 的单题管线核验，不是 DeerFlow Gateway/Lead Agent 的真实图端到端运行；本地 Gateway 当时未启动，因此 middleware 顺序及 UI/API 对话链路尚未验证。Qdrant 容器已停回原状态，volume 和 v4 collection 保留。

下一步是用 `grounding_guard_enabled: true` 启动 DeerFlow，并从真实 Lead Agent 对话验证完整 middleware 顺序、引用修正/拒答结果及 Langfuse trace；再对小样本答案做人工校准。当前 reviewer 使用模型自检，不能当作独立真值。整套链路验证前不跑全量生成评测。

### 2026-11-19：RRF、chunk 与 trace 迭代

- 新增 `hybrid_rrf` provider：BM25 与 LlamaIndex/Qdrant 并行检索，再按来源文档做 Reciprocal Rank Fusion；每个检索通道对同一来源最多投一票，最终每个文件只留一个最靠前的 excerpt。RRF 参数和候选数可配置，hybrid 不套用不可比的 BM25/dense 分数阈值。
- benchmark 增加 hybrid 的 single-pass 与 bounded-retry 两臂，支持只读复用已完成 collection，并先验证确定性 chunk IDs。对照 run `techqa-hybrid-rrf-v1-20261119` 读取原 v4 collection，独立写新 run 文件，不重建、不写入、不清理 v4。
- 对 v4 全部 74,564 个 chunk 用 pinned BGE-M3 tokenizer（含 special tokens）作长度审计：p50=447、p90=561、p95=587、p99=643、max=901；19,041 个（25.54%）超过 embedding 的 512 token 上限。这说明旧索引的 SentenceSplitter 计数器和 embedding tokenizer 不一致，有截断风险。审计不含语料文本并保存于外部 `chunk-audit-v4.json`。未来新索引的 SentenceSplitter 显式使用 BGE tokenizer，限制 `chunk_size <= embedding_max_length`；v4 保留作为旧配置基线。
- 对 28,481 篇文档用新 SentenceSplitter 做完整只读预估：85,236 chunks，p50=约 400、p95=470、max=488，超 embedding 512 上限为 0；比旧 v4 多 10,672 chunks（14.3%）。预估 JSON 与脚本归档在 `C:\dev\deerflow-benchmark-results\techqa-v4-20261118\chunking-preflight-bge-tokenizer.json` 和 `scripts/chunking_preflight.py`。该步骤仅 CPU tokenizer；正式对比需要新 collection 和约 14.3% 更多向量。
- 610 条 TechQA context 全都能在源文件中找到；只有 217 条完整 context 能装进单个 chunk。context 往往是整篇长源文档而非最小 gold evidence span，因此该比例不能被当成 chunking 质量指标。
- Langfuse 新增 retriever observations（query、backend、mode、top-k、命中来源和次数）以及 `rag_grounding_guard` span（draft、来源标识/长度、结果）；hybrid 下两个召回通道作为内层 observation。excerpt 正文不重复写入 guard span。39 项定向测试及 Ruff 检查通过。
- 完整 run `techqa-hybrid-rrf-v1-20261119` 已结束，完整记录 5,460 条（六臂各 910）。hybrid single-pass 的 Recall@1/5/10=0.4738/0.6738/0.7443，MRR@10=0.5594，nDCG@10=0.6039；对比 dense，Recall@10 +2.62 个百分点、MRR@10 +0.0147、nDCG@10 +0.0170。hybrid p50/p95=468.9/1,092.1ms，dense 为 263.7/644.5ms；这是本机 CPU 的端到端两路查询耗时，不应泛化。各 bounded-retry 臂 retry rate 均为 0，因此子图重试没有产生收益。此次不调用 MiniMax/DeepSeek 生成 API。
- Benchmark 对照为受控融合：BM25 与 dense 都在固定的 v4 LlamaIndex chunk 节点上排名，RRF 再按 gold source document 融合；live hybrid provider 的 lexical BM25 chunker 可与 dense chunk 不同。结果足以说明这组已固定 chunk 上的 RRF 检索变化，但在把指标描述成部署版端到端性能前，需让 benchmark 与 live hybrid 的 lexical chunk 配置一致并重新配对评测。

## 最终建库前的待决策记录

以下问题在最终运行前提出；运行后的结果与下一步判断以 [最终评测报告](techqa-final-evaluation-report-2026-11-21.md) 为准。

1. BGE-M3/Qdrant 在此固定 TechQA 设置下的 gold-document Recall@10 比 BM25 高 7.21 个百分点；是否要进一步用分层 bootstrap 或置信区间检查这项差异的稳定性？
2. 两题 MiniMax 校准只适合人工检查；若要回答生成质量是否提升，下一步应先固定一个更大且可负担的 held-out 样本和确定性/人工评分方法。bounded-retry 没有触发，是否应从首版扩展默认功能中移除或改成更有针对性的重试条件？

## 最后一轮重建与评测计划

### 目标与现有证据

把“80 分”固定定义为 TechQA answerable 子集上的 gold-source-document Recall@10 ≥ 0.80；这不是生成答案正确率，也不是 leaderboard 排名承诺。当前 v4 hybrid Recall@10=0.7443，对应 454/610 条问题找回 gold 来源；目标约 488/610，差约 34 条。

当前代码已有 BM25+dense RRF rank fusion，但**没有 cross-encoder reranker**。RRF 是把多个召回列表合并排序，不是一个读 query 与 passage 后重新判断相关性的 reranker。另有可选的生成后 grounding reviewer，它检查答案证据与 citation，也不负责重排候选。现有 bounded-retry 子图只检查“有无可引用的非空来源”，最多清理 query 并重试一次；它不判断证据语义上是否足够回答。

v4 的两个 top-10 候选列表（BM25 与 dense）并集只覆盖 476/610，Recall=0.7803。因此在每路仅取 top-10 时，任何重排或 RRF 权重都无法达到 0.80；必须让分块修正带来新的可检索 evidence，或先把候选池扩到 20/50/100。已有 v4 全量指标继续作为历史基线；旧 collection 后续可在实验归档完成后清理。

### 一次性准备：索引前把实现和评测协议定好

1. 固定 TechQA revision、问题/语料 hash、模型 revision 和本计划的指标，代码修改及离线测试先完成，正式建索引后不再改 chunk 参数。
2. 按 gold source filename 分组切出 development 与 locked evaluation 集，避免同一来源文档的题跨集合。impossible 问题按稳定 question ID 分层分配。TechQA 只有一个公开 `train` split；项目此前已经看过全量 v4/RRF 聚合结果，所以最终子集应称为 locked evaluation，而不宣称是完全未接触的隐藏 test set。
3. 先扩展 benchmark 接口，让 `candidate_k`（每路初召回数量）、最终 `top_k=10`、Qdrant `hnsw_ef` 和 `exact` 搜索选项分开；记录 candidate Recall@k、gold 文档是否进入候选集、final Recall@10、MRR@10、nDCG@10、p50/p95、embedding 与搜索耗时。对这些接口做离线测试并用小 fixture dry run。
4. 冻结 RRF 为默认等权 `k=60`。如果要试权重，只在 development 集上选一次；locked evaluation 只跑基线和 development 选出的方案。

### 唯一一次新建向量 collection

- 新 run ID / collection，例如 `techqa-bge-tokenizer-final-20261119` / `techqa_0b5bbc84_bge_tokenizer_final_20261119`；不复用 v4 collection，不覆盖 v4，不碰 Sigma Agent memory。
- 同一 NVIDIA TechQA 固定语料（28,481 documents），BAAI/bge-m3 原 revision，chunk size=512、overlap=64；SentenceSplitter 按 BGE tokenizer 并计 special tokens，embedding max length=512。只允许使用已做过完整 tokenizer preflight 的设定：85,236 chunks，token 长度 p50=400、p95=470、max=488、超限=0。
- 新 collection 只 build 一次；所有 dense、hybrid、候选深度和 reranker 查询都复用这批点，不为每个方案重算 embedding。GPU batch 先用保守值 2；run manifest 保存参数和 chunk/vector 数。结果及快照全部写到 `C:\dev\deerflow-benchmark-results`，不在仓库存数据集。
- 若索引中断，将 run 标成 incomplete 并保留容器/volume/缓存/已有点，按原 run ID 续跑；不把部分索引计入分数。完成评测与归档后再决定是否停容器或清理旧 collection。

### Qdrant 参数：哪些纳入，哪些不值得为它重建

| 选项 | 是否可能改变效果 | 本轮决定 |
|---|---|---|
| cosine 改 dot | 当前 LlamaIndex `HuggingFaceEmbedding` 的 `normalize` 默认是 `True`；Qdrant cosine 也会归一化。因此两者对同一归一化向量应有相同排序，改 dot 不是 Recall 提升方案。 | 保持 cosine，确保与 v4 配置可比。 |
| `hnsw_ef` | 查询时探索更多邻居，可能提高 ANN 对精确近邻的召回，但延迟会增加。 | 在同一 collection 上比较默认约 100 与 256；另在固定子集用 `exact=true` 对照，判断 HNSW 是否真漏掉 dense 邻居。不重复建向量。 |
| HNSW `m` / `ef_construct` | 建图时精度、内存和索引时间的折中；改动可能重建 HNSW。 | 先保留默认配置（常见默认 m=16、ef_construct=100）。只有 exact 对照显示 ANN 是主要损失时才考虑；用户要控制重建成本，所以本轮不把它作为默认变量。 |
| quantization | 降低向量内存/磁盘，可能损失召回；重评分可缓和，但增加配置维度。 | 不为提升 Recall 开启。先确认容量足够；若容量不足，将量化作为资源优化单独报告，不能跟 chunk/RRF 分数混算。 |
| BGE-M3 sparse / ColBERT multi-vector | 这是新增检索表示，不是距离度量旋钮；BGE-M3 支持 dense、sparse、multi-vector，但需要模型输出、collection schema、索引和代码一起调整。 | 本轮先不加，避免把新表示与修正切分混成一个结论。现有 BM25 已提供词法通道。若本轮候选池仍低于 0.80，再把 sparse 作为下一项研究。 |

### 一次建库后的固定实验矩阵（实际执行记录见报告）

最终运行已于 2026-11-21 完成：只新建一次 corrected-chunk collection，固定 `candidate_k=50`、`hnsw_ef=100`，在完整 910 行 train split 上对比 BM25、BGE-M3 dense、RRF、RRF+cross-encoder。为遵守一次性重建和预算约束，本轮没有扫 candidate 20/100、`hnsw_ef=256` 或 `exact=true`。指标、RRF 结果与 reranker 回归详见独立报告。此数据是公开 train/dev 评测，不是未接触的 locked test。

1. 在 development 集比较 corrected-chunk BM25、dense、BM25+dense RRF；hybrid 每路候选 `candidate_k=20/50/100`，最终输出保持 top-10。先看候选池上限是否超过 0.80。
2. 用本地 `cross-encoder/ms-marco-MiniLM-L-6-v2` 对 candidate_k=50 的 RRF union 重排到 top-10。记录额外模型下载、CPU/GPU 时延及显存；若候选池本身低于目标，停止 reranker 调参，因为它无法召回池外 gold 文档。
3. 只在 development 集的固定子集对比 Qdrant HNSW `hnsw_ef=100/256` 与 `exact=true`，量化 ANN 相对精确近邻的候选召回差异。根据 development 选定一个 search setting 后，locked evaluation 不再扫描 HNSW 参数，只跑选定配置。HNSW 只影响是否找到 dense 向量的近邻，不会恢复 chunk 已截掉的文字，也不会修复 gold chunk 根本不存在的问题。
4. development 只选一个最终检索配置；locked evaluation 一次性报告 BM25 / corrected dense / corrected RRF / selected rerank 的 Recall@1/5/10、MRR@10、nDCG@10、候选池 recall、p50/p95 以及必要的 impossible-query false retrieval。若分数不到 0.80，也保留结果并据错误样本定位，不再重建第三个 collection。
5. 这一轮只验证 retrieval 与向量检索近邻质量，不调用 MiniMax/DeepSeek 生成 API。检索配置冻结后再单独做小样本生成评测和 Langfuse 检查。

流程代码已按 `BM25/dense 并行召回 → RRF 合并/去重 → 可选本地 cross-encoder 重排 → 证据充分性判断 → 不足时最多一次 query cleanup/retrieve → 主 Agent 基于来源作答 → citation/grounding 校验` 实现于 developer-knowledge 扩展。Reranker 默认关闭，使用 `cross-encoder/ms-marco-MiniLM-L-6-v2`、可选 `sentence-transformers` extra、`auto/cuda/cpu` 设备、batch size 与最大序列长度配置；候选深度独立于最终 `max_results`，范围到 100。Langfuse retriever metadata 记录 attempts、evidence status、retry reason 和 candidate count。可选 reranker score gate 未校准时保持关闭；低分证据重试一次仍不足时子图返回空结果。

开发者问题调查工作流示例已补充到仓库：`skills/public/deerflow-issue-investigation/SKILL.md` 指导 Lead Agent 取证、按需委派、在 shell 执行前等待审批并恢复同一线程；扩展示例目录里的 `workflow-config.example.yaml` 定义只读文档/源码子 Agent、`hitl_approval` 强制审批 bash，以及 SQLite subagent checkpoint history；`WORKFLOW_ACCEPTANCE.md` 给出拒绝/批准/恢复/可选 Gateway 重启的验收步骤。配置示例不自动覆盖用户 `config.yaml`，因为审批策略和 checkpoint 存储是 Gateway 运维配置。需注意子 Agent checkpoint history 仅用于历史检查，不自动恢复失败中的子 Agent；审批暂停后的恢复由 DeerFlow 主线程 checkpoint 负责。

本轮实际结果说明，RRF 的 candidate Recall@50=0.8721，但最终 Recall@10=0.7230，略低于 dense 的 0.7262；cross-encoder 将 Recall@10 降到 0.6869 且增加延迟，因此默认关闭。小样本生成校准又发现 RAG arms 对不可回答题仍可能作答。下一步应优先分析逐题召回/重排错误，并在实际 DeerFlow 子图上验证证据充分性门控、有限重试与 citation 校验，重点覆盖不可回答题；不能把两题生成校准称为总体质量分数。不要据本轮结果再重建向量 collection。

### 参考实现

- Qdrant [Collections](https://qdrant.tech/documentation/manage-data/collections/) 说明可用距离及 cosine 对归一化向量的实现；[Search](https://qdrant.tech/documentation/search/) 提供 `hnsw_ef` 与 `exact` 查询选项；[Indexing](https://qdrant.tech/documentation/manage-data/indexing/) 说明 `m`、`ef_construct` 及重建成本；[Hybrid Queries](https://qdrant.tech/documentation/hybrid-queries/) 说明 dense/稀疏/全文混合、RRF 与权重调参。
- FlagEmbedding [BGE-M3 inference](https://github.com/FlagOpen/FlagEmbedding/blob/master/examples/inference/embedder/README.md) 展示 dense、sparse 和 ColBERT 多向量输出。当前不引入这些额外向量通道，因为本轮已经有 BM25 词法对照。
- LlamaIndex [Node Postprocessors](https://developers.llamaindex.ai/python/framework/module_guides/querying/node_postprocessors/node_postprocessors/) 展示本地 cross-encoder reranking；Qdrant [reranking 课程](https://qdrant.tech/course/beginners/module-6/ranking-and-reranking/)强调 reranker 只能重排候选，候选数是延迟成本旋钮。RAGFlow [retrieval testing](https://github.com/infiniflow/ragflow/blob/main/docs/guides/dataset/retrieval_testing.md)可参考其将 chunk/召回/阈值/rerank 分开调试的流程。
# 当前索引状态（2026-11-24）

已清理旧版 Qdrant collection `techqa_0b5bbc84_techqa_dense_v4_20261118`，只保留当前 tokenizer-aware collection `techqa_0b5bbc84_bge_tokenizer_final_20261121`（85,236 points）。旧版 v4 的评测归档仍保留在 `C:\dev\deerflow-benchmark-results\techqa-v4-20261118`，供历史结果复核；没有删除语料、模型缓存或未完成 run。后续迭代复用当前 collection，先处理候选召回、排序和证据选择，不重建索引。

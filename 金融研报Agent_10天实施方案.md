# 金融研报 Agent：10 天极速落地方案

## 一、剪裁策略：留什么 vs 砍什么

| 模块 | 4 周完整版（砍掉/简化） | 1–2 周极速高含金量版（必须保留） |
| --- | --- | --- |
| **语料规模** | 爬 200–300 份 PDF | **精选 20–30 份代表性 PDF**：3 个行业各选 2 家龙头公司，配齐年报、季报、行业研报，覆盖多栏与复杂财务表即可 |
| **PDF 解析** | 复现 RAGFlow DeepDoc 视觉模型 | **PyMuPDF + pdfplumber 轻量解析**：提取文本与结构化 Markdown 表格，手写“表格不被切断”的保护切块逻辑 |
| **检索与索引** | 对比 FAISS Flat / IVF / HNSW，部署 Milvus / ES | **纯内存 FAISS（Flat）+ rank_bm25 + bge-reranker-v2-m3**：小数据量跑 IVF 没意义，省下时间理解原理 |
| **Agent 架构** | 多角色复杂 Multi-Agent 群聊 | **单图多节点 LangGraph 状态机**：`Router → Planner → Parallel Researcher → Critic → Writer`，逻辑清晰且易调试 |
| **工具集** | 对接大量外部 API | **2 个必选工具**：① 带公司、年份元数据过滤的研报检索 `search_reports`；② 精确核算工具 `python_calculator`，用于处理数值计算 |
| **评测与观测** | 手写 120 条题，私有部署 Langfuse | **45 条三类精选评测集**：事实、对比、汇总各 15 条，LLM 辅助生成、人工核对；用 Langfuse 云端免费版或自写 Callback 统计耗时与 Token |
| **前端演示** | 前后端分离 React / Vue | **FastAPI（SSE 流式接口）+ Streamlit 极简前端**：实时显示节点流转与溯源页码 |

## 二、10 天（1.5–2 周）极速落地排期

### 阶段一：复杂 PDF 解析与 Hybrid RAG 底座（Day 1–3）

#### Day 1：数据准备 + 表格保护切块

- 从东方财富、巨潮资讯下载 **20–30 份 PDF**。例如：宁德时代 / 比亚迪、中芯国际 / 北方华创、贵州茅台 / 美的集团。按 `行业_公司_年份_报告名.pdf` 命名，便于抽取 Metadata。
- 用 `pdfplumber` 单独抽取页面表格，转为 Markdown 格式；用 `PyMuPDF` 提取正文并剔除页眉页脚。
- 实现**表格保护切块**：
  - 正文按 512 token、100 overlap 切分。
  - 遇到表格则整体保留，或按行附加表头切分。
  - 每块绑定 `{doc_name, company, year, page, chunk_type}`。

#### Day 2：混合召回 + Rerank 链路

- 本地加载或调用 `bge-large-zh-v1.5`，建立 FAISS 索引，搭配 `jieba` 分词建立 `rank_bm25` 索引。
- 实现 3 种召回模式开关：纯向量、纯 BM25、**RRF 融合混合召回**。
- 末尾接入 `bge-reranker-v2-m3`，取 Top-5。
- 设置**低置信度分数阈值**，低于阈值时触发拒答或重查。

#### Day 3：构建 45 条评测集 + 跑出第一组量化表

- 针对手头 PDF 构造 **45 条**评测数据：

  ```text
  (query, type, gold_doc, gold_page, gold_answer)
  ```

- 事实型、对比计算型、跨文档汇总型各 15 条。
- 跑脚本产出 **2 张核心实验表**：
  1. `chunk_size`（256 / 512 / 1024）对比表。
  2. 纯向量、纯 BM25、混合召回、混合 + Rerank 的 `Recall@5` 对比表。

### 阶段二：LangGraph 有环编排、工具与上下文治理（Day 4–6）

#### Day 4：工具封装 + 结构化输出

- 封装 `search_reports(query, company=None, year=None)`：
  - 把 Day 2 的混合 RAG 包装成带 Metadata 预过滤的工具。
  - 附带清晰的 Docstring 和 Pydantic 参数校验。
- 封装 `python_calculator(expression)`：
  - 使用安全表达式求值，如 `numexpr` 或受限 `eval`。
  - 专门处理同比、环比、毛利率差值等计算。
  - 参数出错时返回可读错误提示，引导模型修正。

#### Day 5：搭建 LangGraph 有环状态机

- 定义全局 `AgentState`，包含：

  ```text
  query
  route
  sub_tasks
  evidence_notes
  scratchpad_id
  retry_count
  messages
  ```

- 挂载 `SqliteSaver`，实现多轮会话持久化。
- 串联 5 个核心节点：

| 节点 | 职责 |
| --- | --- |
| **Router** | 简单事实问句直接单步检索；复杂对比、汇总问句进入 Planner |
| **Planner** | 使用 `with_structured_output` 拆解 2–4 个子任务，指定目标公司与年份 |
| **Researcher** | 使用 `asyncio.gather` 或 LangGraph `Send`，异步并发执行子任务检索与计算 |
| **Critic（反思条件边）** | 检查召回分数与证据覆盖度；不足且 `retry_count < 2` 时改写 Query，返回 Researcher 重查；超限则拒答或保守作答 |
| **Writer** | 按 `[文档名, P.页码]` 格式生成带溯源的最终答案 |

#### Day 6：落地 Context Engineering（压缩与记忆）

- **工具长返回裁剪 + Scratchpad**：
  - 对检索出的长段落、大表格做字段过滤与要点抽取。
  - 仅把 `{核心指标, 关键句, 页码}` 写入主 State。
  - 原始全文存入本地字典或 SQLite，作为外部 Scratchpad，需要核对细节时按 ID 回查。
- **多轮对话记忆压缩**：
  - 对话超过 3 轮时，保留最近 2 轮原文。
  - 将更早历史异步压缩为增量摘要，写回 State。

### 阶段三：异步流式、工程容错与极简前端（Day 7–8）

#### Day 7：FastAPI SSE 流式接口 + 三道容错防线

- 用 FastAPI 暴露 `/chat/stream` 接口，调用：

  ```python
  graph.astream_events(..., version="v2")
  ```

- 通过 **SSE** 分类型推送事件：
  - `status`：实时推送“正在并发检索宁德时代与比亚迪财报……”等状态。
  - `token`：逐步推送回答文本。
- 加上 3 个工程兜底：
  1. 图运行配置 `recursion_limit=12`，防止死循环。
  2. LLM 调用绑定 `.with_retry()` 指数退避重试与 `.with_fallbacks()` 备用模型降级。
  3. 工具层捕获异常，转为模型可读反馈。

#### Day 8：极简 Demo 界面 + 链路可观测

- 用 **Streamlit** 对接 FastAPI SSE 流：
  - 左侧选择行业、查看历史会话。
  - 右侧折叠展示 Agent 步骤、工具调用入参、召回来源页码与最终回答。
- 接入 **Langfuse** 或自写轻量日志装饰器，自动记录：
  - 每次请求的各节点耗时。
  - 总延迟，包括 TTFT / Total Latency。
  - 输入、输出 Token 数。

### 阶段四：对比评测、Badcase 复盘与包装收尾（Day 9–10）

#### Day 9：完成 Agent 维度对比实验

在 Day 3 的 45 条评测集上完成 **3 组对比**：

| 实验 | 对比指标 |
| --- | --- |
| **纯静态 RAG vs LangGraph Agent** | 重点观察对比计算型、汇总型问句的端到端准确率 |
| **Context 压缩前 vs 压缩后** | 总 Token 消耗降幅与回答忠实度，可使用 LLM-as-a-Judge 辅助评分 |
| **子任务串行 vs 异步并发** | 多公司对比类问句的端到端响应耗时 |

#### Day 10：整理 Badcase 池 + 架构图 + GitHub README

- 从评测错题里挑出 **8–10 个真实 Badcase**，例如表格跨页断裂、同义词空召回、年份过滤漏传、计算幻觉等。
- 按下列结构整理：

  ```text
  问题 → 根因 → 修复方案 → 修复后效果
  ```

- 绘制清晰的架构流程图。
- 编写包含实验数据表的 `README.md`。
- 推送至 GitHub，将真实实验结果填写到简历中。

## 三、最小高含金量代码目录骨架

整个项目控制在 **12 个核心代码文件以内**，便于阅读代码和演示：

```text
fin-research-agent/
├── data/
│   ├── raw_pdfs/                  # 20–30 份精选金融研报/年报 PDF
│   └── eval_dataset.json          # 45 条三类评测集
├── src/
│   ├── ingestion/
│   │   ├── pdf_parser.py          # PyMuPDF + pdfplumber 表格保护切块
│   │   └── indexer.py             # 构建 FAISS + BM25 索引并持久化
│   ├── retrieval/
│   │   └── hybrid_retriever.py    # 向量 + BM25(RRF) + BGE-Rerank + Metadata 过滤
│   ├── agent/
│   │   ├── state.py               # AgentState 定义 + Scratchpad 暂存
│   │   ├── tools.py               # search_reports & python_calculator (Pydantic)
│   │   ├── context_manager.py     # 长返回裁剪 + 多轮历史增量摘要
│   │   └── graph.py               # LangGraph 状态机
│   └── api/
│       └── server.py              # FastAPI + SSE 流式推送 + 容错配置
├── eval/
│   ├── eval_rag.py                # 切块 & 召回 Recall@5 评测脚本
│   └── eval_agent.py              # 准确率 / Token 压缩率 / 并发耗时对比脚本
├── app_ui.py                      # Streamlit 极简演示前端
└── README.md                      # 架构图 + 实验对比表 + Badcase 复盘
```

## 四、10 天结束后的 4 项面试产物

1. **一张切块与召回实验表**：掌握 `256 / 512 / 1024` 和“纯向量 → 混合 → Rerank”的实际 Recall 变化。
2. **一张 Agent 收益对比表**：用实验数据评估单步 RAG 与 Agent 在对比、汇总题上的差异，以及并发和上下文压缩对延迟、Token 的影响。
3. **一份 8–10 条真实 Badcase 复盘**：覆盖解析、检索、工具、幻觉四个环节。
4. **一个现场可运行的流式 Demo**：展示 Router 分流、并发工具调用、Critic 重查和最终页码溯源。

## 五、启动 Day 1 前需确定的配置

- 使用的大模型 API，如 DeepSeek、Qwen 或 OpenAI。
- BGE 向量模型与重排模型是否在本地运行。

确定后，可按上述目录启动 Day 1，先实现 `pdf_parser.py` 的表格保护切块，再逐步完成 `state.py` 与 `graph.py` 的核心起步代码。

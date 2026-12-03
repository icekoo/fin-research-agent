# 金融研报 Agent

## 系统架构概览

项目面向跨 4 大行业共 40 份财报与研报（10,545 个切片）构建五节点 Agentic 推理流水线，结合混合检索路由、符号计算沙盒、规则核验与评测回归闭环，保障复杂金融问答的数值准确性与溯源可靠性。

```mermaid
flowchart LR
    subgraph Corpus["语料与索引底座（4行业 · 40份 · 10,545切片）"]
        A1["财报与研报解析<br/>父子表与单位继承"] --> A2["混合检索索引<br/>BM25 + Dense + RRF"]
    end

    subgraph Agent["LangGraph 五节点推理链路"]
        B1["1. Planner<br/>多财期过滤与研报路由"] --> B2["2. Retriever<br/>派生科目展开与多样性均衡"]
        B2 --> B3["3. Calculator<br/>AST沙盒与多指标变量约束"]
        B3 --> B4["4. Writer<br/>水位裁剪与动态输出预算"]
        B4 --> B5{"5. Critic<br/>确定性溯源与拒答分级"}
        B5 -- "定向重试" --> B4
    end

    A2 --> B2
    B5 -- "通过 / 合法拒答" --> C1["最终输出与引用"]

    subgraph Eval["评测与回归闭环"]
        D1["36题三类型评测集<br/>24数值 · 6综述 · 6陷阱"]
        D2["15条 Badcase 错误归因库<br/>332项自动化单测"]
        D1 <--> D2
    end

    B5 -. "归因与回归验证" .-> D2
```

后续项目开发以本目录为根目录：`D:/shixi/fin-research-agent/`。

## 目录结构

```text
fin-research-agent/
├── data/
│   ├── raw_pdfs/                 # 已有官方财报与行业研报
│   ├── tokenizers/               # 已有正文切块 tokenizer
│   ├── parsed_md/                # 全量逐文档 Markdown、结构化解析、诊断
│   ├── chunks/                   # 逐文档 JSONL、all_chunks.jsonl、父表
│   ├── index/                    # 预留，尚未建索引
│   └── eval_dataset.json         # 当前为空列表，待补充三类评测样本
├── src/
│   ├── ingestion/
│   │   ├── pdf_parser.py         # 已有：逐页解析和异常记录
│   │   ├── corpus_ingestion.py   # 已有：全量编排、繁转简与金融 JSONL 导出
│   │   ├── indexer.py            # 待实现：FAISS + BM25 索引与持久化
│   │   ├── block_links.py        # 已有：内容块身份、顺序与前后关联
│   │   ├── table_processing.py   # 已有：表格元数据、跨页合并与保护切块
│   │   └── text_chunking.py      # 已有：真实 tokenizer 正文切块
│   ├── retrieval/
│   │   └── hybrid_retriever.py   # 待实现：混合检索、RRF、重排与过滤
│   ├── agent/
│   │   ├── state.py              # 已有：SubQuery / EvidenceItem / CalcResult / CriticVerdict / AgentState
│   │   ├── tools.py              # 已有：LLM 客户端、检索适配、AST 白名单计算沙盒
│   │   ├── nodes.py              # 已有：Planner / Retriever / Calculator / Writer / Critic
│   │   ├── context_manager.py    # 已有：上下游上下文预算（总/单条上限 + 按公司均衡裁剪）
│   │   └── graph.py              # 已有：LangGraph 状态机 + CLI
│   └── api/
│       └── server.py             # 待实现：FastAPI + SSE
├── eval/
│   ├── pdf_checks/               # 已有：PDF 样本检查点
│   ├── eval_rag.py               # 待实现：切块与检索评测
│   └── eval_agent.py             # 待实现：Agent 质量、耗时与 Token 评测
├── scripts/
│   ├── process_all_pdfs.py       # 全量批处理、恢复与汇总
│   ├── audit_corpus.py           # 来源、ID 和 JSONL 完整性检查
│   └── validate_pdf_pages.py     # 已有：可运行的 PDF 样本验证入口
├── tests/                        # 已有：解析后处理与关联、切块测试
├── output/                       # 已有：样本解析和切块结果
├── 具体实施/                     # 已有：实施方案及验证记录
├── 参考资料/                     # 已有：RAGFlow 等参考材料
├── app_ui.py                     # 待实现：Streamlit 前端
├── requirements-pdf-validation.txt
├── 金融研报Agent_10天实施方案.md
└── README.md
```

## 当前状态与后续开发约定

- PDF解析、混合视觉兜底、来源关联和分块已实现；检索、Agent、API及前端仍为后续开发模块。
- 现有数据、代码、测试和验证结果继续保留。
- 正式解析逻辑位于 `src/ingestion/pdf_parser.py`，复用已有解析辅助模块。
- 全量入口是 `scripts/process_all_pdfs.py`；单页样本验证仍使用 `scripts/validate_pdf_pages.py`。
- 全量产物在 `data/parsed_md/`、`data/chunks/`；独立样本结果仍位于 `output/pdf/byd_pages_9_12/`。
- 未确认的财期、会计准则及审计状态留空。检索版本按真实输入长度为前缀、特殊 token 预留空间；无法容纳的完整单行仍保留原文并标记 `embedding_ready=false`，不静默截断。
- 原始 512/100 实验基线单独保存在 `data/chunks/baseline_512/`；最终检索正文预算按文档记录在 `chunking_config.json` 中，不能将实际预留后的预算冒称为固定 512。
- 其他模块按上述职责补充；`data/eval_dataset.json` 当前为 `[]`，没有生成虚构评测样本。

## 方案与验证文档

- [10 天实施方案](金融研报Agent_10天实施方案.md)
- [40 份 PDF 语料清单与入库规范](具体实施/36份PDF语料清单与入库规范.md)
- [表格元数据、跨页合并与行组切块](具体实施/表格元数据_跨页合并与行组切块.md)
- [正文与表格内容块关联](具体实施/正文与表格内容块关联.md)
- [正文 512 token + 100 overlap 验证](具体实施/正文512token与100overlap切块验证.md)
- [RAGFlow 参考](参考资料/RAGFlow_DeepDoc解析_检索融合与评测参考.md)

## 全量 PDF 处理

使用已安装 `requirements-pdf-validation.txt` 中依赖的 Python，在项目根目录执行：

```powershell
python scripts/process_all_pdfs.py --hybrid --workers 2
python scripts/audit_corpus.py
```

桌面内置解释器的额外依赖目前位于 `D:/shixi/tmp/pdf-validation-deps`，使用该解释器时需设置 `PYTHONPATH`。在自己的 Python 虚拟环境安装依赖后无需此设置。

混合路径还需安装 `requirements-deepdoc-sample.txt`，并运行 `python scripts/download_deepdoc_models.py` 下载固定版本的本地视觉权重。不带 `--hybrid` 时使用规则解析；全量强制刷新加 `--force`。

2026-12-02全量更新：40份、4209页，生成10657块，视觉校验恢复194张表；64项测试及来源完整性审计通过。仍有候选、超长块和元信息待复核，不能据此宣称所有财务单元格已人工验真。512/100基线已同步当前解析版本。

- [最新全库汇总](output/pdf/full_hybrid_refresh_20261202/全库混合解析与复核汇总.md)
- [最新待复核位置](output/pdf/full_hybrid_refresh_20261202/全库待复核位置.md)
- [规则与视觉混合解析说明](具体实施/规则与视觉混合解析说明.md)

相同文件和配置的成功产物可复用；`--force` 强制重算。修改解析代码或元数据规则后应使用 `--force`，不能直接沿用旧缓存。目录内所有 `.pdf` / `.PDF` 均被扫描，实际数量以扫描结果为准。

- [全量处理与验收说明](具体实施/全量PDF处理与验收.md)
- [处理报告](data/processing_report.json)
- [完整性审计](data/corpus_audit.json)
- [待复核清单](data/review_queue.json)
- [文档清单](data/document_manifest.json)
- [汇总检索块](data/chunks/all_chunks.jsonl)

## Agent 端到端问答（LangGraph MVP）

确定性状态机：`Planner → Retriever →(needs_calc)→ Calculator → Writer → Critic`，Critic 最多回退 1 次（缺证据回 Retriever、表述/口径/引用问题回 Writer），之后强制收敛。

```powershell
# 单题（全量索引，hybrid）
.\scripts\py.ps1 -m src.agent.graph --index-dir data/index --mode hybrid --question "美的集团2025年营业总收入和归母净利润是多少？"

# MVP 5 题 + 语料外陷阱题，结果落 JSON
.\scripts\py.ps1 -m src.agent.graph --index-dir data/index --mode hybrid `
  --queries eval/mvp_queries.json `
  --question "美的集团2027年一季度净利润是多少？" `
  --json-out eval/reports/agent_mvp_run.json
```

- LLM 走 `.env` 的 `DEEPSEEK_API_KEY` / `DEEPSEEK_BASE_URL` / `DEEPSEEK_MODEL`；未配置时 Planner 退回规则拆解，Writer 明确拒答而不是编造。
- 计算只经 `run_python_calc` 的 AST 白名单沙盒（禁 import / 属性访问 / 循环 / 字符串），Writer 严禁心算。
- Critic 先做确定性核查（引用页码是否在召回证据内、金额能否回溯到证据或沙盒输出），再交给 LLM 复核。
- Dense 网关不可用时自动降级 BM25（trace 标记 `degraded`），不会让整条链路崩掉。
- 依赖：`requirements-agent.txt`（`langgraph` + `pytest`），装到 `D:/shixi/tmp/agent-deps`，`scripts/py.ps1` 已加入 `PYTHONPATH`。

### 验证与防退化（EDD）

```powershell
# 全量单测
.\scripts\py.ps1 -m pytest tests -q

# 对比两次运行：状态退化、证据/引用/篇幅塌陷、检索指标下降都会报出来
.\scripts\py.ps1 eval/compare_runs.py `
  --base eval/reports/agent_mvp_run.json `
  --new  eval/reports/agent_mvp_run_v3.json

# 只看 markdown 表，直接贴进 dev_log
.\scripts\py.ps1 eval/compare_runs.py --base <base.json> --new <new.json> --markdown
```

- 每次运行的结束行按四类统计，不再用"passed critic"一个数掩盖问题：
  `answered_pass` / `answered_warn` / `valid_refused`（语料无答案，正确拒答）/ `error_refused`（LLM 或依赖故障，**算失败**）。
  出现 `answered_warn` 或 `error_refused` 时进程退出码为 1，CI 里能直接拦住。
- `compare_runs.py` 支持 agent 报告（`--json-out` 产物）和检索报告（`eval_rag.py` 产物）；
  只要有一题退化就返回退出码 1，`--strict` 连 warning 也一起算失败。
- 真实踩过的坑与对应回归测试见 [docs/badcase_ledger.md](docs/badcase_ledger.md)（BC-001 ~ BC-015）。

### Golden Dataset 与 Plain vs Agent 对照评测

36 题跨行业评测集（[eval/golden_queries.json](eval/golden_queries.json)）：4 板块 × 5 题型，
`fact 10 / compare_calc 8 / cross_period_calc 6 / summary 6 / trap_refusal 6`，前 5 题沿用 MVP 原题。
**所有 `gold_docs` / `gold_pages` / `expected_numbers` 均由脚本从 `data/chunks/all_chunks.jsonl`
原文核实后写入，并由校验器每次重新核对**，不允许手写猜测。

```powershell
# 校验 golden 集（文档名、页码是否真实存在于索引 / chunk，题型配比是否正确）
.\scripts\py.ps1 eval/verify_golden.py

# 对照组：Plain RAG（不拆子查询、不做实体/财期过滤、不进 Calculator、不做 Critic 复核）
.\scripts\py.ps1 eval/run_plain_rag.py --queries eval/golden_queries.json `
  --mode hybrid --top-k 5 --workers 3 `
  --json-out eval/reports/plain_golden.json

# 实验组：Agentic RAG（同一索引、同一 LLM、同一证据渲染，只是多了 5 节点流程）
.\scripts\py.ps1 -m src.agent.graph --queries eval/golden_queries.json `
  --mode hybrid --top-k 5 --workers 3 `
  --json-out eval/reports/agent_golden.json

# 并排对照表（检索命中 / 财期纯净度 / 数值单位准确率 / 引用忠实度 / 拒答准确率+误拒率 / 时延）
.\scripts\py.ps1 eval/score_eval.py `
  --plain eval/reports/plain_golden.json `
  --agent eval/reports/agent_golden.json --markdown
```

- **抽样**：`--ids q4,q16,q31` 只跑指定题；`--limit 5` 只跑前 5 题。批量跑之前先抽样看题目和取数是否正确。
- **断点续跑**：每题跑完立刻 append + fsync 到 `<report>.partial.jsonl`，中途崩了直接重跑同一条命令即可跳过已完成题
  （收尾会打印 `resume: N done, M to go`）；`--no-resume` 强制全量重跑。
- **并发**：`--workers 3` 起线程池（LLM 调用是 IO 等待），默认 1 为串行。
- 评分全确定性、无 LLM-as-a-Judge，同一份报告任何时候重跑结果一致；
  `magnitude_error`（单位错一位，如把 8,039.65 亿写成 803,964.96 亿）与 `wrong`（数值算错）分开计，
  抽不出文档名的引用单独记为 `unattributed`，不硬塞给上一个引用。
- **数值指标有两个尺子，引用时连括号一起抄**：
  `Numeric Accuracy (题级)` = 该题所有 `expected_numbers` 全对才算对，分母是**题数**；
  `Numeric Item Acc (项级)` = 逐个期望数值计，分母是**数值项数**。
  36 题里 24 题带数值、共 32 个期望数值项，所以同一份报告会出现两个不同百分比（如 Plain 0.458 = 11/24 题，
  而 17/32 项 = 0.531）。`--markdown` 表已把分母印在单元格里，避免单抄百分比。

### 终局结果（36 题全量，`agent_golden_v2.json`）

| Metric | Plain RAG | Agentic RAG | Delta |
| :--- | :---: | :---: | :---: |
| Retrieval Hit@k | 0.567 (17/30 题) | 1.000 (30/30 题) | +0.433 |
| Period Purity | 0.464 (25 题均值) | 0.968 (25 题均值) | +0.504 |
| Numeric Accuracy (题级) | 0.458 (11/24 题) | 1.000 (24/24 题) | +0.542 |
| Numeric Item Acc (项级) | 0.531 (17/32 项) | 1.000 (32/32 项) | +0.469 |
| Citation Faithfulness | 0.980 (145/148 条) | 1.000 (200/200 条) | +0.020 |
| Trap Refusal Accuracy | 1.000 (6/6 题) | 1.000 (6/6 题) | +0.000 |
| False Refusal Rate | 0.467 (14/30 题) | 0.000 (0/30 题) | -0.467 |
| Mean Latency (s) | 10.9 | 30.0 | +19.1 |
| Calc Runs | 0 | 15 | +15 |
| Error Refusals | 0 | 0 | +0 |

> 括号内为该比率的分母口径。两组用同一索引、同一模型、同一证据渲染，Plain 侧只是没有 Planner / Calculator / Critic。

## 后续开发

- 完整系统架构图与运行方法。
- 切块、召回、重排及 Agent 对比实验表。
- `expected_period` 目前是单值，跨期题（q28/q29）的 Period Purity 被结构性压低（0.7 / 0.5）；
  计划改为 `expected_periods: ["q3", "semi_annual"]` 后重算，而不是放宽现有判定。


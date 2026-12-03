# 金融研报 Agent

跨 4 大行业、40 份财报与研报（10,545 个检索切片）的 Agentic RAG 问答系统：
LangGraph 五节点推理链路 + 混合检索 + AST 计算沙盒 + 确定性核验，配套 36 题评测集与防退化回归基线。

**核心结果**：同一索引、同一模型下，数值题准确率 **45.8% → 100%**（24/24 题），
引用忠实度 **98.0% → 100%**（200/200 条），业务题误拒率 **46.7% → 0%**。
**工程约束**：332 项单测全绿；15 条真实 badcase 每条都绑定一个"删掉修复就变红"的回归测试。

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

## 终局结果：36 题，Plain RAG vs Agentic RAG

两组使用**同一索引、同一模型、同一证据渲染**，Plain 侧只是没有 Planner / Calculator / Critic，
因此差值可以直接归因到流程本身，而不是模型或语料差异。

| Metric | Plain RAG | Agentic RAG | Delta |
| :--- | :---: | :---: | :---: |
| Retrieval Hit@k | 0.567 (17/30 题) | **1.000 (30/30 题)** | +0.433 |
| Period Purity | 0.464 (25 题均值) | **0.968** (25 题均值) | +0.504 |
| Numeric Accuracy（题级） | 0.458 (11/24 题) | **1.000 (24/24 题)** | +0.542 |
| Numeric Item Acc（项级） | 0.531 (17/32 项) | **1.000 (32/32 项)** | +0.469 |
| Citation Faithfulness | 0.980 (145/148 条) | **1.000 (200/200 条)** | +0.020 |
| Trap Refusal Accuracy | 1.000 (6/6 题) | 1.000 (6/6 题) | +0.000 |
| False Refusal Rate | 0.467 (14/30 题) | **0.000 (0/30 题)** | -0.467 |
| Mean Latency (s) | 10.9 | 30.0 | +19.1 |
| Calc Runs | 0 | 15 | +15 |
| Error Refusals | 0 | 0 | +0 |

三点读法：

1. **检索不是瓶颈，口径才是。** Hit@k 打平后（30/30），Plain 仍有一半的数值题算错——错在跨财期取数、单季与累计混用、该做减法却直接抄表，这些都要靠 Planner 拆解和 Calculator 执行，而不是更好的召回。
2. **拒答能力是两条曲线。** 陷阱题（语料外公司）两侧都 6/6，说明不编造是模型底线；真正的差距在"能答却拒答"——Plain 有 14/30 题明明能答却说不确定，Agent 侧为 0。
3. **代价是时延。** 30.0s vs 10.9s，约 2.8 倍，来自多轮 LLM 调用与 Critic 复核；这是为数值可靠性支付的显式成本，不是隐性开销。

> 括号内为该比率的分母口径。**题级**指该题所有期望数值全对才算对（分母 24 题），**项级**指逐个数值计（分母 32 项），两者不可混抄。

## 3 分钟跑起来

```powershell
# 1) 依赖（Python 3.12）
pip install -r requirements-rag.txt -r requirements-agent.txt

# 2) 凭据：复制 .env.example 为 .env，填 DEEPSEEK_API_KEY / DEEPSEEK_BASE_URL / DEEPSEEK_MODEL
#    未配置时 Planner 退回规则拆解，Writer 明确拒答而不是编造

# 3) 建索引（一次性，产出 data/index）
python -m src.ingestion.indexer --mode hybrid

# 4) 单题问答
python -m src.agent.graph --index-dir data/index --mode hybrid `
  --question "美的集团2025年营业总收入和归母净利润是多少？"

# 5) 全量评测 + 并排对照表
python eval/verify_golden.py
python eval/run_plain_rag.py  --queries eval/golden_queries.json --mode hybrid --top-k 5 --workers 3 `
  --json-out eval/reports/plain_golden.json
python -m src.agent.graph   --queries eval/golden_queries.json --mode hybrid --top-k 5 --workers 3 `
  --json-out eval/reports/agent_golden.json
python eval/score_eval.py --plain eval/reports/plain_golden.json `
  --agent eval/reports/agent_golden.json --markdown
```

Windows 下可用 `.\scripts\py.ps1 <同上参数>`，它会把项目固定的解释器与依赖目录放进 `PYTHONPATH`，
避免和系统里其他 Python 抢版本。其他平台把 `.\scripts\py.ps1` 换成 `python` 即可。

## 评测体系：为什么这些分数可信

- **gold 不许手写。** 36 题（`fact 10 / compare_calc 8 / cross_period_calc 6 / summary 6 / trap_refusal 6`）的
  `gold_docs`、`gold_pages`、`expected_numbers` 全部由脚本回查 `data/chunks/all_chunks.jsonl` 原文后写入，
  `eval/verify_golden.py` 每次运行都重新校验文档名、页码是否真实存在。
- **评分为确定性，无 LLM-as-a-Judge。** 同一份报告任何时候重跑结果一致；`magnitude_error`（单位错一位）与
  `wrong`（数值算错）分开计，抽不出文档名的引用单独记为 `unattributed`，不硬塞给上一个引用。
- **改尺子要两侧同向。** 校准评测器后，对未重跑的 Plain 报告重打分同样提升（Hit@k 0.500→0.567），
  证明修的是尺子而不是某一方的答案。
- **防退化。** `eval/compare_runs.py` 对比两次运行，状态退化、证据/引用塌陷、检索指标下降都会报出并返回退出码 1，
  `--strict` 连 warning 也算失败。
- **断点续跑与并发。** 每题跑完立刻 append + fsync 到 `<report>.partial.jsonl`，中途崩了直接重跑同一条命令即可续跑
  （`--ids q14,q22` 限定题目、`--no-resume` 强制重跑、`--workers 3` 起线程池）。

## Agent 链路：五个节点各自解决什么问题

| 节点 | 职责 | 不这么做会怎样 |
| :--- | :--- | :--- |
| Planner | 拆子查询、绑定公司与财期、识别研报题 | 双公司对比题被当单实体检索；研报被年报挤掉 |
| Retriever | 元数据过滤、派生科目展开（净利率→营收+净利润）、文档级轮转 | 单季题漏掉"主要会计数据"表；Top-5 全是同一份文档 |
| Calculator | AST 白名单沙盒，禁 import/属性访问/循环；拦截 `x - x` 空转 | 模型心算跨期差值，单位错位无人发现 |
| Writer | 证据水位裁剪、按需分配输出预算、强制逐句引用 | 长证据撑爆上下文；引用与结论脱钩 |
| Critic | 先跑确定性核查（页码是否在证据内、金额能否回溯），再交 LLM 复核 | 编造页码、`[E1 p.12]` 这类伪引用无人拦截 |

拒答分四级：`flag`（结构信号）/ `strong_text`（明确说明缺证据）/ `weak_mention`（顺带一提）/ `none`，
只有前两级计为拒答，避免把"答案末尾附一句未披露"误判成整题拒答。

## 语料与解析流水线

40 份文档（27 份财报 + 13 份行业研报）、4,209 页，产出 **10,545 个检索切片**（正文 6,215 + 表格 4,330）、
2,615 个父块；223 条切片带 `review_required` 标记留待人工复核。

| 环节 | 做法 |
| :--- | :--- |
| 解析 | 规则通道 + DeepDoc 视觉兜底双路，视觉通道补回 194 张无框/跨页表格 |
| 表格 | 行组切块 + 表头继承 + 跨页续表合并 + 无横线表格分组，保留单位与口径 |
| 正文 | 512 token / 100 overlap 基线，按真实 tokenizer 计长，超长块标记而不静默截断 |
| 元数据 | 财期、会计准则、审计状态未能从原文确认的一律留空，不推测 |
| 审计 | `scripts/audit_corpus.py` 校验来源、ID 与 JSONL 完整性；处理报告与待复核清单落盘 |

> 仓库**不含** `data/raw_pdfs`、`data/chunks`、`data/parsed_md`、`data/index`、`data/models`
> 共约 2.2 GB 派生数据（可由上述流水线重建）；`data/*.json` 的清单、审计与处理报告已入库。
> 因此 clone 后需先跑一次解析与建索引，才能执行评测。

## 目录结构

```text
fin-research-agent/
├── src/
│   ├── ingestion/                    # PDF → Markdown → 父子切片 → 索引
│   │   ├── pdf_parser.py             # 逐页解析与异常记录
│   │   ├── hybrid_pdf.py             # 规则/视觉双通道编排
│   │   ├── deepdoc_visual.py         # 视觉兜底（无框表、跨页表）
│   │   ├── table_processing.py       # 表格元数据、跨页合并、保护切块
│   │   ├── table_structure.py        # 表头/单位继承
│   │   ├── table_continuation.py     # 跨页续表识别
│   │   ├── borderless_table.py       # 无横线表格分组
│   │   ├── joint_table_candidates.py # 错位表格候选配对
│   │   ├── visual_text_table.py      # 图内文字与表格还原
│   │   ├── text_chunking.py          # 真实 tokenizer 正文切块
│   │   ├── export_budget.py          # 嵌入预算与前缀预留
│   │   ├── block_links.py            # 内容块身份、顺序与前后关联
│   │   ├── corpus_ingestion.py       # 全量编排、繁转简、JSONL 导出
│   │   ├── review_rules.py           # 待复核判定规则
│   │   └── indexer.py                # BM25 + Dense 索引构建与持久化
│   ├── retrieval/
│   │   ├── hybrid_retriever.py       # 混合检索、RRF 融合、重排
│   │   ├── tokenization.py           # 财期/文档类型/行业过滤
│   │   ├── periods.py                # 多财期识别（含错位财年、双财期公告）
│   │   └── embedding_client.py       # Dense 网关，故障自动降级 BM25
│   └── agent/
│       ├── graph.py                  # LangGraph 状态机 + CLI
│       ├── nodes.py                  # Planner / Retriever / Calculator / Writer / Critic
│       ├── state.py                  # 子查询、证据、计算、核验结构与拒答分级
│       ├── tools.py                  # LLM 客户端、检索适配、AST 计算沙盒
│       ├── context_manager.py        # 上下文预算与按公司均衡裁剪
│       └── batch.py                  # 批量执行与断点续跑 ledger
├── eval/
│   ├── golden_queries.json           # 36 题评测集（gold 均由脚本核实）
│   ├── verify_golden.py              # 文档/页码/配比校验
│   ├── run_plain_rag.py              # Plain RAG 公平对照组
│   ├── score_eval.py                 # 确定性五指标评分（含 --markdown）
│   ├── compare_runs.py               # 两次运行防退化比对
│   ├── eval_rag.py                   # 切块与检索消融评测
│   └── reports/                      # v1.0 证据：plain/agent 报告与评分 JSON
├── tests/                            # 21 个测试文件，332 项
├── scripts/                          # 全量批处理、语料审计、样本验证入口
├── docs/
│   ├── badcase_ledger.md             # BC-001 ~ BC-015 错误归因库
│   └── dev_log.md                    # Log-01 ~ Log-12 迭代记录
├── 具体实施/                         # 方案与逐项验证文档
├── 参考资料/                         # RAGFlow/DeepDoc 等参考材料
├── data/                             # 清单与报告入库，2.2 GB 派生数据不入库
├── requirements-*.txt
└── README.md
```

## 文档与台账

- [10 天实施方案](金融研报Agent_10天实施方案.md)
- [40 份 PDF 语料清单与入库规范](具体实施/36份PDF语料清单与入库规范.md)
- [表格元数据、跨页合并与行组切块](具体实施/表格元数据_跨页合并与行组切块.md)
- [规则与视觉混合解析说明](具体实施/规则与视觉混合解析说明.md)
- [正文与表格内容块关联](具体实施/正文与表格内容块关联.md)
- [全量处理与验收说明](具体实施/全量PDF处理与验收.md)
- [Badcase 归因库](docs/badcase_ledger.md) · [开发日志](docs/dev_log.md)
- 数据侧：[处理报告](data/processing_report.json) · [完整性审计](data/corpus_audit.json) · [文档清单](data/document_manifest.json)

## 已知限制与后续

- `expected_period` 目前是单值，跨期题（q28/q29）的 Period Purity 被结构性压低（0.7 / 0.5）。
  计划改为 `expected_periods: ["q3", "semi_annual"]` 后重算，而不是放宽现有判定。
- 223 条切片仍带 `review_required` 标记，财务单元格未逐格人工验真；检索命中不等于数值已验。
- 时延 30.0s 未做流式与缓存优化，当前优先保障可解释性（每步 trace 可回查）。

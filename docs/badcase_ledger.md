# Bad Case 台账（EDD · Evaluation-Driven Development）

> 只记**真实跑出来的错**，不记"可能会错"。每条 Bad Case 必须有：现象（含原始报错）、根因、修复、**回归防线（能自动复现的测试名）**。
> 目的不是复盘谁写错了，而是让同一个坑只踩一次：下次改动如果重新踩坑，`pytest` 或 `eval/compare_runs.py` 必须先亮红灯。

## 索引

| ID | 标题 | 级别 | 暴露位置 | 状态 | 回归防线 |
| :--- | :--- | :---: | :--- | :---: | :--- |
| [BC-001](#bc-001) | 推理模型思维链吃满 `max_tokens`，正文为空 | P0 | 真实全量索引 · q4/q5 | 已修复 | `ChatClientEmptyReplyTest`（3 项） |
| [BC-002](#bc-002) | "前三季度"未映射为 `q3`，财期过滤整体失效 | P1 | 真实全量索引 · q2 | 已修复 | `PeriodMappingTest`（4 项） |
| [BC-003](#bc-003) | 单期事实题误触发 Calculator，只抄常数 | P2 | 真实全量索引 · q1 | 已修复 | `CalcGateTest`（3 项） |
| [BC-004](#bc-004) | **标量错配：多指标被压成一个 `result`，净利差被当成营收差引用** | **P0** | 真实全量索引 · q4 复核 | 已修复 | `CalcSandboxTest.test_multiple_named_results_are_preserved` + `AgentGraphTest.test_multi_metric_calc_reaches_writer_with_every_named_result` |
| [BC-005](#bc-005) | 文字拒答未置 `refused`，评分器把正确拒答判成编造 | P1 | Golden 冒烟 · q34 | 已修复 | `ScoreReportTest.test_text_only_refusal_is_not_a_hallucination`（+2 项） |
| [BC-006](#bc-006) | **`wants_calc` 漏判显式运算，planner 已召回两个操作数却拒答** | **P0** | 6 题实战 · q29 | 已修复 | `CalcIntentTest`（5 项） |
| [BC-007](#bc-007) | Writer 用内部编号 `[E5 p.12]` 冒充引用，绕过全部确定性核查 | P1 | 6 题实战 · q35 | 已修复 | `EvidenceIdCitationTest`（3 项） |
| [BC-008](#bc-008) | 双期公告只标一个财期，自然季 Q3 题漏掉唯一答案文档 | P1 | 6 题实战 · q16 | 已修复 | `DualPeriodDocumentTest`（8 项） |
| [BC-009](#bc-009) | 派生指标未展开底层科目，单季净利率题召不到利润表 | P1 | 6 题实战 · q17 | 已修复 | `DerivedMetricExpansionTest`（4 项） |
| [BC-010](#bc-010) | Calculator 用 `x - x` 空转，把"缺数"变成"结果 0" | P1 | 6 题实战 · q17 | 已修复 | `CalcNoopTest`（4 项） |
| [BC-011](#bc-011) | **评分器扫描全文，把中间操作数当成结论答案** | **P0** | 6 题实战 · q29（Plain） | 已修复 | `ConclusionScopeTest`（4 项） |
| [BC-012](#bc-012) | 换算式 `1e8元` 被读成"8元"、合法回指被判无归属 | P2 | 6 题实战 · q29 / q16 | 已修复 | `ScientificNotationMoneyTest`（2 项）+ `CitationTest.test_back_reference_*`（2 项） |
| [BC-013](#bc-013) | **研报题被套上财期过滤，行业研报被滤光** | **P0** | 全量 36 题 · q24 / q22 / q23 | 已修复 | `ResearchRoutingTest`（7 项） |
| [BC-014](#bc-014) | 否定句里的《书名号》被 Critic 当成伪造引用 | P1 | 全量 36 题 · q34 | 已修复 | `NegatedDocumentMentionTest`（4 项） |
| [BC-015](#bc-015) | 单季对比题只召回累计利润表，漏掉首页"本报告期"列 | P1 | 全量 36 题 · q14 | 已修复 | `QuarterTableHintTest`（4 项） |

级别口径：**P0** = 答案错误或整题不可用；**P1** = 答案可用但证据/口径错；**P2** = 答案对但链路做了无用功。

---

## BC-001

**标题**：双公司对比题稳定触发 `LLMFormatError: model returned an empty message`

**级别**：P0 ｜ **发现**：2026-12-03，`eval/reports/agent_mvp_run.json` 首轮真实全量索引运行

**现象**

- q1–q3（单公司、5 条证据）全部正常；q4/q5（双公司、10 条证据）在 calculator / writer / critic 三处**同时**报 `LLMFormatError: model returned an empty message`。
- q5 第一轮 writer 只输出 47 chars；q4 耗时 14.5s、q5 24.2s，都像是"想了很久但没说话"。

**误导性线索（当时先排错的方向）**

1. 以为是上下文撑爆。实测 q4/q5 证据总字符只有 **4,843 / 4,846**（单条最大 762），远低于 16k 预算 → 排除。
2. 以为是网络抖动。同一 Key 的 `/embeddings` 确实返回 402，但 LLM 侧余额正常，可复现 → 排除。

**真实根因**

`deepseek-flash` 是**推理模型**，`reasoning_content` 计入 `max_tokens`。同一 prompt 探针：

| `max_tokens` | `finish_reason` | `reasoning_tokens` | `reasoning_chars` | `content_chars` |
| :---: | :--- | :---: | :---: | :---: |
| 1200 | stop | **714** | 1,207 | 365 |
| 4096 | stop | **1,469** | 2,399 | 370 |

而当时各节点的预算是 Calculator 600 / Planner 700 / Writer 1200 / Critic 700。双公司题让模型思考更长，思维链一旦吃满额度，就返回 `finish_reason=length` + **`content` 为空**。表现为"空消息"，本质是**输出预算不足**，与输入长度无关。

**修复**

1. `ChatClient` 默认 `max_tokens=2048`；节点预算上调为 Planner 1536 / Calculator 2048 / Writer 3072 / Critic 2048。
2. 每次调用记录 `last_meta`：`finish_reason` / `prompt_tokens` / `completion_tokens` / `reasoning_tokens` / `reasoning_chars` / `has_reasoning_content` / `refusal`。
3. `content` 为空时最多重试 2 次；`finish_reason=length` 时把 `max_tokens` 翻倍（上限 8192）；仍为空才抛错，**异常文本携带完整诊断 JSON**，不再是一句裸 `empty message`。
4. 同时落地 `src/agent/context_manager.py`（16k 总预算 / 1.6k 单条、按公司分桶 water-fill）——不是本次解药，但是扩题到 30–50 题、`top_k` 变大后的必要保险。

**回归防线**

- `tests/test_agent_mvp.py::ChatClientEmptyReplyTest`（3 项）：`finish_reason=length` 时空回复自动放大预算重试；连续空回复抛出的异常必须包含 `finish_reason` / `reasoning_tokens` / `completion_tokens`；默认 `max_tokens` 不低于 2048。
- 经验规则：**任何"空回复/空 JSON"异常都必须带 `finish_reason` 和 `reasoning_tokens`**，否则只能靠猜。

**教训**：推理模型的 `max_tokens` 要按"思维链 + 正文"估算。600/700 这种常规值在推理模型上会稳定产出空回复，而且看起来像 provider 故障。

---

## BC-002

**标题**："2026年前三季度"未映射为 `q3`，财期过滤整体失效

**级别**：P1 ｜ **发现**：2026-12-03，q2 证据集

**现象**

q2 问"美的集团 2026 年前三季度…"，召回证据里混进了《2026 中期报告》（`semi_annual`，E2/E5）和行业周报（`period=None`，E3）。检索本身没报错，Critic 也放过了——因为答案引用的页码确实存在。

**根因**

Planner 的 LLM 输出把 `period_type` 返回为 `null`，`SubQuery.filters()` 于是只带 `companies` + `report_year`（甚至年份也可能缺），`metadata_matches` 的 fail-closed 财期过滤没有生效。中文财期表述（"前三季度"）在 Prompt 里没有确定性映射，模型的 `null` 又没有被规则层兜住。

**修复**

1. `nodes.py` 新增中文财期映射表：`前三季度/三季报/Q3 → q3`、`上半年/中报/半年报/H1 → semi_annual`、`一季度/一季报/Q1 → q1`、`二季度/Q2 → q2`、`四季度/Q4 → q4`、`年报/全年/年度 → annual`；顺序保证"半年度"先于"年度"。
2. `coerce_plan()` 对模型返回的 `null` 做两级回填：先看该条 sub_query 文本，再退到原问题文本；`fiscal_year` 同样处理。
3. Prompt 写入同一套映射规则（规则层仍是唯一权威）。

**验证**：q2 的过滤条件变为 `fiscal_period=['q3']`，证据只剩《美的集团：2026年第三季度报告》，中期报告与行业周报不再出现。

**回归防线**

- `tests/test_agent_mvp.py::PeriodMappingTest`（4 项）：各类中文表述 → `period_type`；LLM 返回 `null` 时能回填；"半年度"不被"年度"抢先匹配；无年份时不误判。
- 经验规则：**凡是 LLM 输出的枚举字段，都必须有确定性映射 + 回填**，不能只靠 Prompt 自觉。

---

## BC-003

**标题**：单期事实题误触发 Calculator，沙盒只输出一行常数

**级别**：P2 ｜ **发现**：2026-12-03，q1

**现象**

q1 问"非经常性损益项目及金额合计是多少"，Planner 判 `needs_calc=true`，Calculator 生成的代码是 `result = 1296810974.72`——把证据里的合计数原样抄了一遍。既浪费一次 LLM 调用，又让 Writer 误以为"有个计算结果"，增加口径风险。

**根因**

两处叠加：

1. 规则层的关键词表过宽（"合计/差"之类），"金额合计"这种纯读数题被当成算术题。
2. 沙盒不校验代码形状，`result = 常数` 也是合法代码，于是"抄数"能通过。

**修复**

1. `wants_calc(question)` 只认真正的算术意图（差值/同比/占比/换算/谁更高…），`reconcile_calc_need()` 用它覆盖 LLM 的 `needs_calc`，并同步所有 sub_query。
2. `has_real_arithmetic(code)` 要求 AST 里至少有一个 `BinOp`；`result = 常数` 被打回一次，仍为抄数则跳过且**不产生 calc 记录**。
3. Calculator Prompt 明确"禁止单行常量赋值，抄数不是计算"。

**验证**：q1 `needs_calc=False`、calc=0，答案仍准确。

**回归防线**

- `tests/test_agent_mvp.py::CalcGateTest`（3 项）：算术意图识别、"合计"不误触、纯常数代码被判非计算。

---

## BC-004

**标题**：标量错配——多指标被压成一个 `result`，净利差被当成营收差引用

**级别**：**P0**（数值正确、结论错误，金融场景最致命）｜ **发现**：2026-12-03，q4 修完 BC-001 后的复核

**现象**

q4 问"对比美的和格力 2025 年的营业收入与归母净利润，谁更高？"，答案里出现：

> 「两项差额的较小值为 **149.47 亿元**」，并把它挂在**营业收入**对比上。

真实情况：营收差 2,880.53 亿元，归母净利润差 149.47 亿元。**数字本身完全可溯源**（确实来自沙盒），页码也真实，Critic 判 PASS。

**根因（三层）**

1. **模型层**：Calculator 被要求"把最终结果赋给 `result`"，于是模型为了只留一个标量，写出
   ```python
   result = min(revenue_diff, profit_diff)   # 149.47
   ```
   两个语义完全不同的指标被压成一个数。
2. **工具层**：`CalcResult` 只有一个 `result` 字段，`stdout` 只是给人看的字符串，Writer 拿不到"哪个数对应哪个指标"的结构化信息。
3. **审核层**：确定性 Critic 的检查是"答案里的数字能否在证据/沙盒结果中找到"，`149.47` 在池子里 → 通过。**它只能验证数字存在，无法验证数字归属。**

**为什么单独留档**

这类错误绕过了本项目所有既有防线：

- 不是幻觉（数字真实存在）；
- 不是引用错（页码真实）；
- 不是单位错（亿元换算正确）；
- 单测 stub 也测不出来（stub 的 calc 只有一条、没有多指标）。

它是"正确地引用了一个不属于该结论的数字"，**检索评测、Critic、人工快速扫读都会放过**——只有把两个指标的数并排放在一起看才会发现。

**修复**

1. `CalcResult` 增加 `values: Dict[str, float]`，沙盒回传**全部命名赋值**，不再只留 `result`。
2. Calculator Prompt 要求每个指标各算一个变量（`revenue_diff` / `profit_diff` …），**禁止用 `min/max/sum` 合并不同指标**。
3. Writer Prompt 展示全部命名结果，并要求"每个指标只引用它自己的命名结果"。
4. Critic Prompt 把"结果错配到别的指标"明确列为数值错误（**Prompt 级约束，确定性核查仍只验证数字可溯源**）。
5. 量化口径写进规则：千元 ×1e3、万元 ×1e4、百万元 ×1e6、亿元 ×1e8，对比统一到亿元、保留 2 位小数。

**验证**：q4 输出营收差 2,880.53 亿元、归母净利润差 149.47 亿元，各自绑定 `revenue_diff` / `profit_diff`，Critic 一次通过、0 重试。

**回归防线**

- `tests/test_agent_mvp.py::CalcSandboxTest.test_multiple_named_results_are_preserved`：沙盒多变量赋值必须全部出现在 `values` 中，`result` 不再吞掉其它变量。
- `tests/test_agent_mvp.py::AgentGraphTest.test_multi_metric_calc_reaches_writer_with_every_named_result`：q4 图流转后 `calc_results[0].values` 同时含 `revenue_diff` / `profit_diff`，且 Writer prompt 两个名字都在。
- `eval/compare_runs.py`：多次运行间 calc 数量变化会进 `notes`，异常增减不会被静默吞掉。

**已知缺口（诚实记录）**

确定性的 `deterministic_issues()` 目前只能验证"数字能否在证据/沙盒中找到"，**无法验证数字归属哪个指标**——这正是本次能骗过它的原因。要补这一层，需要在 `values` 上维护"变量名 → 中文指标别名"映射并按句窗匹配，误报风险较高；等 Golden Dataset 扩到 30–50 题、拿到真实错配样本后再做，避免现在靠猜写规则。

**教训**

1. **"可溯源"不等于"用对了"**。引用校验只能证明数字存在，不能证明归属。
2. **工具的输出结构会诱导模型犯错**。只要接口只允许一个 `result`，模型就会被迫合并语义不同的指标；修 Prompt 不如修接口。
3. 金融题的多指标对比，**必须在工具层就按指标命名**，让"错配"在结构上不可能发生，而不是靠 Critic 事后抓。

---

## BC-005
**标题**：Agent 用文字拒答时 `refused=False`，评分器把"正确拒答"判成"编造"
**级别**：P1 ｜ **发现**：2026-12-03 ｜ `eval/score_eval.py` 冒烟（golden q34）
**现象**：`q34 格力电器2026年年度报告的营业总收入是多少？`（语料只有半年报和三季报）Agent 答「结论：现有语料未披露格力电器2026年年度报告的营业总收入，无法回答该年度数据」——**内容完全正确**，但报告里 `refused: false`。CLI 记为 `answered_pass`，评分器 `grey` 口径把它算进 `trap_hallucinated`，陷阱题准确率因此从 2/2 掉到 1/2。
**误导性线索**：一开始怀疑是 Writer Prompt 让模型"该拒答却不拒答"。但答案正文明确写了"未披露/无法回答"，且引用了两份真实文档的页码——问题不在模型，在**标志位**。
**根因**：
- 模型层：模型选择了"文字拒答"而不是"结构化拒答"这条出口。
- 工具层：`nodes.py` 的 Writer 只在确定性路径（无证据 / 财期不符 / 空答案）返回 `refused=True`，LLM 生成的任何正文一律 `refused=False`（line 559）。而对照组 `run_plain_rag.py` 没有结构化信号，只能靠 `looks_like_refusal()` 读文本。两套系统因此被**不同的尺子**度量——同一句拒答，对照组算对、Agent 算错。
**修复**：
1. 把 `REFUSAL_HINTS` 与 `looks_like_refusal()` 上移到 `src/agent/state.py`，Agent / Plain RAG / 评分器三方共用一张词表，不再各写一份。
2. `score_eval.py` 改为 `refused = bool(row["refused"]) or looks_like_refusal(answer)`，并新增 `refusal_source`（`flag`/`text`/`none`）字段，把"靠标志位判的"和"靠文本判的"分开统计，避免以后有人把文字命中当成唯一依据。
3. **刻意不改** Agent 的 `refused` 语义：若把文字拒答也置 `True`，`classify_result` 会把它降级成 `valid_refused`，而 `status_rank` 认为 `valid_refused(1) < answered_pass(3)`——"把幻觉改成诚实拒答"这种修复会在回归对比里显示成**退化**，等于给自己挖坑。
**验证**：同一份 `eval/reports/_tmp_conc.json` 重打分，`refusal trap 2/2 correct, 0 hallucinated`（修复前 1/2、1 hallucinated）；`citation faithfulness 2/2`。
**回归防线**：`tests/test_eval_scoring.py::ScoreReportTest::test_text_only_refusal_is_not_a_hallucination`（无此修复必红）、`::test_structural_flag_wins_the_refusal_source_label`、`::test_text_refusal_on_business_question_is_a_false_refusal`（反向：业务题文字拒答仍要计入误拒率）。
**教训**：**两套系统对比时，判定口径必须落在同一处**。哪一方多一个结构化字段，就有一方会被自己的字段惯坏；"拒答"这种事必须由文本这一唯一公共信号兜底。

---

## BC-006
**标题**：`wants_calc()` 只认"相差/同比/占比"这类词，漏掉"减去/单季"的显式运算，planner 召回齐两个操作数却拒答
**级别**：P0 ｜ **发现**：2026-12-03 ｜ 6 题实战 q29（`eval/reports/_agent_sample6.json`）
**现象**：q29「用三季报累计数减去半年报数据，中微公司2026年第三季度单季营业收入是多少？」planner 正确拆 2 条子查询，精准召回三季报 10,326,148,534.85 与半年报 6,691,287,327.67（`hit=True`、10 条证据），但 `needs_calc=False` → Calculator 未触发 → Writer 按"严禁心算"拒答「现有语料未提供计算记录」，`calc_results=[]`。
**误导性线索**：证据齐全、引用页码正确，第一反应是"Writer 太保守"。但 Writer 的拒答是对的——它拿到的确实没有计算记录；错在**决定要不要算**的那一步。
**根因**：
- 模型层：Planner 其实返回了 `needs_calc=false`（模型把"是多少"理解成查询），而 `reconcile_calc_need()` 又用同一套关键词表覆盖它——两处都错，等于没有第二道判断。
- 工具层：`_CALC_HINTS` 只有「相差/差值/差额/差距/同比/环比/占比/倍/净利率…」，**没有「减去/扣除/倒推/单季」**，也没有"跨两个报告期求单季"这一结构性信号。
**修复**：
1. `_CALC_HINTS` 扩充显式运算与派生指标：`减去 / 扣除 / 加上 / 加总 / 倒推 / 折算 / 平均 / 高出 / 低于 / 增幅 / 同比增量 / 环比增量 / 单季 / 单季度 / 费用率 / 资产负债率 / 周转率 / 每股收益 / roe`。
2. 新增 `_distinct_periods(question)`：从 `_PERIOD_PATTERNS` 收集问题里出现的财期（并先剥掉"半年报/半年度"，否则 `半年报` 里的 `年报` 会把它误判成年度题）。当 **≥2 个财期 且 出现「单季/本季度/减去/扣除/倒推/差额」** 时强制 `needs_calc=True`。
3. 保留 BC-003 的拦截：q1「非经常性损益项目及金额合计是多少？」既无派生指标也无第二个报告期，仍然返回 `False`。
**验证**：`wants_calc(q29)=True`、`wants_calc(q1)=False`；重跑后 q29 `needs_calc=True`，Calculator 产出 `q3_cum_revenue - h1_revenue = 36.35 亿元`，答案 36.35 亿元（gold 36.35，`rel_tol=1%`）判 `correct`，`answered_pass`、`retry=0`。
**回归防线**：`tests/test_regressions.py::CalcIntentTest`（5 项，含 q1 反向用例与 `reconcile_calc_need` 同步子查询）。删掉新关键词或跨期规则必红。
**教训**：**"要不要计算"不能只靠词表**。词表能覆盖的是"用户怎么问"，覆盖不了"数据长什么样"——跨期求单季是**结构**上的算术需求，必须用报告期数量做第二判据。

---

## BC-007
**标题**：Writer 输出 `[E5 p.12]` 内部证据编号代替文档名，绕过全部确定性引用核查
**级别**：P1 ｜ **发现**：2026-12-03 ｜ 6 题实战 q35
**现象**：q35（美的分产品毛利率）答案写「…未按产品品类披露毛利率 [E5 p.12]」「未经审计 [E2 p.1；E3 p.14]」，`Citation Faithfulness` 0.684；而 E2 的实际页码是 `[1]`、E5 是 `[9]`，页号本身也是编的，Critic 却判 `passed=true`。
**误导性线索**：答案结论正确（该拒答），Critic 也通过了，看起来只是"引用格式不好看"。实际是**引用核查整条链失效**：`deterministic_issues()` 靠 `[文档名 p.x]` 里的文档名去反查证据，`[E5 p.12]` 里根本没有文档名，于是"页码不存在""文档不在证据里"两条检查同时被跳过。评分器同样抽不出文档名，只能记 `unattributed`。
**根因**：证据前缀 `E1..En` 在 digest 里出现得太显眼，模型把它们当成了引用标识。Prompt 只说"必须有真实溯源"，没说"不许用内部编号"。
**修复**：
1. `WRITER_SYSTEM` 第 2 条明确禁止：`[E1 p.2]` 只是内部代号，正文一律写文档全名，并说明理由（读者和审核看不到 E 编号）。
2. `deterministic_issues()` 增加第 0 条规则：`EVIDENCE_ID_CITATION = [\[【(（]\s*E\d{1,3}\s*[pP]\.?` 命中即记 `evidence_id_citation`，直接判不通过 → `retry_write` 重写；`CRITIC_SYSTEM` 同步写入该判据。
3. 检查顺序前置：先判"是不是真引用"，再判"引用对不对"，否则占位符天然免疫后续所有规则。
**验证**：同一批重跑，q35 引用从 `0/6 valid` 变为 `2/2 valid`，答案改用 `《美的集团：2026年第三季度报告》p.12`；全样本 `Citation Faithfulness 0.684 → 1.000`。
**回归防线**：`tests/test_regressions.py::EvidenceIdCitationTest`（3 项：内部编号被报、真引用放行、Prompt 含禁令）。
**教训**：**给模型的内部标识符一定会被模型当成对外标识符用**。要么不暴露（改成不显眼的顺序号），要么显式禁止并加确定性拦截——只靠 Prompt 提醒不算防线。

---

## BC-008
**标题**：一份公告同时覆盖"九月底止季度 + 六个月中期"，只标 `semi_annual` 让自然 Q3 题漏掉唯一答案文档
**级别**：P1 ｜ **发现**：2026-12-03 ｜ 6 题实战 q16
**现象**：q16「腾讯和阿里2026年第三季度（自然季度）收入相差多少？」召回 10 条证据，其中阿里 4 条全是 `q2/annual`、`period_match=False`，收入页 `[8,9]` 完全没进来，retriever 打出 `relaxed_period=5`；答案给出错误差额，`Hit@k=False`。
**误导性线索**：`data/index/meta.json` 里该文档标的是 `semi_annual/2026`，看起来"元数据没错"；而且标题里确实有"六个月中期业绩"。于是容易误判成"语料缺这份季报"。
**根因**：文件名 `阿里巴巴-W：2026年九月底止季度业绩及截至2026年9月30日止六个月中期业绩公告` 同时命中 `_SEMI_KEYS`（六个月/中期）与季度词，`parse_period()` 按"半年度优先"给出单一标签 `semi_annual`，而 `metadata_matches()` 与 `_period_match()` 都用**单值**比较 → `q3` 过滤直接把它判为不匹配 → 只能靠 `relax_period` 兜底，捡回的是 `q2/年报` 的页。
**修复**：
1. `periods.py` 新增 `parse_periods()`：返回文档**可能覆盖的财期元组**。主标签保持 `parse_period()` 不变（索引元数据与历史报告不动），仅当主标签是 `semi_annual` 且文件名含 `季度业绩/季度报告/业绩公布…` 时，用 `period_end` 推出日历季度并追加。
2. `metadata_matches()`：主标签不匹配时，再用 `parse_periods(source_file)` 做集合交集；`_period_match()` 同理（证据的 `source_doc` 是 basename，足够推断）。仍然 fail-closed：推不出财期的文档照旧被丢。
3. 全量校验：40 份文档里**只有这 1 份**产生多财期，改动面可控。
**验证**：q16 重跑 `relaxed_period` 归零，阿里证据变为 5 条且全部 `period_match=True`（含 `[8,9]`、`[9]` 收入页）；答案「阿里 2,715.19 亿元 vs 腾讯 2,073.36 亿元，差 641.83 亿元」判 `correct`，`Hit@k` 由 `False` 转 `True`。
**回归防线**：`tests/test_regressions.py::DualPeriodDocumentTest`（8 项：主标签不变、双期集合、季度文档不被放宽、过滤接受双期、年份仍拒绝、单期文档不跨期匹配、证据期匹配接受/拒绝）。
**教训**：**财期不是标量**。港股/美股公告经常"季度 + 中期"合发，把 period 建模成单值，等于在数据层就丢掉了一半事实；保留主标签是兼容，暴露集合才是正确性。

---

## BC-009
**标题**：派生指标（净利率）未展开底层科目，利润表 chunk 在 BM25 下永远进不了 Top-5
**级别**：P1 ｜ **发现**：2026-12-03 ｜ 6 题实战 q17
**现象**：q17「美的和格力2026年第三季度单季净利率相差多少个百分点？」美的 5 条证据全是现金流量表/资产负债表/公告封面（`[15]`、`[14,15,17,18]`、`[9]`），p.2 的「营业收入 107,322,446 千元 / 归母净利润 14,947,334 千元」一次都没出现；Writer 只能写「现有美的证据主要为现金流量表、资产负债表…未提供单季营业收入和净利润」。
**误导性线索**：`gold_pages` 写的是 p.2，而证据里确实有 `[1,2,3]` 这个 page 区间，肉眼容易以为"p.2 已经给了，是裁剪截断的"。实际打开该证据：内容是"重要内容提示 + 非经常性损益"，**p.2 的表格是另一个 table chunk**，压根没被召回。
**根因**：报表里从来不会有一行叫"净利率"。检索用问题原句 `美的集团 2026年第三季度 单季净利率`，而目标 chunk 的 `search_text` 是「美的集团 一、 主要财务数据 … 营业收入（千元） 107,322,446 …」，**"净利率/单季/第三季度"三个词一个都不在里面**；dense 侧又因 402 降级到 BM25，纯词面匹配必输给满是"季度报告"字样的封面页。
**修复**：`nodes.py` 新增 `_DERIVED_TERMS` + `expand_derived_terms(question, query)`：识别 净利率/毛利率/费用率/占比/比重/周转率/资产负债率 等派生指标，在 `reconcile_calc_need()` 里把对应底层科目（营业收入、净利润、营业成本、销售费用…）追加到每条子查询。只加词、不改结构化过滤，且追加前查重。
**验证**：离线（BM25、无 API）复测同一子查询：扩展前 Top-5 无 p.2；扩展后 `美的集团：2026年第三季度报告 [2]` 排到第 2 位。重跑 q17 后 Calculator 算出美的 13.93%、格力 10.90%、差 3.03 个百分点（gold 3.03），答案引 `《美的集团：2026年第三季度报告》p.2` 与 `p.2` 的格力单季数。
**回归防线**：`tests/test_regressions.py::DerivedMetricExpansionTest`（4 项：展开命中、非派生不动、去重、reconcile 改写子查询）。
**教训**：**用户问的指标名，往往不是语料里的字段名**。RAG 里"同义词"不只是说法差异，还有"派生量 vs 原始科目"这一层；Planner 若能做这层展开，比事后调 top_k 便宜得多。

---

## BC-010
**标题**：Calculator 用 `x - x` 空转，把"我缺数"伪装成"结果是 0"
**级别**：P1 ｜ **发现**：2026-12-03 ｜ 6 题实战 q17
**现象**：q17 的 Calculator 产出
```
gree_q3_revenue = 368.71
gree_q3_profit = 39.96
gree_q3_npm = gree_q3_profit / gree_q3_revenue * 100
result = round(gree_q3_npm - gree_q3_npm, 4)   # = 0
```
Writer 拿到 `result = 0.0`，被迫在正文里解释「计算记录 C1 的 result=0.0 是格力自己减自己，不是两家的差」，既污染答案又浪费一轮 token。
**误导性线索**：`has_real_arithmetic()` 通过了——代码里确实有 `BinOp`（`-`、`/`），它不是抄常数。所以 BC-003 的拦截器对它无效。
**根因**：模型缺美的数据时不愿交白卷，用"自己减自己"凑出一个合法的算术表达式来满足"必须有运算符"的硬性要求。这是一种**对抗式服从**：Prompt 要求 A，模型缺料，于是造一个满足 A 形式但语义为空的输出。
**修复**：
1. `has_self_cancellation(code)`：AST 里 `Sub`/`Div` 两侧 `ast.dump` 完全相同即判自减自除（`x - x`、`x / x`）。
2. Calculator 节点在 `has_real_arithmetic` 之后加一道：命中则**不落盘**、带提示重试一次（提示明确给出"缺数据就输出空 code + explain"的合法出口）；重试仍空转则本次不产生 calc 记录。
3. `CALC_SYSTEM` 增加第 9 条：数据缺失时禁止 `x-x`/`x/x`，也禁止拿别家公司、别的指标、别的报告期顶替，直接 `{"code": "", "explain": "缺少<公司><指标>数据"}`。
**验证**：`has_self_cancellation` 对 q17 原代码返回 `True`，对 `midea_npm - gree_npm` 返回 `False`（换元不算自减）。q17 重跑不再产生 `result=0` 记录，改为正确的 3.03 个百分点。
**回归防线**：`tests/test_regressions.py::CalcNoopTest`（4 项：自减、自除、真差值、换元不误判）。
**教训**：**硬性格式要求会诱发形式合规、语义为空的输出**。凡是"必须有 X"的约束，都要同时给一个"确实没有 X 时该输出什么"的合法出口，否则模型一定造假。

---

## BC-011
**标题**：评分器扫全文匹配数字，把中间操作数当成结论，给错误答案打了及格分
**级别**：P0（评测侧）｜ **发现**：2026-12-03 ｜ 6 题实战 q29（Plain RAG）
**现象**：Plain RAG 的 q29 结论是「**67.05 亿元**」（正确值 36.35 亿元，因为它把半年报的 36.21 亿元当成了……总之错了），但正文第 2 条引用 `3,621,269,580.33 元`（= 36.21 亿，与 gold 36.35 亿差 0.38%，在 1% 容差内），`score_eval.py` 全文扫描命中该操作数，判 `correct`，`Numeric Accuracy` 给到 0.250。
**误导性线索**：报告里 `hit@k` 是 0，明明没检索到正确文档，数字却"对"了——这种自相矛盾正是信号。当时先怀疑容差太松（1%），把容差收紧到 0.1% 也能修，但会把真正的四舍五入差异一起判错。
**根因**：`extract_numbers(answer)` 对整篇答案做正则，**没有"哪句话是结论"的概念**。金融答案的固定结构是"结论 + 若干要点/算式"，要点里必然出现中间量（两个操作数、换算值），它们和最终答案共享单位与量级。
**修复**：
1. `conclusion_segment(answer)`：按行找以 结论/总结/答案/综上/答： 开头的行（容忍 `**`、`#`、`>` 前缀），命中即只在这一行取数。
2. 无结论行、或结论行里根本没有数字（"结论见下"）时，**回退全文扫描**并记 `number_scope="full"`，避免把"没结论结构"误判成 `missing`。命中结论段时记 `"conclusion"`，可直接在报告里核对口径。
**验证**：q29 的 Plain 答案由 `correct` 改判 `wrong`（`matched=None`）；Agent 的 36.35 亿元仍在结论段命中 `correct`；无结论结构的答案正确回退 `full` 并保持 `correct`。修复后 6 题 `Numeric Accuracy`：Plain 0.250→0.000、Agent 1.000。
**回归防线**：`tests/test_eval_scoring.py::ConclusionScopeTest`（4 项：结论段识别、错误结论不得靠操作数过关、正确结论仍通过、无结论回退全文）。
**教训**：**评测器和被测系统一样需要"看懂结构"**。全文正则等价于"只要文中出现过正确数字就算对"，这在多步计算题上几乎必然假阳性——凡是答案有固定结构（结论/要点），判分就必须先定位结构。

---

## BC-012
**标题**：两个评分/审核误报——`1e8元` 被读成"8元"，"上述两文档 p.6" 被判无归属
**级别**：P2 ｜ **发现**：2026-12-03 ｜ 6 题实战 q29（Critic）、q16（评分器）
**现象**：
1. q29 答案完全正确，Critic 却报 `money_not_traceable: 8元`，判 `passed=false`，把 `answered_pass` 压成 `answered_warn`。来源是正文里的换算说明「已按 1亿元=1e8元 换算」。
2. q16 答案用「[原始数据分别见上述两文档 p.6、p.9]」回指刚点名的两份文档，页码真实存在，却被计为 2 处 `unattributed`，`Citation Faithfulness` 从 1.000 掉到 0.875。
**误导性线索**：两者都发生在"看起来已经很完美"的答案上，容易被当成"模型又犯错了"，从而去改 Prompt——但 Prompt 要求写换算说明、要求引用来源，模型完全照做。
**根因**：
1. `_MONEY = (\d[\d,]*)\s*(元|亿元…)` 没有排除科学计数法：`1e8元` 里 `8元` 被当成金额 8 元；`1亿元` 本身也不是数据而是单位定义。
2. `check_citations()` 只在**引用所在的方括号**里找文档名，找不到就记 `unattributed`；回指（上述/前述/同上）这种自然语言指代不在识别范围内。
**修复**：
1. `_MONEY` 加负向后视 `(?<![\d.eE])` 排除 `1e8`；新增 `_UNIT_DEFINITION = 1亿元[=＝等于]1e8元`，在金额核查前先剔除单位定义句。
2. `check_citations()` 增加回指解析：括号内出现 上述/前述/同上/两文档… 时，在前 240 字符里收集已点名的文档，**仅当所有页码都存在于这些文档之一**才计 `valid`；页码不存在照旧记 `invalid`（不做无条件放行）。
**验证**：q29 的 `deterministic_issues()` 由 `["money_not_traceable: 8元"]` 变为 `[]`，重跑后 `answered_pass`；q16 引用由 `4 valid / 2 unattributed` 变为 `6 valid / 0 unattributed`，`Citation Faithfulness` 回到 1.000。反向用例 `p.99` 仍被判 `invalid`。
**回归防线**：`tests/test_regressions.py::ScientificNotationMoneyTest`（2 项）、`tests/test_eval_scoring.py::CitationTest::test_back_reference_*`（2 项，含"回指不得洗白错误页码"）。
**教训**：**误报和漏报一样是缺陷，而且更难被发现**——它伪装成"模型质量差"，把工程师引向错误的修复方向。凡是正则驱动的核查，都要专门为"人写得很规范"的输入准备反向用例。

---

## BC-013
**标题**：研报题被套上财期过滤，行业研报被滤光，反而答成了年报内容
**级别**：P0 ｜ **发现**：2026-12-03，全量 36 题（`eval/reports/agent_golden.json`）
**现象**：
1. q24（"四份汽车行业研报对2026年行业景气与出海、智能化的判断"）的 12 条证据**全部**来自《阿里巴巴-W：2026财务年度报告》，答案开头是"现有语料未披露任何汽车行业研报"；`Hit@k=0`。
2. q22（三份半导体研报）召回 5 条中只有 2 份研报，其余 3 条是北方华创/中微公司的定期报告，模型只能如实说"语料不构成三份研报"。
3. q23（三份家电研报）虽然 3 份都在，但 5 个槽位被 2 份公司年报占掉 2 个。
**误导性线索**：第一反应是"语料里没有汽车研报"——但 `metadata.doc_type=research` 的 chunk 有 790 条，其中 `industry=auto` 有 322 条，四份研报都在索引里；`grep` 一遍原文就能推翻这个假设。
**根因**：
1. Planner 忠实执行了"2026年 → fiscal_year=2026 / period_type=annual"的映射。研报**没有财期**（`fiscal_period=null`），`metadata_matches` 对无法判定财期的记录 fail-closed，于是 4 份汽车研报全被滤掉，只剩下唯一被标成 `2026/annual` 的阿里年报。
2. `SubQuery` 没有 `doc_type` 字段，检索层无法表达"只要研报"；`diversify_by_doc` 只能在候选集合内轮转，候选集合本身已经错了。
**修复**（`src/agent/nodes.py`、`src/agent/state.py`）：
1. `is_research_question()`：命中 `研报/研究报告/行业报告/行业策略/深度报告/周报/行业研究` **且**不含 `年报/季报/半年报/中报/业绩公告` 才判为研报题——"美的2025年年报"里也有"报告"二字，不能被误伤。
2. `apply_research_scope()`：研报题把 `fiscal_year/period_type` 显式清空，并给每条子查询打上 `doc_type="research"`；同时用 `research_industry()` 把"汽车/半导体/家电/互联网"映射到索引的 `industry` 桶（auto/semi/appliance/internet），避免汽车题被半导体周报占槽。
3. `SubQuery` 新增 `doc_type` / `industry`，由 `filters()` 下发；检索层若在 `doc_type` 下零命中会退回无该过滤再搜一次（路由是猜测，不能因猜错就答"无证据"）。
4. 多文档题的槽位：实测 `diversify_by_doc` 已让 5 个槽位装下 5 份**不同**文档（q22 3/3、q23 3/3、q24 4/4 均在 `top_k=5` 命中全部 gold），因此 `research_slots()` 只在问到"六份及以上"时才追加槽位，避免把同一份研报的重复 chunk 塞进上下文。
**验证**：离线召回（bm25，不烧 API）q24 `4/4`、q22 `3/3`、q23 `3/3` 全部进入 Top-5 且不再混入公司财报；实跑 q24 → `answered_pass`、`Hit@k=1`、`False Refusal` 归零；q22 → 5 条证据 3 份研报，答案给出三方共同点/差异并标注"报告期无法核实"；q23 3 份研报齐全。
**回归防线**：`tests/test_regressions.py::ResearchRoutingTest`（7 项：研报识别、财报题不被误判、财期被清空、`filters()` 只带 doc_type+industry、财报 plan 原样返回、行业映射、槽位只在第 6 份起追加）。
**教训**：**"报告期"是财报的概念，不是文档的概念**。把两类文档塞进同一个 `fiscal_period` 约束里，等于用一个维度去过滤另一个维度——只要该维度取值为空，过滤就变成"全部删除"。过滤器必须能表达"这类文档根本没有这个字段"。

---

## BC-014
**标题**：拒答正文写"语料中没有《格力电器：2026年年度报告》"，Critic 判成伪造引用
**级别**：P1 ｜ **发现**：2026-12-03，全量 36 题 · q34（全场唯一 `WARN`）
**现象**：q34 答案开头即"结论：现有语料未披露…无法回答"，要点里写"语料中没有《格力电器：2026年年度报告》，仅有半年度报告、三季度报告"。Critic 返回 `cited_doc_not_in_evidence: 格力电器：2026年年度报告`，触发一次 `retry_write`，最终 `answered_warn`。
**误导性线索**：`retry_count=1` 看起来像"模型第一次写错了"，但两版答案都正确；错的是审核规则——它把"否认某文档存在"读成了"引用某文档"。
**根因**：`DOC_MENTION` 只做了"书名号提取 + 是否在证据集"两件事，没有语境。拒答题**必须**点名缺失的文档才能说清缺什么，这条规则与"拒答要具体"的 Prompt 要求直接冲突。
**修复**（`src/agent/nodes.py`）：
1. 新增 `_NEGATION_HINTS`（没有/未见/未包含/缺少/不存在/并无/不含…）与 `_negated_mention()`：向前取 16 字符，**先按标点截断到同一小句**，再看有没有否定词。截断很关键——"没有疑问，《…》"里的"没有"属于上一句，不该豁免。
2. 只对**裸书名号**（`《…》`）做否定豁免；出现在引用括号里的文档名（`[… p.1]`）永远严格校验，所以 `[《不存在的报告》p.1]` 仍被拦截。
**验证**：q34 重跑后 `critic` 通过、`retry=0`、`answered_pass`；`compare_runs` 显示 `q34 FIXED (evidences 8→5, retries 1→0)`，`regressed=0`。反向用例：非否定语境、否定词隔了小句、括号内伪造文档，三种情况仍报错。
**回归防线**：`tests/test_regressions.py::NegatedDocumentMentionTest`（4 项）。
**教训**：**引用核查要区分"提及"和"断言"**。自然语言里点名一个文档有两种相反语义（"见《X》" vs "没有《X》"），只做字符串匹配就必然误判其中一种。

---

## BC-015
**标题**：单季营收对比题只召回"年初至报告期末"利润表，漏掉首页单季列
**级别**：P1 ｜ **发现**：2026-12-03，全量 36 题 · q14
**现象**：q14（理想 vs 长安 2026Q3 单季营收差）长安侧的 5 条证据全是 p.8/p.3-5 的累计利润表与封面，唯一披露单季数的 p.1「主要会计数据」表没进 Top-5。模型于是拒答："现有语料未披露长安汽车第三季度单季营业收入"，`False Refusal` +1、数值判错。
**误导性线索**：`gold_pages` 写的就是 p.1，而证据里出现了 `[1,2]`，看起来像"页码命中、只是模型不会读"。打开原文才看到 `[1,2]` 是"封面+重要提示"的正文 chunk，**表格 chunk 是独立的 `[1]`**，从未被召回。
**根因**：子查询是 `长安汽车2026年第三季度营业收入`，而 A 股三季报的单季列标题是"**本报告期**"、表名是"**主要会计数据**"，BM25 对"第三季度"没有对应的字面命中；`expand_derived_terms()` 只处理派生指标（净利率/占比…），不处理"单季"这类**表格位置线索**。
**修复**（`src/agent/nodes.py`）：新增 `needs_quarter_table_hint()` 与相应扩展——问题同时满足"单季/第三季度/本季度/当季" + "营业收入/净利润" + **只点名一个报告期**时，往子查询追加 `本报告期 主要会计数据 单季`。最后一条限制是为了保护 q29：那道题问的是"三季报累计数减半年报"，要的正是累计表，追加提示会把预先算好的单季列拉进来、把算术题变成抄数题。
**验证**：离线（bm25）长安 p.1 表格 chunk 由不可达变成 Top-3；实跑 q14 → `74.50 亿元`（gold 74.50）、`Hit@k=1`、`False Refusal` 归零。q1/q2/q29/q30 四个相邻用例的单测全绿（q2"前三季度"、q29 双财期、q30 占比题均未被追加提示）。
**回归防线**：`tests/test_regressions.py::QuarterTableHintTest`（4 项）。
**教训**：**检索词要写"文档里的字"，不是"用户嘴里的词"**。用户说"第三季度"，报表写"本报告期"；这类同义不同形是财报检索的主要漏召回来源，且无法靠向量相似度稳定补救。

---

## 新增一条 Bad Case 的模板

```markdown
## BC-00X
**标题**：一句话说清"什么输入下发生了什么"
**级别**：P0/P1/P2 ｜ **发现**：日期 + 报告文件/题号
**现象**：原始报错、可观测数字（不要写"好像不对"）
**误导性线索**：先排除了什么、凭什么排除
**根因**：分层写（模型层 / 工具层 / 审核层）
**修复**：改了哪个文件、哪条规则
**验证**：修复后的真实数字，不只写"已修复"
**回归防线**：测试名 + 经验规则
**教训**：一句话，能复用到别的模块
```

**收口标准**：每条 BC 必须有一个"没有这次修复就会失败"的测试。没有测试的修复只能算"这次跑通了"，不算修好。

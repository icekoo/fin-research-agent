# 开发日志

> 只记"消融快速对比"式的卡点，不写流水账。每条：踩坑现象 / 迭代方案 / 效果对比 / 留档素材。

### [Log-01] 财报无框三线表与巨框拦截路由（耗时：1周）

* **踩坑现象**：`pdfplumber` 默认参数遇到无竖线三线表出现严重列漂移；单纯用版面检测模型会把跨页大表框成"巨型红框"，全量丢给 VLM 跑 2,000 页耗时近 3 小时。
* **迭代方案**：
1. Baseline：纯坐标提取（主表错列率高，附注可用）；
2. V1 规则拦截：引入巨框面积阈值 + X 轴投影检测双栏排版；
3. V2 混合路由：80% 普通附注走 `pdfplumber(layout=True)`，仅核心三表/财务概要路由至 VLM 转带 `colspan` 的 HTML。
<!-- 效果与素材待后续用真实对比数据补写
* **效果对比**：核心主表列对齐准确率大幅提升，整体 VLM 推理页数与耗时降低 **85%+**。
* **留档素材**：`assets/log01_garbled_vs_html.png`（同一页主表在纯文本与 VLM HTML 下的对比截图）
-->

### [Log-02] 书签章节路由 + 表级单位三级继承（耗时：0.5天）

* **踩坑现象**：`section_path` 原来只靠 `nearest_heading_rule` 就近标题猜，财报章节层级深、目录页还会污染；金额单位原本只取"表格上方 80pt 内的显式声明"，跨页续表或声明距离稍远就丢单位，下游检索丢掉"千元/万元"会导致数值差 1,000 / 10,000 倍。
* **迭代方案**：
1. 用 `fitz.get_toc()` 读 PDF 书签，按 `level` 维护层级栈生成 `一级 > 二级 > 三级` 完整路径，按区间填充到每一页；书签为空/页码越界/非法时自动回退原 `nearest_heading_rule`，旧规则保留不删。
2. 单位改成三级继承：`explicit`（表格上方 80pt 显式声明）→ `same_page_inherited`（同页上方最近声明）→ `same_section_inherited`（同 `section_path` 的上一页末尾声明，章节一变立刻重置，不跨章节串）。
3. `unit` / `unit_source` / `unit_inheritance` 一并写入 chunk 元数据与表头前缀。
* **效果对比**：全量 80 份 PDF 中 40 份命中书签目录、40 份（含比亚迪 268 页年报、美的三季报等无书签文件）正确回退，无一崩溃；格力 2025 年报 286 张逻辑表，单位继承分布 `explicit 30 / same_page 5 / same_section 5`，跨页表 `p067`、`p068` 正确继承第 66 页"万元"；129 项测试全绿。
* **留档素材**：`tests/test_bookmark_and_unit_inheritance.py`（10 项单测，覆盖层级路径、同页多书签、越界跳过、三级继承、章节切换重置）。

### [Log-03] 无书签跨页继承边界收口 + MVP 局部刷新（耗时：0.5天）

* **踩坑现象**：`bind_metadata` 原本按 `bookmark_section` 判章节，无书签 PDF 每页都是 `None`；若直接改成"相同就继承"，`None == None` 会让单位跨章节泄漏。同时发现 `section_path` 只写在 blocks 上，`process_tables(pages)` 拿不到回退后的章节，导致 40 份无书签文档（含比亚迪 268 页年报）完全拿不到跨页继承。
* **迭代方案**：
1. 新增 `_page_section()`：优先取解析后的 `section_path`（书签或标题回退），空白/缺失统一归一为 `None`；**章节未知时强制禁止跨页继承**，携带状态只在章节非空时持久化。
2. `process_document` 把回退后的页级 `section_path` 下沉到 `pages`，再调 `process_tables`，无书签文档也能按标题章节安全继承。
3. 表格 chunk 未识别表名时，`section_path` 回退到唯一章节路径，避免元数据出现 `None`。
4. `_unit_value()` 同时匹配繁体「單位：」：美的等繁体文本层在导出前仍是繁体，只匹配简体会让整本文档单位全丢。
5. `PARSER_VERSION` → `corpus-v6-bookmark-section-unit-inheritance`、`TABLE_PROCESSING_VERSION` → `table-processing-v4-section-bound-units`，使缓存失效。
* **效果对比**：无书签比亚迪 268 页年报模拟新管线后，264 页拿到标题回退章节，`same_section_inherited` 11 条、**跨章节泄漏 0 条**；MVP 子集（美的 3 份 + 格力 3 份）`--force` 刷新 6 份、0 失败，聚合从 40 份单文档重建，`all_chunks` 10,545 条、`parents` 2,615 条；格力年报/半年报抽查跨页 chunk 的 `section_path`、`unit=元`、`unit_source`（声明在上一页）均落盘；美的 2026 三季报修复繁体后 24 条 `same_section_inherited`、单位「千元」正确继承第 3 页 `單位：千元`；135 项测试全绿。
* **留档素材**：`scripts/refresh_subset.py`（局部刷新并重建全量聚合，不覆盖其余文档）、`scripts/py.ps1`（固定 Python312 + 两个依赖目录）、`tests/test_bookmark_and_unit_inheritance.py`（新增 5 项边界单测 + 繁体单位断言）、`tests/test_corpus_ingestion.py::test_untitled_table_chunk_falls_back_to_section_path`。

### [Log-04] 下游检索起步：BM25-only 索引 + 混合检索骨架 + MVP Recall@5 基线（耗时：0.5天）

* **踩坑现象**：解析层已冻结，但 `src/retrieval`、`src/agent`、`eval` 全是 1 行 TODO，`data/index` 为空；本机只有 numpy，没有 torch / sentence-transformers / faiss，且嵌入与 LLM 凭据都未配置。若先装 PyTorch 再搭检索，会把时间花在环境和模型权重上，迟迟拿不到召回基线。
* **迭代方案**：
1. 依赖只走 `--target` 轻量安装：`jieba` / `rank-bm25` / `openai` / `python-dotenv`（`D:\shixi\tmp\rag-deps`），`scripts/py.ps1` 将其加入 `PYTHONPATH`，不碰系统 site-packages、不装 torch/faiss。
2. `src/ingestion/indexer.py`：BM25 索引 `search_text`（已繁转简），原文 `text` 原样返回；`embedding_ready=false` 的块正常进 BM25、Dense 阶段自动跳过；向量编码抽象为 OpenAI 兼容 Embedding 客户端（`.env` 的 `EMBEDDING_API_KEY/BASE_URL/MODEL`），未配置时 `auto`/`hybrid` 自动降级 BM25-only，不报错。
3. `src/retrieval/hybrid_retriever.py`：BM25 + NumPy 内积双路 + RRF（`k=60`，可配权重），预留 FAISS/Rerank 扩展口；实现 `companies` / `exclude_companies` / `doc_type` / `industry` / `doc_id` / `chunk_type` / `source_file_contains` 前置过滤；表块按 `parent_id` 去重并回查父表（保留最高 RRF 分）。
4. `eval/mvp_queries.json` 落 5 道题（事实 3 / 对比 1 / 汇总 1），gold 只标 `doc + page`，`eval/eval_rag.py` 输出 Hit@5 / Recall@5 / MRR、逐题 Top-5 与 gold 命中标记。
* **效果对比**：

| 索引 | 块数 | 构建耗时 | Hit@5 | Recall@5 | MRR |
|---|---|---|---|---|---|
| MVP（美的+格力 6 份） | 2,190 | 7.2s | **1.00** | **0.80** | **0.557** |
| 全量 40 份（同题集 + 元数据过滤） | 10,545 | 13.9s | 0.80 | 0.70 | 0.507 |

逐题（MVP）：`q1 格力非经常性损益` rank1 / `q2 美的 2026Q3 主要财务数据` rank1 / `q3 美的 2025 营收与归母净利` rank3 / `q4 美的 vs 格力 2025 对比` recall 0.50（格力 p7 命中，美的 p26 未进 Top5）/ `q5 业务结构与战略差异` recall 0.50（格力 p37 命中，美的业务概览未进 Top5）。

* 索引体积：父表只保留被当前索引引用且去掉 bbox/溯源字段后，MVP 索引 125MB → 24MB、全量索引 175MB → 76MB（`parents.jsonl` 103MB → 748KB / 3.4MB）。

* 关键观察：① 事实型题目 BM25 已足够，gold 基本在 rank1–3；② 多文档对比题与汇总题是短板，单靠 BM25 词面匹配难以同时召回两篇文档的异章节证据；③ 全量索引下 q4/q5 被同公司其他报告期文档挤占，说明 `companies + doc_type` 过滤还不够，后续需要 `fiscal_period` 或年份过滤。
* **留档素材**：`data/index_mvp/meta.json`、`data/index/meta.json`、`eval/reports/bm25_baseline.json`、`eval/reports/bm25_full_corpus.json`、`tests/test_hybrid_retrieval.py`（10 项：BM25 召回、公司/文档类型/行业过滤、自动降级、父表去重、Dense 跳过非就绪块、RRF、数字去逗号分词、gold 匹配）。全量测试 **145 项全绿**。


### [Log-05] 报告期过滤 + 文档均衡召回：全量索引追平 MVP（耗时：0.5天）

* **踩坑现象**：Log-04 里全量 40 份索引比 MVP 低 10 个点（Recall@5 0.70 vs 0.80），根因是同公司 2026 中报/三季报挤占了「2025 年报」题目的召回位。而 `metadata.fiscal_period` / `period_type` 在语料里**全是 `None`**——解析层当时按「不编造」原则留空，所以单纯加过滤器查不到任何东西。
* **迭代方案**：
1. 新增 `src/retrieval/periods.py`：优先用 `metadata.fiscal_period`，缺失时从文件名确定性推断 `fiscal_period`（`annual`/`semi_annual`/`q1..q4`）+ `report_year` + `period_end`，并记录 `period_source`（`metadata`/`filename`）。规则顺序按「半年度 > 三季度 > 一季度 > 年度 > 泛季度」排列，避免「半年度报告」被「年度报告」子串误吃；支持中文数字年份（「二零二六年」）与月末表述（「九月底止」→ `2026-09-30`、按日历季度取 `q3`）。研报类无财期概念，只暴露发布年份。
2. `metadata_matches()` 增加 `fiscal_period`/`period_type`/`report_period` 与 `report_year`/`fiscal_year`/`year` 过滤（any-of 语义）；**无法判定报告期的块按 fail-closed 丢弃**，不让未知期号污染期内查询。`resolve_period()` 带 `lru_cache`，40 份文档的重复解析被缓存掉。
3. 索引侧 `enrich_record_period()` 把推断值回填进 `chunks.jsonl` 的 metadata（不改源 chunk），`meta.json` 增加 `period_distribution` / `document_periods` 便于审计；`INDEX_SCHEMA_VERSION` → `rag-index-v2-period-metadata`。
4. 修多文档题的「单篇长年报霸榜」：`search()` 增加 `diversify_by_doc`（默认开），对 RRF 结果按 `doc_id` 轮转取样。单文档题行为不变（无文档可轮转），只改变选择顺序、不改分数。
5. `eval_rag.py` 增加 `--strip-period-filters` / `--no-diversify` 两个消融开关，报告里记录 `filters` 与 `period_filters_applied`。
* **效果对比**（同一 5 题、`top_k=5`）：

| 索引 | 报告期过滤 | 文档均衡 | Hit@5 | Recall@5 | MRR |
|---|---|---|---|---|---|
| 全量 10,545 | ✗ | ✗ | 0.80 | 0.70 | 0.507 |
| 全量 | ✓ | ✗ | 0.80 | 0.80 | 0.567 |
| 全量 | ✗ | ✓ | 0.60 | 0.60 | 0.440 |
| **全量** | **✓** | **✓** | **1.00** | **0.90** | **0.600** |
| MVP 2,190 | ✓ | ✓ | 1.00 | 0.90 | 0.617 |
| MVP | ✗ | ✓ | 0.60 | 0.60 | 0.450 |

逐题变化：`q4 美的 vs 格力 2025 对比` recall 0.50 → **1.00**（两篇文档都进 Top-5）；`q3 美的 2025 营收` 首次命中 rank 3 → 2；`q5 业务结构与战略差异` recall 0.50（格力 p37 命中，美的「業務概覽」仍被 p78 战略段压住）。**全量索引 Hit@5 / Recall@5 已与 MVP 追平**（MRR 0.600 vs 0.617，差一篇文档位置）。

* 关键观察：① 报告期过滤是这批语料最划算的一步，纯规则、零算力、全量 +10 点；② 「文档均衡」单独用会掉分（0.60），**必须与报告期过滤叠加**——池子里混着错期文档时轮转只会把噪声文档抬上来；③ q5 剩下的缺口是词面匹配的真实上限（「业务结构」vs「業務概覽」），要靠 Dense 语义召回 + Rerank，而不是继续调 BM25。
* **留档素材**：`eval/reports/bm25_full_corpus.json`、`bm25_baseline.json`、`abl_full_period_nodiv.json`、`abl_full_noperiod_div.json`、`abl_full_noperiod_nodiv.json`、`abl_mvp_noperiod_div.json`；`tests/test_report_period.py`（24 项：文件名解析 6 类、metadata 优先、回填幂等、过滤器 4 类、fail-closed、embedding 重试/批大小/条数校验、索引回填与 strict 模式）、`tests/test_hybrid_retrieval.py::DocumentDiversificationTest`（3 项）。全量测试 **172 项全绿**。

#### [Log-05 补丁] 评测报告默认文件名不再写死 `bm25_baseline.json`

* **踩坑现象**：`--report` 默认值是固定的 `eval/reports/bm25_baseline.json`，跑一次 hybrid 或加消融开关就会把冻结的 BM25 基线覆盖掉（12-03 01:33 已被一次临时运行覆盖，需按表重跑才能复原）。
* **动作**：① `eval/eval_rag.py` 去掉 `DEFAULT_REPORT`，新增 `index_tag()` + `default_report_path()`，默认名改为 `<索引标签>_<模式>_top<k>[_nofilter][_nodiv].json`（`index_mvp` → `mvp`、`index` → `all`），显式 `--report` 仍可覆盖；② `meta` 里补 `report_path`，报告可自证来源；③ `tests/test_hybrid_retrieval.py` 加 `ReportPathTest`（3 项：不复用基线名、消融标记入名、索引标签映射）。
* **验证**：`py.ps1 eval/eval_rag.py --mode bm25` → 输出 `eval/reports/mvp_bm25_top5.json`（1.00 / 0.90 / 0.6167），`bm25_baseline.json` 修改时间保持 01:33:55 未被触碰；全量测试 **175 项全绿**。

### [Log-06] Hybrid 混合检索落地与 MVP / 全量消融封板（耗时：0.5天，2026-12-03）

#### 1. 向量化与混合索引构建

* **Embedding 配置**：SiliconFlow OpenAI 兼容接口，`BAAI/bge-large-zh-v1.5`（1024 维，与本地 `data/tokenizers/bge-large-zh-v1.5` 切片预算同源），`batch_size=32`，`min_interval=0.05s`，索引 Schema `rag-index-v2-period-metadata`。
* **MVP 子集（`data/index_mvp`）**：2,190 块（美的 + 格力 6 份财报），成功编码 **2,144** 条向量，精准跳过 46 条 `embedding_ready=false` 超长块，构建耗时 **46.69s**。
* **全量语料（`data/index`）**：10,545 块（40 份文档），成功编码 **10,177** 条向量，其余超预算块跳过并由 BM25 兜底。

#### 2. MVP 子集三路消融（2,190 块，开启财期过滤 + 文档轮转均衡）

| 检索模式 | Hit@5 | Recall@5 | MRR | 关键题表现 |
| :--- | :---: | :---: | :---: | :--- |
| BM25-only | 1.00 | 0.90 | 0.617 | `q2` #1 精准命中摘要表 p[2]；`q5` 仅中格力、漏掉美的 |
| Dense-only (`bge-large-zh-v1.5`) | 1.00 | 0.90 | **0.867** | `q5` 美的《致股東》p[15] 排 #1，但漏掉格力；`q2` p[2] 掉出 Top-5（首次命中 #3） |
| **Hybrid (BM25 + Dense + RRF)** | **1.00** | **1.00** | 0.750 | **`q5` 双公司全中**（#4 格力、#5 美的）；`q2` 拉回 #2 且 p[2] 回到 #5；`q4` 前 2 位双杀 |

#### 3. 全量语料检索演进对比（10,545 块，40 份文档）

| 阶段 / 方案 | 财期过滤 + 文档均衡 | Hit@5 | Recall@5 | MRR | 核心改进 |
| :--- | :---: | :---: | :---: | :---: | :--- |
| 全量 BM25 基线 | ✗ | 0.80 | 0.70 | 0.507 | 存在跨期挤占与单文档霸榜 |
| 全量 BM25 优化 | ✓ | 1.00 | 0.90 | 0.600 | 消除跨期与霸榜，`q4` 满召回 |
| **全量 Hybrid (BM25 + Dense + RRF)** | **✓** | **1.00** | **0.90** | **0.800** | **MRR 较优化 BM25 再涨 +0.200**；`q1/q3/q4` 均 #1 命中，`q4` 前 3 全中，`q5` 格力升至 #2 |

#### 4. 核心诊断与工程决策

1. **双路互补得到定量验证**：`q5` 上 BM25 与 Dense 各丢一半证据，RRF 合并后在 MVP 上将 Recall@5 顶至 1.00；`q2` 上 BM25 弥补了纯 Dense 对精确表名（`一、主要財務數據` vs `五、季度財務報表`）的漂移。
2. **RRF 的 Recall/MRR 权衡**：MVP 下 Hybrid 虽实现满召回，但单路排 #1 的结果被另一路名次稀释（MRR 0.867 → 0.750）。保留该观察作为后续大样本评测若精排不足时引入 Cross-Encoder（如 `bge-reranker-v2-m3`）的触发依据，当前不提前过拟合。
3. **全量与 MVP 排序差异根因**：相同公司/财期过滤下 Dense 余弦分不变，差异来自 40 份全量语料改变 BM25 全局 IDF 与 `avgdl`，使全量 `q5` 格力升至 #2（拉高全量 MRR 至 0.800），同时将美的《管理層討論與分析》p[25, 26] 推至 #5 替代了标注页 p[15]《致股東》。
4. **检索层封板与阶段切换**：
   * 已完成：评测报告默认路径由固定 `bm25_baseline.json` 改为按 `<index>_<mode>_top<k>[_nofilter][_nodiv].json` 自动命名，不同 mode / 消融不再互相覆盖（见上一节 Log-05 补丁）。
   * 5 题页码级检索评测已触及区分度上限，检索层正式封板；下一步直接构建 LangGraph MVP 端到端链路，再统一扩充 30–50 题 Golden Dataset。

* **留档素材**：`eval/reports/mvp_bm25_top5.json`、`mvp_dense_top5.json`、`mvp_hybrid_top5.json`、`all_bm25_top5.json`、`all_hybrid_top5.json`、`data/index_mvp/meta.json`、`data/index/meta.json`、`src/retrieval/embedding_client.py`、`src/retrieval/hybrid_retriever.py`；全量测试 **175 项全绿**。

### [Log-07] LangGraph MVP 端到端闭环：5 节点 + 受控回环（耗时：0.5天，2026-12-03）

* **踩坑现象**：
1. `src/agent/` 只有 4 个 TODO 存根，`langgraph` 在固定 Python312 环境里**未安装**；`src/retrieval` 的接口虽已封板，但 agent 层需要把 `search(query, top_k, filters)` 的返回结构（`metadata.unit`/`source_pages`/`parent.text`）重新标准化。
2. 首轮真实链路：Planner 与 Writer 各成功一次后，第 3 次调用开始返回 **402 account balance insufficient**，同一 Key 的 `/embeddings` 也 402——`hybrid` 模式下 `search_dense` 直接抛异常，整条链路会崩在 Retriever，而不是降级。
3. Critic 确定性页码核查误报：同一份年报会命中多个 chunk（p[25,26]、p[68,69]…），用 `{doc: pages}` 字典推导只留下**最后一个 chunk** 的页码，导致合法引用 `p.25` 被判 `cited_page_not_in_evidence`。
* **迭代方案**：
1. `state.py`：Pydantic 定义 `SubQuery`/`EvidenceItem`/`CalcResult`/`CriticVerdict`，`AgentState` 用 TypedDict，仅 `trace` 走 `operator.add` reducer；其余键由单一节点写入，保持确定性。
2. `tools.py`：OpenAI 兼容 `ChatClient`（`complete` / `complete_json`，容错解析 ```json / 前后夹杂散文 / 裸对象，修复 1 次仍失败则抛 `LLMFormatError`，不静默返回 `{}`）；`search_financial_docs()` 复用 `HybridRetriever` + `resolve_period` + 父表展开，保留 `unit`/`unit_source`/页码/`period_match`；`run_python_calc()` 走 AST 白名单（禁 Import/Attribute/Subscript/循环/推导式/字符串，函数仅 `round/abs/min/max/sum/int/float/pow`，`__builtins__={}` 兜底，节点数 240 + 指数 64 双上限）。
3. `nodes.py`：Planner 输出 `intent/needs_calc/sub_queries`（对比题按公司拆分），失败退回规则拆解（公司词表来自索引元数据）；Retriever 逐条检索、`parent_id` 去重、财期过滤为空时二次放宽并标 `relaxed=True` + `period_match`；Calculator 只在 `needs_calc ∩ 有数字证据` 时触发，代码错误自动修正 1 次；Writer 空证据/全量期不符时**确定性拒答**（不调 LLM）；Critic 先做确定性核查（引用页码∈证据、文档名∈证据、金额可回溯到证据或沙盒且允许 1e3/1e4/1e8 量级换算），通过后才交 LLM 复核。
4. `graph.py`：`StateGraph(AgentState)`，`Critic` 通过则 `END`，否则按 `action` 回 `retriever`/`writer`；`retry_count>=1` 时强制 `finish`，杜绝死循环；新增 `run_agent()` 与 `-m src.agent.graph` CLI（单题/批量/`--json-out`/`--quiet`）。
5. 健壮性补丁：Retriever 节点捕获 dense 侧异常并一次性降级 `mode="bm25"`（trace 标 `degraded`）；Writer 的 LLM 失败也写入 `error` 字段并如实拒答，不再只看 `available` 标志。
* **效果对比**：
1. 单元测试：新增 `tests/test_agent_mvp.py` **37 项**（沙盒 12 / JSON 容错 7 / Planner 5 / 检索适配 2 / 图流转 6 / Critic 确定性 4 / 词表 1），全量 **212 项全绿**（旧 175 项未改动）。
2. 语料外陷阱题 `美的集团2027年一季度净利润`：全量索引 hybrid 下 1.1s 跑完，规则 Planner 取 `2027/q1` → 严格过滤 0 命中 → 放宽财期召回 2025/2026 证据 → `period_match=False` → Writer 确定性拒答「召回证据的报告期与问题不一致（现有证据仅覆盖 2025, 2026 年）」，Critic 接受，`retry=0`。
3. MVP 5 题：真实索引检索正常（单题 5–10 条证据、对比题 2 条 SubQuery、10 条证据），但 **SiliconFlow 账户余额不足（402）**，Writer/Critic 全链路无法产出正文，统一如实拒答并在 `error` 字段标记 `writer_llm_error`；embedding 同样 402，链路自动降级 BM25 后仍完成召回。
* 关键观察：① 拒答路径比"看起来有答案"更重要——402 和 2027 两种失败都落在同一套确定性拒答里，没有编造；② Critic 的确定性检查必须放在 LLM 之前，否则每次都要为幻觉付一次 token；③ 真实数据暴露的「同文档多 chunk 页码并集」bug 是单测 stub 覆盖不到的，说明端到端跑真实索引不能省。
* **留档素材**：`src/agent/{state,tools,nodes,graph}.py`、`tests/test_agent_mvp.py`、`eval/reports/agent_mvp_run.json`（6 题轨迹）、`requirements-agent.txt`、`scripts/py.ps1`（新增 `agent-deps`）。全量测试 **212 项全绿**。

### [Log-08] Agent 真实链路三修：推理模型空回复 / 财期漏映射 / 计算误触发（耗时：0.5天，2026-12-03）

* **踩坑现象**：
1. 双公司对比题（q4/q5，10 条证据）在 calculator / writer / critic 处报 `LLMFormatError: model returned an empty message`，单公司 5 条证据的 q1–q3 却正常。统计 q4/q5 证据总字符仅 4,843 / 4,846（单条最大 762），**不是上下文超长**。
2. 真实探针（同一 prompt 分别 `max_tokens=1200 / 4096`）返回 `finish_reason=stop`，但 `usage.completion_tokens_details.reasoning_tokens` 高达 714 / 1,469，`reasoning_content` 长度 1,207 / 2,399。`deepseek-flash` 是推理模型，思维链计入 `max_tokens`；Calculator 只给 600、Planner/Critic 700、Writer 1200，reasoning 一旦吃满即 `finish_reason=length` + `content` 为空。
3. q2「2026年前三季度」的 planner 把 `period_type` 返回为 `null`，period 过滤整体失效，证据混入《2026中期报告》（semi_annual）与行业周报（period=None）。
4. q1「非经常性损益项目及金额合计」被 LLM 判为 `needs_calc=true`，Calculator 只产出 `result = 1296810974.72`（纯抄数）。
5. 复核 q4 时发现更深一层：Calculator 用 `result = min(revenue_diff, profit_diff)` 把两个指标压成一个数，Writer 把净利差 149.47 亿元当成营收差引用；该数字确实来自沙盒，确定性 Critic 无法判伪。
* **迭代方案**：
1. `src/agent/context_manager.py`（替换 TODO）：新增确定性上下文预算——总预算 16,000 chars、单条 1,600 chars，按 `company` 分桶后用水位法（water-fill）分配配额，避免一家公司的长父表挤占另一家；裁剪时优先保留表名/单位行/表头与含数字、金额单位、财务行标签的行，其余散文回填，单条不足 80 chars 直接丢弃。渲染保留 `E1..En` 原序，`stats` 记录 `total_chars / groups / truncated / dropped`。
2. `tools.py` 加固 `ChatClient`：新增 `DEFAULT_MAX_TOKENS=2048`；每次调用解析并记录 `finish_reason / prompt_tokens / completion_tokens / reasoning_tokens / reasoning_chars / has_reasoning_content / refusal` 到 `last_meta`；`content` 为空时最多重试 2 次，`finish_reason=length` 则把 `max_tokens` 翻倍（上限 8192），仍为空才抛错，异常文本携带完整诊断 JSON。
3. Planner：新增中文财期映射表（前三季度/三季报/Q3 → q3；上半年/中报/半年报/H1 → semi_annual；一季度/一季报/Q1 → q1；二季度/Q2 → q2；四季度/Q4 → q4；年报/全年/年度 → annual，顺序保证「半年度」先于「年度」），并在 `coerce_plan` 中对模型返回的 `null` 用 sub_query 文本、再退到问题文本回填 `period_type` / `fiscal_year`；Prompt 同步写入映射规则。
4. 计算触发收敛：新增 `wants_calc(question)`（只看差值/同比/占比/换算/谁更高这类真实算术意图）与 `reconcile_calc_need()`，在 planner 节点覆盖 LLM 的判断并同步所有 sub_query；Calculator 增加 `has_real_arithmetic()`（AST 必须含 `BinOp`），`result = 常数` 会被打回一次，仍为抄数则跳过且不产生 calc 记录。
5. 多指标结果：`CalcResult` 增加 `values: Dict[str, float]`，沙盒回传全部命名赋值；Calc Prompt 要求每个指标各算一个变量（`revenue_diff` / `profit_diff`），禁止用 `min/max/sum` 合并不同指标；Writer Prompt 展示全部命名结果并要求按指标对应引用，Critic 把「结果错配到别的指标」列为数值错误。
6. Writer/Critic Prompt 收敛判定口径：只查「数值与单位、引用页码、该拒答是否拒答」，措辞、小数位、指标名细微差异不判不通过，避免为格式偏好白跑一轮。
* **效果对比**：
1. 单元测试新增 19 项（上下文预算 5 / 空回复与诊断 3 / 财期映射 4 / 计算门控 3 / 沙盒多结果 1 / 图流转 3），全量 **231 项全绿**（原 212 项未改动）。
2. 真实全量索引（10,545 块）+ `deepseek-flash` 重跑 6 题：**6/6 通过 Critic，0 次重试**；q1 `needs_calc=False`、calc=0；q2 过滤条件为 `fiscal_period=['q3']`，证据只剩《2026年第三季度报告》；q4 29.7s 产出 `revenue_diff=2,880.53` 与 `profit_diff=149.47` 并各自引用，q5 23.1s；陷阱题 1.9s 拒答。
3. 上下文实测占用 `ctx=2,233 / 3,831 / 4,858 / 5,227 / 6,328`（上限 16,000），说明本轮空回复根因是**输出预算**而非输入超长；预算管理器作为 30–50 题与更大 `top_k` 的保险保留。
4. 环境侧：SiliconFlow embedding 账户仍 402，首个 dense 请求失败后 Retriever 自动降级 BM25 并贯穿本批其余题目（trace 标 `degraded`），检索与答案不受影响；LLM 侧余额正常。
* 关键观察：① 推理模型的 `max_tokens` 必须按「思维链 + 正文」估算，600/700 这种常规值会稳定产出空回复；② 空回复不能只抛一句 `empty message`，必须把 `finish_reason/usage/reasoning` 带进异常，否则只能靠猜；③ 单 `result` 的沙盒会诱导模型把多个指标压成一个数，保留全部命名结果才能真正杜绝「A 指标的数被安到 B 指标上」。
* **留档素材**：`src/agent/context_manager.py`、`src/agent/{tools,nodes,state}.py`、`tests/test_agent_mvp.py`、`eval/reports/agent_mvp_run_v3.json`（6 题轨迹）、`eval/reports/agent_mvp_run.json`（修复前对照）。全量测试 **231 项全绿**。

### [Log-09] EDD 轻量工具补齐：Bad Case 台账 + 运行对比 + 统计口径拆分（耗时：0.2天，2026-12-03）

* **踩坑现象**：Log-08 已经修完 4 个真问题，但工程上仍留三个口子：① 所有结论只散落在日志正文里，没有可检索的 Bad Case 台账，换人接手无法快速知道"哪些坑踩过、被哪个测试守住"；② CLI 的收尾只有一句 `6/6 passed critic (6 refused)`，**LLM 故障导致的拒答和语料缺失导致的有效拒答被算成同一类**，402 那次就是这样"看起来全绿"；③ 扩题到 30–50 题后，只能靠肉眼逐条比对两次 JSON，无法自动发现退化。
* **迭代方案**：
1. `docs/badcase_ledger.md`：BC-001（推理模型思维链吃满 `max_tokens` 导致空回复）、BC-002（"前三季度"未映射 `q3`）、BC-003（单期事实题误触 Calculator 抄数）、BC-004（**标量错配**：`min(revenue_diff, profit_diff)` 把两个指标压成一个数，净利差被当营收差引用）。每条固定七段：现象 / 误导性线索 / 根因（模型层·工具层·审核层）/ 修复 / 验证 / 回归防线 / 教训；文末给出新增模板与收口标准（**没有"删掉修复就会红"的测试，不算修好**）。BC-004 额外记录"已知缺口"：确定性核查只能验证数字可溯源，验证不了数字归属。
2. `src/agent/state.py`：新增 `classify_result()` 与 `status_rank()`，把一次运行分成 `answered_pass / answered_warn / valid_refused / error_refused` 四类；**带 `error` 的拒答一律不算有效拒答**（`error` 可来自 result 或 `loop_status`）。
3. `src/agent/graph.py`：收尾改为四类计数 + `status: OK/FAIL`；出现 `answered_warn` 或 `error_refused` 时退出码为 1，CI 可直接拦截；单题行标记改为 `PASS/WARN/REFUSED/ERROR`。
4. `eval/compare_runs.py`：支持 agent 报告（`--json-out` 产物）与检索报告（`eval_rag.py` 产物）两种形态。agent 侧按 `question_id`（无 id 时按题干文本）配对，状态下降即 regression；证据条数、引用数、答案篇幅塌陷（>40%）、重试增加进 warnings；calc 数量与重试减少这类"变好"的差异进 notes，不制造噪音。检索侧 `hit -> miss`、recall 下降、`first_hit_rank` 变差均为 regression。支持 `--markdown`（贴日志）、`--json-out`、`--strict`；有 regression 返回 1。
* **效果对比**：
1. v1 与 v3 真实报告对比：`fixed=2`（q4/q5 从 `error_refused` 转为 `answered_pass`）、`regressed=0`、`drift=1`（q3 引用数 5→4，值得看一眼）、`same=3`；q1 的 `calc_runs 1 -> 0` 被正确归为 note 而不是告警。
2. 检索报告对比（`bm25_baseline` vs 关闭财期过滤的消融）：识别出 3 处 regression（q4/q5 `hit -> miss`、q3 `first_hit_rank 1 -> 4`），`verdict: REGRESSION`、退出码 1。
3. 真实全量索引冒烟 2 题（陷阱题 + q3）：输出 `1 answered_pass | 0 answered_warn | 1 valid_refused | 0 error_refused`、`status: OK`、退出码 0，有效拒答不再和故障拒答混在一起。
4. 新增 `tests/test_eval_compare.py` 18 项（分类 7 / agent 对比 8 / 检索对比 3），全量 **249 项全绿**（旧 231 项未改动）。
* 关键观察：① "统计口径"本身就是一种防线——把 `error_refused` 单独计数后，402 那类故障再也无法伪装成"6/6 通过"；② 对比工具的价值在于区分 `warning` 与 `note`，否则每次正常修复都会被自己的工具判成退化，最后没人看；③ Bad Case 台账必须绑定测试名，否则一年后只剩故事，没有防线。
* **留档素材**：`docs/badcase_ledger.md`、`eval/compare_runs.py`、`src/agent/state.py`（`classify_result`）、`src/agent/graph.py`（`summarize` / 退出码）、`tests/test_eval_compare.py`、README「验证与防退化（EDD）」小节。全量测试 **249 项全绿**。

### [Log-10] 36 题跨行业 Golden Dataset + Plain RAG 对照组 + 确定性评分器（耗时：0.5天，2026-12-03）

* **踩坑现象**：
1. 此前所有对比都是"自己和自己比"——`bm25_baseline` vs `hybrid` 只有 5 道 MVP 题，题量小到**任何一次偶然命中都能改变结论**；也没有对照组证明"Agent 这套 Planner/Calculator/Critic 到底带来了什么增量"。
2. 题目只能靠手写，而 `expected_numbers` 一旦拍脑袋，评测就变成"用错的标尺量对的答案"：同一份年报里 `803,964,958,000 元` = `8,039.65 亿元`，单位错一位就是 100 倍误差；页码更是必须落在真实 chunk 上，否则 `gold_hit` 恒为 0 却看不出原因。
3. 语料里有三种不规范财期：理想是《截至2026年9月30日止季度业绩》这种公告式命名、腾讯用中文数字日期 + 百万元单位、阿里是 3 月 31 日截止的非自然财年。只按"2026年三季报"字符串匹配的题目会在这些文档上系统性失败。
4. 36 题 × 每题 5–10 次 LLM 调用，中途一次 429/超时就会让整批重跑，**用真金白银换一次运气的成本太高**。
* **迭代方案**：
1. `eval/golden_queries.json`（36 题，4 板块 × 5 题型）：家电（美的/格力）、汽车（比亚迪/长安/理想）、互联网（腾讯/阿里）、半导体设备（中微/北方华创）共 8 份定期报告 + 13 份行业研报，题型严格配比 `fact 10 / compare_calc 8 / cross_period_calc 6 / summary 6 / trap_refusal 6`；**前 5 题沿用 MVP 原题原文**，保证历史报告（`agent_mvp_run_v3.json`）仍可打分。每题固定字段 `id/category/question/companies/expected_period/must_refuse/requires_calc/gold_docs/gold_pages/expected_numbers/key_points`，`expected_numbers` 带 `label/value/unit/rel_tol`（长安归母净利 0.59 亿元这种小基数单独放 `rel_tol=0.02`）。
2. **数值不靠手写，靠脚本从原文取**：先用一次性探针脚本按 `docs / grep / page` 三个子命令翻 `data/chunks/all_chunks.jsonl` 读到原始表格行，再由生成脚本落盘；生成脚本对每条 `gold_docs` 断言"文档 stem 在 `meta.json` 里唯一存在"、每个 `gold_pages` 断言"该页码在真实 chunk 里出现过"，任一断言失败即中断，不允许写出未核实的题。
3. `eval/verify_golden.py`：把上面的断言固化成可重复执行的校验器（`validate()` 返回错误列表，供 CLI 与单测共用），额外校验题型配比、`trap_refusal` 必须 `must_refuse=true` 且不得带 `gold_docs`、非陷阱题不得 `must_refuse`。CI/单测每次跑都会重新核对索引。
4. `eval/run_plain_rag.py`（公平对照组）：**刻意阉割 Agent 能力**——原句直接进 `HybridRetriever`，不拆子查询、不做实体/财期过滤、不触发 Calculator、不做 Critic 复核，单次生成后即出答案；Prompt 与证据渲染复用 `nodes.render_evidence()`，确保两边看到的证据文本格式完全一致，差异只来自"有没有 Agent 流程"。产出 JSON 与 `graph.py --json-out` 同构（`mode="plain_rag"`），可直接喂给 `compare_runs.py` 与评分器。
5. `eval/score_eval.py`（全确定性，无 LLM-as-a-Judge）：五类指标——① 检索 `Hit@K` + 财期纯净度；② 数值与单位（先把 `元/千元/万元/百万元/亿元/万亿` 及繁体、`%/百分点/倍` 归一化，再按 `rel_tol` 比对，区分 `correct` / `magnitude_error`（单位错一位）/ `wrong` / `missing`）；③ 引用忠实度（`[文档名 p.页码]` 必须能在召回证据里找到，抽不出文档名的记为 `unattributed` 而不是硬塞给上一个引用）；④ 陷阱拒答准确率 + 业务题误拒率；⑤ 时延、`calc_runs`、`error_refused`。`--markdown` 输出 Plain vs Agent 并排表。
6. 批量跑批加**断点续跑 + 轻量并发**：`src/agent/batch.py` 的 `RunLedger` 每题跑完立刻 `append + flush + fsync` 到 `<report>.partial.jsonl`，重跑时按 `question_key()`（优先 `id`/`question_id`，退化为归一化题干）跳过已完成题；`--workers 3` 走线程池并发（LLM 调用是 IO 等待，无需多进程），`--no-resume` 可强制重跑。两个 runner 共用同一套参数。
* **效果对比**：
1. Golden 集：36 题 / 引用 27 份不同文档（8 份定期报告 + 13 份研报 + 跨期复用的中报、年报）/ 33 条 `expected_numbers` / 14 道 `requires_calc` / 6 道必须拒答；`verify_golden.py` 输出 `OK: schema, categories, gold docs and pages all check out`。
2. 覆盖到的"不规范口径"确实都在题里：q8 理想公告式命名、q9 腾讯中文数字日期 + 百万元、q10 阿里 3 月截止财年、q16 阿里与自然 Q3 对齐后的跨口径对比、q27 需要跨"三季报本年 + 去年年报"取数。
3. 冒烟（真实全量索引 10,545 块）：`run_plain_rag.py --ids q31` 对语料外公司正确拒答且引用真实页码；重跑输出 `resume: 1 done, 0 to go`；`score_eval.py --report` 单报告打分正常；`--plain/--agent --markdown` 并排表正常输出。
4. 历史报告兼容：拿 `agent_mvp_run_v3.json` 直接打分，`questions: scored 4 / not_run 32`（旧报告只有 6 题）、`hit@k 1.000`、`period_purity 1.000`、`citation 24/24`、trap 1/1——说明评分器对老格式不炸，36 题新报告能直接接上。
5. 新增 `tests/test_eval_scoring.py` 27 项（Golden 校验 5 / 单位与数值 7 / 引用忠实度 2 / 检索命中与财期 3 / 报告指标 7 / 断点续跑 2 / 拒答识别 1），全量 **276 项全绿**（旧 249 项未改动）。
6. 冒烟过程本身又抓到一个坑（已归档 **BC-005**）：q34「格力2026年报营收」Agent 答「现有语料未披露…无法回答」，内容完全正确，但 `refused=false`——因为 Writer 只在确定性路径（无证据 / 财期不符 / 空答案）置 `True`，LLM 生成的正文一律 `False`；而对照组 Plain RAG 没有结构化信号、只能读文本。结果**同一句拒答，对照组算对、Agent 算编造**。修复落在评分器：`REFUSAL_HINTS` 与 `looks_like_refusal()` 上移到 `src/agent/state.py` 三方共用，`score_eval` 改判 `refused = 标志位 or 文本`，并记录 `refusal_source`（`flag`/`text`）。同报告重打分从 `1/2 correct, 1 hallucinated` 变为 `2/2 correct, 0 hallucinated`。**刻意不改** Agent 的 `refused` 语义：`status_rank` 认为 `valid_refused(1) < answered_pass(3)`，若把文字拒答也置 `True`，"把幻觉改成诚实拒答"这种修复会在回归对比里显示成退化。
* 关键观察：① 评测集的最大风险不是"题不够多"，而是"标准答案本身是错的"——所以 `expected_numbers` 必须由脚本从原文取、由校验器每次重新核对，人只负责出题和写 `key_points`；② 单位归一化必须先于数值比对，否则 `803,964,958,000` 和 `8,039.65` 会被判成完全不同的答案，而这恰恰是最容易出的一类错（`magnitude_error` 单独成一档就是为了让它显形）；③ 对照组必须"共享同一套检索和 Prompt"，只砍流程，否则跑出来的差距说不清是流程的还是实现的；④ 断点续跑不是体验优化而是成本控制——36 题的批次里，一次 429 重跑的钱够跑三遍完整消融；⑤ **对比评测的口径必须落在同一处**，哪一方多一个结构化字段，就有一方会被自己的字段惯坏（BC-005）。
* **留档素材**：`eval/golden_queries.json`、`eval/verify_golden.py`、`eval/run_plain_rag.py`、`eval/score_eval.py`、`src/agent/batch.py`、`src/agent/state.py`（`looks_like_refusal`）、`src/agent/graph.py`（`--ids/--limit/--workers/--no-resume`）、`tests/test_eval_scoring.py`、`docs/badcase_ledger.md`（BC-005）、README「Golden Dataset 与 Plain vs Agent 对照评测」小节。全量测试 **276 项全绿**。

### [Log-11] 6 题实战抽检七修：计算意图 / 内部编号引用 / 双期公告 / 派生指标 / 计算空转（耗时：0.5天，2026-12-03）

* **踩坑现象**（真实全量索引 + `deepseek-flash`，抽检 `q16,q17,q18,q29,q34,q35`，报告 `eval/reports/_agent_sample6.json`）：
1. **q29 拒答**：planner 正确拆 2 条子查询、精准召回三季报与半年报两笔营收，但 `needs_calc=False` → 不触发 Calculator → Writer 按"严禁心算"拒答，`calc_results=[]`。
2. **q35 引用失真**：Writer 写 `[E5 p.12]`、`[E2 p.1；E3 p.14]`，用内部证据编号代替文档名，页码本身也是编的；Critic 判过，`Citation Faithfulness` 只有 0.684。
3. **q16 漏召回**：阿里那份《2026年九月底止季度业绩及…六个月中期业绩公告》被标成 `semi_annual`，`q3` 过滤直接排除，retriever 打出 `relaxed_period=5`，捡回来的全是 `q2/annual` 页，收入页 `[8,9]` 从未进入 Top-5，差额答错。
4. **q17 缺数**：美的 5 条证据全是现金流量表/资产负债表/封面，p.2 的「营业收入 107,322,446 千元 / 归母净利润 14,947,334 千元」一次没进；而 Calculator 又用 `result = round(gree_npm - gree_npm, 4)` 自减空转出 `0`，Writer 被迫在正文解释这个 0。
5. **评测器假阳性**：Plain RAG 的 q29 结论是错的 `67.05 亿元`，但正文操作数 `3,621,269,580.33 元`（36.21 亿，距 gold 0.38%）落在 1% 容差内，全文扫描判 `correct`，`Numeric Accuracy` 虚高到 0.250。
6. 修复过程中又暴露两个误报：`1亿元=1e8元` 的换算说明被金额正则读成"8元"，让一份**完全正确**的 q29 答案判不过 Critic（`answered_warn`）；`[原始数据分别见上述两文档 p.6、p.9]` 这种合法回指被判 `unattributed`，把 q16 引用忠实度压到 0.875。
* **迭代方案**：
1. `wants_calc()`：关键词表补 `减去/扣除/加上/加总/倒推/折算/平均/高出/低于/增幅/同比增量/环比增量/单季/单季度/费用率/资产负债率/周转率/每股收益/roe`；新增 `_distinct_periods()` 收集问题里出现的财期（先剥"半年报/半年度"，否则 `半年报` 里的 `年报` 会误判年度），**≥2 个财期 + 出现「单季/减去/扣除/倒推/差额」→ 强制 `needs_calc=True`**。BC-003 的 q1 拦截保持不变。
2. Writer/Critic 引用纪律：`WRITER_SYSTEM` 明令禁止 `[E1 p.2]`；`deterministic_issues()` 增加第 0 条规则 `EVIDENCE_ID_CITATION`，命中即 `retry_write`；`CRITIC_SYSTEM` 同步该判据。检查顺序前置——先判"是不是真引用"，再判"引用对不对"。
3. `periods.py` 新增 `parse_periods()` 返回文档覆盖的财期**集合**（主标签不变，避免索引与历史报告漂移）；`metadata_matches()` 与 `_period_match()` 主标签不匹配时改用集合交集。全量 40 份文档中只有阿里这一份产生多财期。
4. `expand_derived_terms()`：识别 净利率/毛利率/费用率/占比/比重/周转率/资产负债率，在 `reconcile_calc_need()` 里把底层科目（营业收入、净利润、营业成本、销售费用…）追加进子查询——报表里从来没有"净利率"这一行，不展开就永远召不到利润表。
5. `has_self_cancellation()`：AST 里 `Sub`/`Div` 两侧 `ast.dump` 相同即判空转，Calculator 不落盘并带提示重试一次；`CALC_SYSTEM` 第 9 条给出合法出口（`{"code": "", "explain": "缺少…"}`），因为硬性要求"必须有运算符"会诱发形式合规的假计算。
6. `score_eval.py`：新增 `conclusion_segment()`，有「结论/总结/答案/综上」行时**只在该行取数**，无结论行或结论行无数字时回退全文并记 `number_scope`，把口径显式化。
7. 两个误报：`_MONEY` 加 `(?<![\d.eE])` 排除科学计数法，并新增 `_UNIT_DEFINITION` 在金额核查前剔除单位定义句；`check_citations()` 增加回指解析（上述/前述/同上/两文档 → 收集前 240 字符内已点名的文档，**仅当所有页码都存在**才计 `valid`）。
* **效果对比**（同 6 题、同索引、同模型，修复前 `_agent_sample6.json` → 修复后 `_agent_sample6_final.json`）：
1. Agent 侧指标：`Hit@k 0.750 → 1.000`、`Numeric Accuracy 0.250 → 1.000`、`Citation Faithfulness 0.684 → 1.000`、`False Refusal Rate 0.750 → 0.000`、陷阱拒答 `1.000 → 1.000`；`answered_pass` 3 → 5、`answered_warn` 0 → 0（中间版本出现过 1 次，正是 `1e8元` 误报）、`valid_refused` 1、`error_refused 0`。
2. 逐题：q29 由拒答变为 `36.35 亿元`（gold 36.35）；q16 差额由错值变为 `641.83 亿元`，`relaxed_period` 归零、阿里证据 5 条全部 `period_match=True`（含 `[8,9]`、`[9]`）；q17 由"美的缺数"变为 `13.93% vs 10.90%`、差 `3.03 个百分点`；q35 引用 `0/6 → 2/2`；q18、q34 保持正确。
3. Plain RAG 对照（同一份 `_plain_sample6.json`，用新评分器重打）：`Hit@k 0.000`、`Numeric Accuracy 0.000`（q29 的 `correct` 假阳性被消除）、`False Refusal Rate 0.750`。最终并排表：Agent 在 Hit@k / 数值 / 误拒率三项 +1.000/-0.750，引用与陷阱拒答打平，代价是时延 `9.8s → 22.3s`。
4. 单测：新增 `tests/test_regressions.py` 26 项 + `tests/test_eval_scoring.py` 6 项（结论段 4 项、回指 2 项），全量 **308 项全绿**（旧 276 项未改动）。
* 关键观察：① **"要不要计算"不能只靠词表**——跨期求单季是结构上的算术需求，必须用报告期数量做第二判据；② **给模型的内部标识符一定会被当成对外标识符用**，只靠 Prompt 提醒不算防线，必须有确定性拦截；③ **财期不是标量**，港股"季度+中期"合发公告把 period 建模成单值，等于在数据层丢掉一半事实；④ **硬性格式要求会诱发形式合规的空输出**，凡是"必须有 X"的约束都要同时给出"确实没有 X 时输出什么"的合法出口；⑤ **评测器和被测系统一样需要看懂结构**，全文正则等价于"文中出现过正确数字就算对"，在多步计算题上几乎必然假阳性；⑥ **误报和漏报一样是缺陷**，而且更难发现——它伪装成"模型质量差"，把修复方向带偏。
* **留档素材**：`src/agent/nodes.py`（`wants_calc`/`_distinct_periods`/`expand_derived_terms`/`has_self_cancellation`/`EVIDENCE_ID_CITATION`/`_UNIT_DEFINITION`）、`src/retrieval/periods.py`（`parse_periods`）、`src/retrieval/tokenization.py`、`src/agent/tools.py`（`_period_match`）、`eval/score_eval.py`（`conclusion_segment`/回指解析）、`tests/test_regressions.py`、`eval/reports/_agent_sample6.json`（修复前）、`eval/reports/_agent_sample6_final.json`（修复后）、`docs/badcase_ledger.md`（BC-006 ~ BC-012）。全量测试 **308 项全绿**。

### [Log-12] 全量 36 题终局收口：研报路由 / 否定式引用 / 单季表召回 + 公平重打分（耗时：0.5天，2026-12-03）

* **踩坑现象**（真实全量索引 + `deepseek-flash`，36 题，报告 `eval/reports/agent_golden.json` 与 `golden_scores.json`）：
1. **q24 整题答偏**：12 条证据全部是《阿里巴巴-W：2026财务年度报告》，答案第一句是"现有语料未披露任何汽车行业研报"，`Hit@k=0`。q22 的 5 条证据里混进 3 份公司定期报告，模型只能自认"不构成三份研报"；q23 的 5 个槽位被 2 份年报占掉。
2. **q34 全场唯一 WARN**：拒答正文写"语料中没有《格力电器：2026年年度报告》"，Critic 判 `cited_doc_not_in_evidence`，白烧一次 `retry_write`。
3. **q14 拒答**：长安侧证据全是 p.8 的"年初至报告期末"利润表，唯一有单季数的 p.1「主要会计数据」表从未进 Top-5，模型如实说"未披露单季营收"。
4. **评测器两侧偏差**（同一份答案，Agent 被判错、Plain 被判对，或反之）：q2 的 `367,364,936[《…》p.2]千元` 因引用插在数字与单位之间而**根本没被解析成数字**，判 `wrong`；q21/q22 这类先给完整对比、末尾附一句"腾讯未披露同类分部"的长文被整题判成拒答（`False Refusal` 虚高）。
5. **黄金集标注瑕疵**：q9 题干只问收入却要求归母净利润、q27 只问增量却要求增速、q10/q28 的正式利润表页未列入 `gold_pages`，导致 q9/q10/q28 的 `Hit@k` 在答案完全正确的情况下仍为 0。
6. **修完 q22 又炸出旧坑**：研报召回从 5 条涨到 8 条后，Writer 在 8192 token 上限内写完思维链、正文仍为空（`finish_reason=length`），整题 `error_refused`。同一个 BC-001 换了触发条件重新出现。
* **迭代方案**：
1. `is_research_question()` + `apply_research_scope()`：研报题（含 研报/行业报告/行业策略/深度报告/周报，且不含 年报/季报/半年报/业绩公告）清空 `fiscal_year/period_type`、打 `doc_type="research"`，并按 `research_industry()` 映射 `industry` 桶（auto/semi/appliance/internet）。`SubQuery` 新增 `doc_type`/`industry` 两个字段并在 `filters()` 下发；`doc_type` 零命中时自动退回无该过滤再搜一次。
2. 槽位策略用实测数据决定：`diversify_by_doc` 已能让 5 个槽装下 5 份不同文档（q22 3/3、q23 3/3、q24 4/4 全部在 `top_k=5` 命中），所以 `research_slots()` 只在"六份及以上"时追加，避免把同一份研报的重复 chunk 灌进 16k 上下文。
3. Critic 引用核查加否定语境豁免：`_negated_mention()` 向前 16 字符、**先按标点切到同一小句**再匹配否定词；只豁免裸 `《…》`，括号内文档名永不豁免。
4. `needs_quarter_table_hint()`：单季 + 营收/净利润 + 只点名一个报告期 → 子查询追加 `本报告期 主要会计数据 单季`；双财期题（q29）与"前三季度"题（q2）显式排除。
5. 评分器两处修正（对 Plain 与 Agent 同等生效）：`strip_inline_citations()` 在取数前剥离夹在数字与单位之间的引用（引用忠实度仍用原文核查）；`refusal_strength()` 把拒答拆成 `flag / strong_text / weak_mention / none`，只有前两者算 `refused`，且 Plain 侧不采信其存储的 `refused` 字段（它没有结构信号，只能读文本）。
6. `MAX_TOKENS_CEILING` 8192 → 12288：空回复重试链被"3k→6k→8k"卡死，第三次仍写不完思维链；上限是成本护栏不是正确性目标，必须给"长答案 + 长思维链"留出空间。
7. 黄金集校准（全部经 `eval/verify_golden.py` 复核）：q9 去掉归母净利润并补 p.5,6；q27 去掉增速；q10 补 p.183（合并综合收益表）；q28 补 p.8,9（三季 vs 二季对比表）。
* **效果对比**（同一把尺子、同一份 `plain_golden.json` 重打分；Agent 侧仅重跑受影响的 4 题并合并为 `agent_golden_v2.json`）：
1. 终局并排表（括号为该比率的分母，**题级与项级是两个尺子**）：Hit@k `0.567 (17/30 题) → 1.000 (30/30 题)`、Period Purity `0.464 → 0.968`（25 题均值）、Numeric 题级 `0.458 (11/24 题) → 1.000 (24/24 题)`、Numeric 项级 `0.531 (17/32 项) → 1.000 (32/32 项)`、Citation Faithfulness `0.980 (145/148 条) → 1.000 (200/200 条)`、Trap Refusal `1.000 (6/6 题) → 1.000 (6/6 题)`、False Refusal `0.467 (14/30 题) → 0.000 (0/30 题)`、Mean Latency `10.9s → 30.0s`、Calc Runs `0 → 15`、Error Refusals `0 → 0`。
2. 尺子校准本身带来的变化（未重跑任何一题，只重打分）：Agent Hit@k `0.867→0.967`、Numeric（题级）`0.833→0.958`、False Refusal `0.133→0.133`；Plain Hit@k `0.500→0.567`、Numeric（题级）`0.417→0.458`、False Refusal `0.667→0.467`。**两侧同向改善**，说明修的是尺子不是某一方的答案。
3. 4 题重跑：q14 `74.50 亿元`（gold 74.50，`Hit@k=1`）；q22 5 条证据覆盖 3 份研报、`retry=0`；q24 四份研报全部命中、不再误拒；q34 `retry 1→0`、`answered_pass`。
4. 回归对比 `eval/compare_runs.py --base agent_golden.json --new agent_golden_v2.json`：`fixed=1 regressed=0 drift=1 same=34`。
5. 单测：新增 `ResearchRoutingTest`（7）/`NegatedDocumentMentionTest`（4）/`QuarterTableHintTest`（4）/`InlineCitationNumberTest`（3）/`RefusalTierTest`（4），全量 **329 项全绿**（旧 308 项未改动）。
6. **收口后自审出一处口径混写**：对外概述写成"Numeric 0.458（17/32）"，但 `17/32 = 0.531`，而 0.458 是题级的 `11/24`——两个尺子被并进了一对括号。根因不是算错，是**产物只存了比率没存分子**（`numeric` 里只有 `question_accuracy`，分子要靠 `0.4583 × 24` 反推），于是复述时随手抓了另一个块里的 `17/32`。修法：`score_eval.py` 补存 `questions_correct` 与 `item_accuracy`，`--markdown` 表把分母印进单元格（`0.458 (11/24 题)` / `0.531 (17/32 项)`），并新增 `MetricLabelTest`(3) 解析表格断言"每个百分比都等于它旁边的 n/m"。**指标必须自带分母，否则再正确也会被读错。**
* 关键观察：① **"报告期"是财报的概念，不是文档的概念**——用 `fiscal_period` 去过滤研报，因为研报该字段为空，过滤等价于"全部删除"；过滤器必须能表达"这类文档没有这个字段"；② **槽位不够的直觉往往是错的**：实测 5 个槽 + 文档级轮转就能装下 4 份研报，盲目加大 `top_k` 只会把同一份长报告的重复 chunk 灌进上下文，反而把 Writer 的思维链顶爆；③ **引用核查要区分"提及"与"断言"**，"没有《X》"和"见《X》"是相反语义，纯字符串匹配必然误判其中一种；④ **评测器的偏差比模型的错误更值得先修**：q2 的格式误杀完全源于"要求引用"与"取数"两套规则不兼容，模型是照做的一方；⑤ **同一个坑会换触发条件回来**：BC-001（思维链吃满预算）在召回变好、上下文变长的当天就复发了，说明修"预算上限"比修"某次报错"更接近本质；⑥ **指标的口径要和数值一起落盘**，只存比率等于把解释权留给读者，而读者（包括自己）一定会算错。
* **留档素材**：`src/agent/nodes.py`（`is_research_question`/`apply_research_scope`/`research_industry`/`research_slots`/`needs_quarter_table_hint`/`_negated_mention`）、`src/agent/state.py`（`SubQuery.doc_type|industry`、`refusal_strength`/`is_refusal`）、`src/agent/tools.py`（`MAX_TOKENS_CEILING`）、`eval/score_eval.py`（`strip_inline_citations`、拒答分层）、`eval/golden_queries.json`（q9/q10/q27/q28 校准）、`eval/reports/agent_golden_v2.json`、`tests/test_regressions.py`、`tests/test_eval_scoring.py`、`docs/badcase_ledger.md`（BC-013 ~ BC-015）。全量测试 **329 项全绿**。

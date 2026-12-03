# RAGFlow v0.22.0 表格算法来源与修改

- 上游：https://github.com/infiniflow/ragflow
- 固定提交：`a36a0fe71c58993d629016b3f3eab224e25be306`，标签 `v0.22.0`。
- 许可证：本目录 `LICENSE`；原文件保留版权声明。
- 原始快照：`recognizer.py`、`table_structure_recognizer.py`、`pdf_parser.py`、`rag_tokenizer.py`，SHA-256 记录在 `UPSTREAM.json`。这些文件只用于溯源，不直接导入。
- `table_core.py` 从原始源码提取 Recognizer 的纯几何方法、TableStructureRecognizer 的构表/跨度方法，以及 `_table_transformer_job` 的文字结构关联段。去除模型加载、服务端和 GPU 依赖。原方法名与主体保留。
- 唯一构表主体修复：HTML 写出时对原生文字转义，避免 `<`、`&` 变成标签或实体。几何关联函数被提取为独立 `tag_table_boxes`。
- `tokenizer_compat.py` 用 jieba 提供 tokenize/tag 接口。**不等价于原 RagTokenizer**，可能改变 blockType 分类。
- 推理沿用项目 `DeepDocVisual`，不是直接运行官方 Recognizer。TSR 行列范围对齐在项目适配层中复用官方逻辑。
- 模型沿用已固定的 `InfiniFlow/deepdoc` 提交 `9c7aa2c730d7a242d7f04cf6109a6a239aefc717`；文件哈希在 `data/models/deepdoc/<revision>/manifest.json`。代码版本与模型仓库提交分别记录，不声称是官方成套发布的组合。
- 上游在该提交没有根目录 NOTICE（请求返回 404），保留 LICENSE 与源码声明。本地文档不将代码许可推定为所有模型/依赖的许可。

当前接入的是“官方表格核心算法的原生文字适配”，不是完整 RAGFlow、OCR 或 PDF 解析管线的复现。跨页续表仍使用本项目既有逻辑。

## 2026-12-02：统一无框表结构适配

- 继续共用 `DeepDocVisual` 的版面/TSR 模型；文字表、数字表、混合表不分别训练或调用三套检测器。
- `visual_text_table.py` 新增不依赖数字的结构恢复：用预测行保存记录边界，单元格内部保留换行，按列检查内容类型；原生文字列对齐只提供候选，需 TSR 和完整性检查才能接收。
- `borderless_table.py` 补充表头整体顺序约束、同列换行归并及真实跨列表头；原始文字/坐标、空白格与跨格覆盖关系分别保存。错位过大、行边界不明确时保留复核。
- `table_continuation.py`、`table_processing.py` 分别处理追加记录、同一记录续写和新表；同一单元格续接需强证据并保留两页来源。表头缺失不能把第一条数据当表头，确认续表后才继承旧表头。
- 有框/边框未知的表沿用原有严格规则，完整规则结果受保护。无框前置文字按角色判断，证据不足只关联、暂不拼接。
- 以上是本项目适配层设计，不是逐字复刻官方完整解析流程。回归用例包含真实 PDF、固定历史预测框及受控几何；它们不能直接换算为全库准确率。

### 候选结构与联合校验适配

`joint_table_candidates.py` 为失败的期间财务表提供少量候选：模型原列、稳定数字对齐列、由真实表头佐证的稀疏数据列。沿用模型跨格证据恢复表头，再检查全文覆盖、金额归属、表头路径和结构冲突；不同候选若产生不同且均有效的映射则继续复核，不按列数挑选。

已确认的页眉页脚通过统一原生文字视图应用到全部恢复分支。候选不补写财务值，也不把未知的前置文字默默删除：未解释的父表头会阻止该候选。当前新增候选分支明确限于可识别的期间表头，不能等同于任意复杂表头的完整联合推断；其他表仍沿用原有视觉恢复和复核流程。

固定回归样本包含比亚迪年报124、127、131页；原始预测保存在 `tests/fixtures/byd_joint_cases.json`，源码未硬编码页码、金额或四列结构。

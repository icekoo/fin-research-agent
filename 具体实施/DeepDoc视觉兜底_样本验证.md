# DeepDoc视觉结构：美的年报样本验证

## 结论

已真实运行官方DeepDoc ONNX权重，不是用人工表格冒充模型结果。第11页自动定位整表并识别6列，恢复“项目＋2025至2021五个年度”，原生文字重组为10行指标、50个数据数值。括号负数25个，繁体文字、币种单位、重列说明保留；数字和原生文字覆盖检查通过。

模型最初把“收入、营业成本”放在同一视觉行。本项目利用原PDF中数值的文字基线细化行边界，未手填或改写数值。这是官方视觉权重加本项目结构重组，不是完整运行RAGFlow全链路。

| PDF文件页序 | 视觉列数 | 数据行数 | 数值数量 | 内容覆盖 | 结论 |
| --- | ---: | ---: | ---: | --- | --- |
| 11 | 6 | 10 | 50 | 通过 | 已对照原图核对，样本可用 |
| 12 | 6 | 8 | 40 | 通过 | 同类财务表样本；尚未逐单元格人工核验 |
| 132 | 原始6框→后处理5列 | 8 | 30 | 通过 | 表头段/数据段列框合并；恢复“每股價格 / 最高、最低”，真实空值保留 |

第132页原始预测把“最低价”的表头段和数据段分成两个横向高度重叠、纵向互补的列框。新增后处理：保留原始框，统一列范围；只有横向重叠充分、中心接近、纵向互补，且一框有至少两个数据数值、另一框仅为表头时才合并。两框都有数据支持或横向属于不同列时不合并，不按“空列”直接删除。随后根据上方父标题和相邻子标题的原生文字位置，恢复父子表头，保留源坐标和合并事件。

数字一个没丢，仍可能列结构错误；内容覆盖校验不是充分条件。原始`detections.png`仍展示模型预测的6个列框，修复后的5列见`table.md`、`table.html`、`tables.json`中的`normalized_columns`和`column_merge_events`。共54项测试通过，包括真实空列不删、两框都有数据不合并和第11页负数/繁体/单位回归。

本次第11页数据区无真实空值，因此不能用它证明空值场景已验证。已有规则解析的空白处理保留，视觉路径仍需其他样本验证。

## 实现和来源

- 官方权重：`InfiniFlow/deepdoc`，固定revision `9c7aa2c730d7a242d7f04cf6109a6a239aefc717`，仅下载layout.onnx和tsr.onnx，约88MB。
- 预处理与后处理参考[RAGFlow v0.20.5 recognizer.py](https://github.com/infiniflow/ragflow/blob/v0.20.5/deepdoc/vision/recognizer.py)及[LayoutRecognizer4YOLOv10](https://github.com/infiniflow/ragflow/blob/v0.20.5/deepdoc/vision/layout_recognizer.py)。相关代码Apache-2.0，Copyright 2025 The InfiniFlow Authors；修改适配代码位于`src/ingestion/deepdoc_visual.py`，不是原版RAGFlow包。
- PDF只在本地处理，没有上传PDF给外部服务。OCR未启用，文字取自原PDF。
- 每次输出保存源PDF哈希、模型revision与权重哈希、预测框、逐单元格原生词及坐标。
- 可选依赖见`requirements-deepdoc-sample.txt`；权重不纳入Git。

## 复现

先安装PDF依赖及可选视觉依赖，运行`python scripts/download_deepdoc_models.py`下载固定权重，再运行：

```powershell
python scripts/validate_deepdoc_sample.py --pdf "data/raw_pdfs/appliance/filings/美的集团/美的集团：2025年度报告.pdf" --page 11 --out "output/pdf/midea_deepdoc_page_11"
```

第12、132页同理。每页目录输出`detections.png`、`detections.json`、`tables.json`、`table.md`、`table.html`。

## 接入边界

现已在样本原型外增加显式启用的混合解析校验层，并重跑家电目录9份PDF：共2303块，169页尝试视觉，39张表经额外校验接受（美的2025年报25张、中期报告14张）。美的第11页6列、第132页5列已写入正式解析与分块。其余31份文档未变，原PDF哈希未变。结果见`output/pdf/appliance_hybrid_refresh/混合解析与复核汇总.md`。

独立`assemble_native_table`输出的`automatic_ingestion_ready=false`仍表示原型单独不能直接入库；实际是否接收由混合校验层的事件`status=accepted`及表格`visual_validation`决定。校验失败则保持原文和复核记录，不等同于人工已验真。美的年报仍有81个退化候选，中报51个；不能宣称102个候选已全部解决。

第132页多余列与多层表头已通过样本验证，其总计行最高价、最低价的空值也保留。可选视觉路径已经启用到本次家电批次；后续继续针对未通过的空值/文本表/跨页表样本改进，不根据几个成功样本直接判定美的整份年报解析完成。56项回归测试通过。

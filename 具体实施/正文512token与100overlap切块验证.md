# 正文 512 token + 100 overlap 验证

## 实现与口径

- 代码：[text_chunking.py](../src/ingestion/text_chunking.py)，已接入 [validate_pdf_pages.py](../scripts/validate_pdf_pages.py)。
- 使用 `BAAI/bge-large-zh-v1.5` 的真实 tokenizer，不以字符数估算 tokens；未下载模型权重。
- Tokenizer 来自 [官方 tokenizer.json](https://huggingface.co/BAAI/bge-large-zh-v1.5/resolve/main/tokenizer.json) 和 [官方 tokenizer_config.json](https://huggingface.co/BAAI/bge-large-zh-v1.5/resolve/main/tokenizer_config.json)。本地文件哈希、库版本与参数记录在输出元数据中。
- 关闭 tokenizer 截断和 padding，按 `add_special_tokens=False` 编码整段清洗正文。
- 同一文档的连续选定页面按阅读顺序拼接正文行，以换行分隔；页码不连续或文档不同则另起一段。
- 正文已排除表格、重复页眉和页脚。去除表格后的正文会顺序连接；当前是固定 token 窗口基线，没有按章节或表格位置额外建立切分边界。
- 每窗口最多 512 个正文 tokens，相邻窗口在原始 token 序列中重叠 100 个；通常步长为 412。
- 使用 tokenizer 的字符 offsets 截取原文，保留原来的大小写与标点，避免 decode 引入空格或改变原文。
- WordPiece 子词边界可能影响截取后重新编码的 token 数，因此还检查返回正文重新编码后不超过 512；必要时收缩窗口结尾，再从该结尾回退 100 个源 tokens。
- **512 不包含 `[CLS]`、`[SEP]` 等特殊 token。** 输出同时记录含特殊 token 的长度。实际调用 Embedding 前还需按模型输入上限预留特殊 token、前缀等开销，不能把 512 正文直接等同于完整模型输入预算。

## 本次样本结果

PDF 物理页 9、10、11、12，代码下标为 8–11。

单页正文 token 数分别为 49、75、428、253。连续页拼接后共 805 个 tokens，产生：

| 块 | 源 token 区间（左闭右开） | 正文 token 数 | 与前块重叠 | 来源页 |
| --- | --- | --- | --- | --- |
| 1 | [0, 512) | 512 | 0 | 9、10、11 |
| 2 | [412, 805) | 393 | 100 | 11、12 |

表格仍保持 8 个整表块，未混入正文切分。本次只验证切块与来源追溯，不计算 Recall@5，也不代表实际 Embedding 输入已验证。

## 来源与输出

- [text_chunks.md](../output/pdf/byd_pages_9_12/text_chunks.md)：正文切块预览。
- [text_chunks.json](../output/pdf/byd_pages_9_12/text_chunks.json)：正文、token 区间及来源映射。
- [text_chunking_metadata.json](../output/pdf/byd_pages_9_12/text_chunking_metadata.json)：tokenizer 身份与切块参数。

每块含 `source_pages`、`source_block_ids`、`sources`。每条来源包含原始正文块 ID、页码、坐标、原块字符区间和本块字符区间，可以验证取出的文字确实来自对应原文。

`token_ids` 与 `token_start/end` 记录源序列窗口；`token_count` 是实际返回内容重新编码后的长度；两种计数分别保存，避免混淆子词边界的影响。

## 运行

在项目根目录、具备 `requirements-pdf-validation.txt` 中依赖的 Python 环境运行：

```powershell
python scripts/validate_pdf_pages.py `
  --pdf "data/raw_pdfs/auto/filings/比亚迪/新能源车_比亚迪_2025年_年度报告.PDF" `
  --pages 9 10 11 12 `
  --checks eval/pdf_checks/byd_pages_9_12.json `
  --text-chunk-size 512 `
  --text-overlap 100
```

默认 tokenizer 路径是项目内 `data/tokenizers/bge-large-zh-v1.5/tokenizer.json`。可用 `--tokenizer` 指定其他本地 tokenizer 文件，不会静默退回字符估算。

当前桌面内置 Python 的额外依赖安装在 `D:/shixi/tmp/pdf-validation-deps`，使用该解释器时需将此目录加入 `PYTHONPATH`。

```powershell
python -m unittest discover -s tests -v
```

新增检查覆盖真实样本精确重叠、来源区间回取、长正文不截断、英文子词与大小写、缺页/跨文档隔离，以及空文本和无效参数。

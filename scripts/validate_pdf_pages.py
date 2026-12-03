"""Small, auditable PDF parsing experiment; not a general financial PDF parser.

Example (run from project root):
  python scripts/validate_pdf_pages.py --pdf "path/to/report.pdf" --pages 9 10 11 12

Dependencies: PyMuPDF, pdfplumber. Originals are opened read-only.
"""

import argparse
import hashlib
import json
import math
import re
import sys
from collections import Counter
from pathlib import Path

import pdfplumber
import pymupdf

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.ingestion.table_processing import process_tables
from src.ingestion.block_links import link_page_blocks
from src.ingestion.pdf_parser import compact, markdown, inside, page_lines, margin_signature


def write_json(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pdf", type=Path, required=True)
    parser.add_argument("--pages", type=int, nargs="+", default=[9, 10, 11, 12])
    parser.add_argument("--out", type=Path, default=Path("output/pdf/byd_pages_9_12"))
    parser.add_argument("--checks", type=Path, help="Optional visually checked sample assertions")
    parser.add_argument("--table-max-rows", type=int, default=0, help="Optional forced row limit; 0 preserves small tables whole (default)")
    parser.add_argument("--table-max-chars", type=int, default=1800, help="Character budget including header/notes; not tokens")
    parser.add_argument("--tokenizer", type=Path,
                        default=Path(__file__).resolve().parents[1] / "data/tokenizers/bge-large-zh-v1.5/tokenizer.json",
                        help="Local tokenizer.json for body token chunking (BGE Chinese by default)")
    parser.add_argument("--text-chunk-size", type=int, default=512)
    parser.add_argument("--text-overlap", type=int, default=100)
    args = parser.parse_args()
    pages = sorted(set(args.pages))
    args.out.mkdir(parents=True, exist_ok=True)
    source = args.pdf.resolve()
    digest = hashlib.sha256(source.read_bytes()).hexdigest()
    with pymupdf.open(source) as doc, pdfplumber.open(source) as plumber:
        if not pages or min(pages) < 1 or max(pages) > len(doc):
            raise ValueError("Page numbers must be physical PDF pages, starting at 1")
        line_map = {n: page_lines(doc[n-1]) for n in pages}
        signatures = Counter()
        for n in pages:
            h = doc[n-1].rect.height
            signatures.update({margin_signature(line) for line in line_map[n]
                               if compact(line["text"]) and
                               (line["bbox"][3] < h*.08 or line["bbox"][1] > h*.90)})
        repeated = {s for s, count in signatures.items() if count >= max(2, math.ceil(len(pages)*.6))}
        results = []
        for n in pages:
            page, pp = doc[n-1], plumber.pages[n-1]
            # This experiment intentionally refuses unverified coordinate mappings.
            if page.rotation != 0 or any(abs(a-b) > .1 for a, b in zip(page.cropbox, page.mediabox)):
                raise ValueError(f"Page {n}: rotated/cropped page requires coordinate mapping")
            if max(abs(page.rect.width-pp.width), abs(page.rect.height-pp.height)) > .1:
                raise ValueError(f"Page {n}: library page sizes disagree")
            default_tables = pp.find_tables()
            # Word-exported PDFs contain wide background/text rectangles as well
            # as thin border rectangles. Keep text and thin borders, not fills.
            filtered = pp.filter(lambda o: o.get("object_type") != "rect"
                                 or min(o["width"], o["height"]) <= 1)
            tables = filtered.find_tables()
            records = []
            for i, table in enumerate(tables, 1):
                rows = table.extract()
                above = [line["text"] for line in line_map[n]
                         if table.bbox[1]-65 <= line["bbox"][3] <= table.bbox[1]
                         and not (margin_signature(line) in repeated and
                                  (line["bbox"][3] < page.rect.height*.08 or
                                   line["bbox"][1] > page.rect.height*.90))
                         and not any(inside(t.bbox, (line["bbox"][0]+line["bbox"][2])/2,
                                            (line["bbox"][1]+line["bbox"][3])/2) for t in tables)]
                has_header = any(re.search(r"20\d{2}年|第[一二三四]季度|董事会秘书", cell or "")
                                 for cell in rows[0])
                record = {"block_id": f"p{n:03}_table_{i:02}", "doc_name": source.name,
                          "page": n, "chunk_type": "table", "bbox": list(table.bbox),
                          "rows": rows, "cell_bboxes": [list(c) if c else None for c in table.cells],
                          "row_bboxes": [list(r.bbox) for r in table.rows],
                          "row_cell_bboxes": [[list(c) if c else None for c in r.cells] for r in table.rows],
                          "column_boundaries": [c.bbox[0] for c in table.columns] + [table.columns[-1].bbox[2]],
                          "nearby_text_above": above, "has_header": has_header,
                          "content": markdown(rows, has_header)}
                records.append(record)
            body, removed, table_chars = [], [], []
            for line in line_map[n]:
                y0, y1 = line["bbox"][1], line["bbox"][3]
                if (y1 < page.rect.height*.08 or y0 > page.rect.height*.90) and margin_signature(line) in repeated:
                    removed.append({"text": line["text"], "bbox": line["bbox"],
                                    "reason": "repeated_margin_text"})
                    continue
                kept = []
                for char in line["chars"]:
                    x0, y0, x1, y1 = char["bbox"]
                    if any(inside(t.bbox, (x0+x1)/2, (y0+y1)/2) for t in tables):
                        table_chars.append(char["c"])
                    else:
                        kept.append(char["c"])
                text = "".join(kept).strip()
                if text:
                    body.append({"doc_name": source.name, "page": n, "chunk_type": "text",
                                 "bbox": line["bbox"], "content": text})
            result = {"pdf_page": n, "width": pp.width, "height": pp.height,
                      "default_table_shapes": [[len(t.rows), len(t.columns)] for t in default_tables],
                      "filtered_table_shapes": [[len(t.rows), len(t.columns)] for t in tables],
                      "removed_margins": removed, "body": body, "tables": records,
                      "excluded_table_characters": len(table_chars),
                      "full_text": page.get_text(sort=True)}
            results.append(result)
            parts = [f"# PDF 第 {n} 页", "", "## 正文（已排除表格区域和重复页眉页脚）", ""]
            parts.extend(b["content"] for b in body)
            for record in records:
                parts.extend(["", f"## {record['block_id']}", "",
                              f"位置：`{record['bbox']}`", "",
                              "表前文字：" + " / ".join(record["nearby_text_above"]), "", record["content"]])
            (args.out / f"page_{n:03}_extracted.md").write_text("\n\n".join(parts), encoding="utf-8")
            (args.out / f"page_{n:03}_full_text.txt").write_text(result["full_text"], encoding="utf-8")
            # Annotated render: red tables, blue removed margin text.
            image_page = doc[n-1]
            for i, table in enumerate(tables, 1):
                image_page.draw_rect(pymupdf.Rect(table.bbox), color=(1, 0, 0), width=1)
                image_page.insert_text((table.bbox[0]+2, table.bbox[1]+10), f"T{i}", fontsize=9, color=(1, 0, 0))
            for item in removed:
                image_page.draw_rect(pymupdf.Rect(item["bbox"]), color=(0, .2, 1), width=1)
            image_page.get_pixmap(matrix=pymupdf.Matrix(1.5, 1.5)).save(args.out / f"page_{n:03}_annotated.png")
        blocks = link_page_blocks(results, "sha256:" + digest)
        # Potential page continuations: record evidence, do not silently merge.
        candidates = []
        for prev, nxt in zip(results, results[1:]):
            if nxt["pdf_page"] != prev["pdf_page"]+1 or not prev["tables"] or not nxt["tables"]:
                continue
            a, b = prev["tables"][-1], nxt["tables"][0]
            if (a["bbox"][3] > prev["height"]*.85 and b["bbox"][1] < nxt["height"]*.12
                    and len(a["rows"][0]) == len(b["rows"][0])
                    and abs(a["bbox"][0]-b["bbox"][0]) < 2
                    and abs(a["bbox"][2]-b["bbox"][2]) < 2):
                candidates.append({"previous_id": a["block_id"], "next_id": b["block_id"],
                                   "status": "needs_visual_confirmation", "pages": [prev["pdf_page"], nxt["pdf_page"]]})
        logical_tables, chunks, merge_decisions = process_tables(
            results, args.table_max_rows, args.table_max_chars)
        text_chunks, text_config = [], None
        if args.tokenizer:
            from src.ingestion.text_chunking import chunk_body, load_tokenizer, tokenizer_metadata
            text_chunks = chunk_body(results, load_tokenizer(args.tokenizer),
                                     args.text_chunk_size, args.text_overlap)
            text_config = {**tokenizer_metadata(args.tokenizer),
                           "chunk_size": args.text_chunk_size, "overlap": args.text_overlap}
            write_json(args.out / "text_chunks.json", text_chunks)
            write_json(args.out / "text_chunking_metadata.json", text_config)
            preview = ["# 正文 token 切块验证", "正文不含表格；连续页拼接；token 数不含特殊 token。"]
            for c in text_chunks:
                preview.extend([f"## 窗口 {c['token_start']}:{c['token_end']}",
                                f"正文 tokens: {c['token_count']}; 与前块重叠: {c['overlap_with_previous']}; 来源页: {c['source_pages']}",
                                c["content"]])
            (args.out / "text_chunks.md").write_text("\n\n".join(preview), encoding="utf-8")
        write_json(args.out / "parsed_pages.json", results)
        write_json(args.out / "blocks.json", blocks)
        block_preview = ["# 正文与表格的页面顺序", "order_index 从 0 开始；前后链接仅在同页内建立。"]
        for page in results:
            block_preview.append(f"## PDF 第 {page['pdf_page']} 页")
            for block in page["blocks"]:
                block_preview.extend([f"### {block['order_index']}: {block['local_block_id']}",
                                      f"block_id: `{block['block_id']}`",
                                      f"previous: `{block['previous_block_id']}`; next: `{block['next_block_id']}`",
                                      f"位置：`{block['bbox']}`", block["content"]])
        (args.out / "blocks.md").write_text("\n\n".join(block_preview), encoding="utf-8")
        write_json(args.out / "logical_tables.json", logical_tables)
        write_json(args.out / "table_chunks.json", chunks)
        write_json(args.out / "merge_decisions.json", merge_decisions)
        chunk_preview = ["# 表格行组切块预览", "字符预算不是 tokenizer token 数；超长单行不截断，标记 over_budget。"]
        for chunk in chunks:
            chunk_preview.extend([f"## {chunk['chunk_id']}",
                                  f"over_budget: {chunk['over_budget']}; review_required: {chunk['review_required']}",
                                  chunk["content"]])
        (args.out / "table_chunks.md").write_text("\n\n".join(chunk_preview), encoding="utf-8")
        write_json(args.out / "continuation_candidates.json", candidates)
        if args.checks:
            checks = json.loads(args.checks.read_text(encoding="utf-8"))
            by_page = {p["pdf_page"]: p for p in results}
            evaluated = []
            for check in checks:
                p = by_page[check["page"]]
                if check["kind"] == "cell":
                    actual = p["tables"][check["table"]-1]["rows"][check["row"]][check["column"]]
                    passed = compact(actual) == compact(check["expected"])
                elif check["kind"] == "body_contains":
                    actual = "\n".join(b["content"] for b in p["body"])
                    passed = compact(check["expected"]) in compact(actual)
                elif check["kind"] == "body_absent":
                    actual = "\n".join(b["content"] for b in p["body"])
                    passed = compact(check["expected"]) not in compact(actual)
                elif check["kind"] == "footer_removed":
                    actual = [compact(r["text"]) for r in p["removed_margins"]]
                    passed = str(check["page"]) in actual
                else:
                    raise ValueError(check["kind"])
                evaluated.append({**check, "passed": passed, "actual": actual})
            write_json(args.out / "sample_checks.json", evaluated)
            if not all(c["passed"] for c in evaluated):
                raise AssertionError("Sample checks failed; inspect sample_checks.json")
        write_json(args.out / "run_metadata.json", {"source_pdf": str(source), "sha256": digest,
                   "total_pages": len(doc), "selected_pdf_pages": pages,
                   "versions": {"pymupdf": pymupdf.VersionBind, "pdfplumber": pdfplumber.__version__},
                   "table_strategy": "pdfplumber lines after removing non-thin rectangles",
                   "table_chunk_limits": {"max_rows": args.table_max_rows, "max_chars": args.table_max_chars},
                   "text_chunking": text_config,
                   "scope": "sample validation with metadata binding, conservative cross-page joins, table character budgets, optional real-token body windows; no OCR"})
    print(json.dumps({"pages": pages, "tables": [len(p['tables']) for p in results],
                      "removed_margins": [len(p['removed_margins']) for p in results],
                      "continuation_candidates": len(candidates), "logical_tables": len(logical_tables),
                      "table_chunks": len(chunks), "merges": merge_decisions,
                      "text_chunks": [{"tokens": c["token_count"], "overlap": c["overlap_with_previous"],
                                       "pages": c["source_pages"]} for c in text_chunks],
                      "out": str(args.out.resolve())}, ensure_ascii=False))


if __name__ == "__main__":
    main()

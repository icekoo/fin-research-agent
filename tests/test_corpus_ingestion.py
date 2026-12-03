import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import pymupdf
from opencc import OpenCC
from src.ingestion.pdf_parser import parse_pdf
from src.ingestion.corpus_ingestion import infer_metadata, export_record, jsonl, process_document
from src.ingestion.text_chunking import load_tokenizer
from src.ingestion.block_links import link_page_blocks
from src.ingestion.export_budget import fit_text, fit_tables
from src.ingestion.table_processing import process_tables

ROOT = Path(__file__).resolve().parents[1]
TEST_TMP = ROOT / "tmp" / "pdf_tests"
TEST_TMP.mkdir(parents=True, exist_ok=True)


class CorpusIngestionTests(unittest.TestCase):
    def test_visual_fallback_restored_and_mode_changes_invalidate_cache(self):
        with TemporaryDirectory(dir=TEST_TMP) as directory:
            data=Path(directory);raw=data/'raw_pdfs';raw.mkdir()
            path=raw/'sample.pdf'
            with pymupdf.open() as doc:
                page=doc.new_page()
                page.insert_text((50,100),'Original native evidence remains available.')
                doc.save(path)
            models=data/'test_models';models.mkdir()
            for name in ['layout.onnx','tsr.onnx']:(models/name).write_bytes(b'mocked model; never loaded')
            rules_job={'path':str(path),'data':str(data),
                       'tokenizer':str(ROOT/'data/tokenizers/bge-large-zh-v1.5/tokenizer.json')}
            hybrid_job={**rules_job,'visual_model_dir':str(models),'table_backend':'native'}
            report={'hybrid_version':'test','attempted_pages':0,'accepted_tables':0,'events':[]}
            with patch('src.ingestion.hybrid_pdf.apply_visual_fallback',return_value=report) as visual:
                rules=process_document(rules_job)
                self.assertEqual(rules['parser_mode'],'rules_only')
                visual.assert_not_called()
                with patch('src.ingestion.corpus_ingestion.parse_pdf',wraps=parse_pdf) as parser:
                    hybrid=process_document(hybrid_job)
                    parser.assert_called_once()
                visual.assert_called_once()
                self.assertFalse(hybrid['cached'])
                self.assertEqual(hybrid['parser_mode'],'hybrid')
                self.assertIn('visual_fallback',hybrid)
                folder=data/'parsed_md'/hybrid['sha256']
                self.assertTrue((folder/'visual_fallback.json').exists())
                metadata=json.loads((folder/'metadata.json').read_text(encoding='utf8'))
                self.assertEqual(metadata['parser_config']['parser_mode'],'hybrid')
                self.assertEqual(metadata['parser_config']['visual_fallback']['table_backend'],'native')
                self.assertTrue(process_document(hybrid_job)['cached'])
                visual.assert_called_once()
                visual.reset_mock()
                with patch('src.ingestion.corpus_ingestion.parse_pdf',wraps=parse_pdf) as parser:
                    restored_rules=process_document(rules_job)
                    parser.assert_called_once()
                self.assertFalse(restored_rules['cached'])
                self.assertEqual(restored_rules['parser_mode'],'rules_only')
                self.assertNotIn('visual_fallback',restored_rules)
                visual.assert_not_called()

    def test_shared_parser_preserves_sample_cells(self):
        path = ROOT / "data/raw_pdfs/auto/filings/比亚迪/新能源车_比亚迪_2025年_年度报告.PDF"
        pages, _, details = parse_pdf(path, [9, 10, 11, 12])
        self.assertEqual(details["total_pages"], 268)
        self.assertEqual([len(p["tables"]) for p in pages], [4, 2, 2, 2])
        self.assertEqual(pages[2]["tables"][0]["rows"][1][1], "803,964,958,000.00")
        self.assertTrue(all(len(p["removed_margins"]) == 2 for p in pages))

    def test_short_document_and_unmapped_page_not_silently_lost(self):
        with TemporaryDirectory(dir=TEST_TMP) as directory:
            path = Path(directory) / "test.pdf"
            d = pymupdf.open()
            p = d.new_page()
            p.insert_text((50, 100), "The original evidence must survive.")
            p.set_rotation(90)
            d.save(path)
            d.close()
            pages, diagnostics, _ = parse_pdf(path)
            self.assertEqual(len(pages), 1)
            self.assertTrue(any(x["kind"] == "coordinate_mapping_required" for x in diagnostics))
            self.assertIn("evidence", " ".join(b["content"] for b in pages[0]["body"]))

    def test_financial_metadata_not_guessed_from_filename(self):
        root = Path("raw")
        p = root / "internet/filings/阿里巴巴/阿里巴巴：2026财务年度报告.pdf"
        result = infer_metadata(p, root, {"first_pages_text": "阿里巴巴"}, OpenCC("t2s"))
        self.assertIsNone(result["fiscal_period"])
        self.assertIsNone(result["period_start"])
        self.assertEqual(result["accounting_standard"], None)
        self.assertEqual(result["document_period_hint"]["year"], "2026")

    def test_jsonl_unicode_and_no_duplicate_append(self):
        with TemporaryDirectory(dir=TEST_TMP) as directory:
            path = Path(directory) / "records.jsonl"
            jsonl(path, [{"text": "财务数据"}, {"text": "表格\n第二行"}])
            self.assertEqual(len(path.read_text(encoding="utf-8").splitlines()), 2)
            self.assertIn("财务数据", path.read_text(encoding="utf-8"))
            jsonl(path, [{"text": "新内容"}])
            self.assertEqual(len(path.read_text(encoding="utf-8").splitlines()), 1)

    def test_traditional_search_copy_and_overlength_flag(self):
        tokenizer = load_tokenizer(ROOT / "data/tokenizers/bge-large-zh-v1.5/tokenizer.json")
        block = {"section_path": "業績"}
        chunk = {"chunk_id": "c", "doc_id": "d", "chunk_type": "text", "content": "營業收入"*300,
                 "source_pages": [1], "source_block_ids": ["b"],
                 "sources": [{"block_id": "b", "page": 1, "bbox": [0, 0, 1, 1]}]}
        record = export_record(chunk, {"companies": ["公司"]}, {"b": block}, OpenCC("t2s"), tokenizer)
        self.assertTrue(record["text"].startswith("營業收入"))
        self.assertIn("营业收入", record["search_text"])
        self.assertTrue(record["over_embedding_budget"])
        self.assertFalse(record["embedding_ready"])
        self.assertIsNone(record["parent_id"])

    def test_untitled_table_chunk_falls_back_to_section_path(self):
        tokenizer = load_tokenizer(ROOT / "data/tokenizers/bge-large-zh-v1.5/tokenizer.json")
        block = {"section_path": "第八节 财务报告 > 合并资产负债表", "block_id": "b"}
        chunk = {"chunk_id": "c", "doc_id": "d", "chunk_type": "table", "table_id": "t",
                 "content": "项目 | 金额", "table_title": None,
                 "source_pages": [8], "source_block_ids": ["b"],
                 "rows": [{"cells": ["项目", "金额"],
                           "sources": [{"block_id": "b", "page": 8, "bbox": [0, 0, 1, 1]}]}]}
        record = export_record(chunk, {"companies": ["公司"]}, {"b": block}, OpenCC("t2s"), tokenizer)
        self.assertEqual(record["metadata"]["section_path"], "第八节 财务报告 > 合并资产负债表")
        # A recognised table title still wins over the chapter path.
        chunk["table_title"] = "合并资产负债表"
        record = export_record(chunk, {"companies": ["公司"]}, {"b": block}, OpenCC("t2s"), tokenizer)
        self.assertEqual(record["metadata"]["section_path"], "合并资产负债表")

    def test_effective_body_budget_fits_full_normalized_input(self):
        tokenizer = load_tokenizer(ROOT / "data/tokenizers/bge-large-zh-v1.5/tokenizer.json")
        pages = [{"pdf_page": 1, "tables": [], "body": [{"doc_name": "test.pdf", "page": 1,
                  "chunk_type": "text", "bbox": [1, 1, 200, 100], "content": "營業收入與利潤。"*200}]}]
        blocks = link_page_blocks(pages, "test")
        blocks[0]["section_path"] = "一、主要财务数据与指标"
        lookup = {b["block_id"]: b for b in blocks}
        raw, records, budget = fit_text(pages, {"companies": ["阿里巴巴"]}, lookup, OpenCC("t2s"), tokenizer)
        self.assertGreater(budget, 100)
        self.assertLess(budget, 512)
        self.assertTrue(all(r["search_token_count_with_special_tokens"] <= 512 for r in records))
        self.assertEqual(raw[-1]["token_end"], raw[-1]["run_token_count"])
        self.assertTrue(all(raw[i-1]["token_ids"][-100:] == raw[i]["token_ids"][:100] for i in range(1, len(raw))))

    def test_table_budget_respects_whole_rows_or_flags_single_row(self):
        tokenizer = load_tokenizer(ROOT / "data/tokenizers/bge-large-zh-v1.5/tokenizer.json")
        pages = json.loads((ROOT / "output/pdf/byd_pages_9_12/parsed_pages.json").read_text(encoding="utf-8"))
        tables, _, _ = process_tables(pages)
        lookup = {b["block_id"]: b for p in pages for b in p["blocks"]}
        records, _ = fit_tables(tables, {"companies": ["比亚迪"]}, lookup, OpenCC("t2s"), tokenizer)
        for table in tables:
            own = [r for r in records if r["parent_id"].endswith(":"+table["table_id"])]
            self.assertEqual([row["cells"] for r in own for row in r["structure"]["rows"]],
                             [row["cells"] for row in table["rows"] if not row["is_header"]])
        self.assertTrue(all(not r["over_embedding_budget"] or len(r["structure"]["rows"]) == 1 for r in records))


if __name__ == "__main__":
    unittest.main()

import copy
import json
from pathlib import Path
import unittest

from src.ingestion.block_links import link_page_blocks
from src.ingestion.text_chunking import chunk_body, load_tokenizer

ROOT = Path(__file__).resolve().parents[1]


class TextChunkingTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tokenizer = load_tokenizer(ROOT / "data/tokenizers/bge-large-zh-v1.5/tokenizer.json")

    def pages(self, texts, numbers=None):
        pages = [{"pdf_page": n, "tables": [], "body": [
            {"page": n, "doc_name": "sample.pdf", "chunk_type": "text", "content": t,
             "bbox": [1, 10, 300, 100]}]} for n, t in zip(numbers or range(1, len(texts)+1), texts)]
        link_page_blocks(pages, "test-doc")
        return pages

    def check_windows(self, chunks):
        for index, chunk in enumerate(chunks):
            actual = self.tokenizer.encode(chunk["content"], add_special_tokens=False)
            self.assertEqual(chunk["token_count"], len(actual.ids))
            self.assertLessEqual(len(actual.ids), 512)
            self.assertEqual(chunk["window_token_count"], len(chunk["token_ids"]))
            if index and chunks[index-1]["run_index"] == chunk["run_index"]:
                previous = chunks[index-1]
                self.assertEqual(previous["token_end"]-chunk["token_start"], 100)
                self.assertEqual(previous["token_ids"][-100:], chunk["token_ids"][:100])
            else:
                self.assertEqual(chunk["token_start"], 0)
                self.assertEqual(chunk["overlap_with_previous"], 0)

    def test_real_pdf_result_and_exact_overlap(self):
        out = ROOT / "output/pdf/byd_pages_9_12"
        pages = json.loads((out / "parsed_pages.json").read_text(encoding="utf-8"))
        chunks = chunk_body(pages, self.tokenizer)
        saved = json.loads((out / "text_chunks.json").read_text(encoding="utf-8"))
        self.assertEqual(chunks, saved)
        self.assertEqual([c["token_count"] for c in chunks], [512, 393])
        self.check_windows(chunks)
        self.assertEqual(chunks[-1]["token_end"], chunks[-1]["run_token_count"])
        lookup = {b["block_id"]: b for p in pages for b in p["body"]}
        for chunk in chunks:
            for source in chunk["sources"]:
                original = lookup[source["block_id"]]["content"]
                self.assertEqual(original[source["block_char_start"]:source["block_char_end"]],
                                 chunk["content"][source["chunk_char_start"]:source["chunk_char_end"]])
            self.assertNotIn("803,964,958,000.00", chunk["content"])

    def test_long_chinese_source_not_truncated(self):
        pages = self.pages(["收入增长利润下降。"*400])
        chunks = chunk_body(pages, self.tokenizer)
        self.assertGreater(len(chunks), 3)
        self.check_windows(chunks)
        self.assertEqual(chunks[-1]["token_end"], chunks[-1]["run_token_count"])

    def test_english_wordpiece_edges_and_original_case(self):
        pages = self.pages(["CapitalExpenditure internationalization BYD 123,456.78. "*160])
        chunks = chunk_body(pages, self.tokenizer)
        self.check_windows(chunks)
        self.assertIn("BYD", chunks[0]["content"])

    def test_gaps_and_documents_are_not_joined(self):
        pages = self.pages(["收入"*300, "利润"*300], [1, 3])
        chunks = chunk_body(pages, self.tokenizer)
        self.check_windows(chunks)
        self.assertEqual(len({c["run_index"] for c in chunks}), 2)
        pages = self.pages(["收入"*300, "利润"*300])
        pages[1]["doc_id"] = "other-doc"
        chunks = chunk_body(pages, self.tokenizer)
        self.assertEqual(len({c["run_index"] for c in chunks}), 2)

    def test_short_empty_and_invalid_inputs(self):
        self.assertEqual(len(chunk_body(self.pages(["短正文"]), self.tokenizer)), 1)
        self.assertEqual(chunk_body(self.pages([""]), self.tokenizer), [])
        for size, overlap in [(0, 0), (512, 512), (512, -1)]:
            with self.assertRaises(ValueError):
                chunk_body([], self.tokenizer, size, overlap)


if __name__ == "__main__":
    unittest.main()

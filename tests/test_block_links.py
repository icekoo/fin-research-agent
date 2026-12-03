import copy
import json
from pathlib import Path
import unittest

from src.ingestion.block_links import link_page_blocks


def text(y, content="说明"):
    return {"doc_name": "report.pdf", "page": 1, "chunk_type": "text",
            "bbox": [10, y, 100, y+10], "content": content}


class BlockLinksTests(unittest.TestCase):
    def sample(self):
        return [{"pdf_page": 1, "body": [text(200), text(20)],
                 "tables": [{**text(50), "chunk_type": "table", "block_id": "p001_table_01"}]}]

    def test_interleaved_order_and_bidirectional_links(self):
        blocks = link_page_blocks(self.sample(), "doc-A")
        self.assertEqual([b["chunk_type"] for b in blocks], ["text", "table", "text"])
        self.assertEqual([b["order_index"] for b in blocks], [0, 1, 2])
        self.assertIsNone(blocks[0]["previous_block_id"])
        self.assertIsNone(blocks[-1]["next_block_id"])
        self.assertEqual(blocks[1]["previous_block_id"], blocks[0]["block_id"])
        self.assertEqual(blocks[1]["next_block_id"], blocks[2]["block_id"])

    def test_ids_stable_and_namespaced(self):
        pages = self.sample()
        first = [b["block_id"] for b in link_page_blocks(pages, "doc-A")]
        self.assertEqual(first, [b["block_id"] for b in link_page_blocks(pages, "doc-A")])
        other = [b["block_id"] for b in link_page_blocks(self.sample(), "doc-B")]
        self.assertFalse(set(first) & set(other))

    def test_page_boundaries_and_missing_pages_not_linked(self):
        pages = self.sample()
        pages.append({"pdf_page": 3, "body": [{**text(20), "page": 3}], "tables": []})
        blocks = link_page_blocks(pages, "doc-A")
        self.assertIsNone(blocks[2]["next_block_id"])
        self.assertIsNone(blocks[3]["previous_block_id"])
        self.assertEqual(blocks[3]["order_index"], 0)

    def test_real_output_references_resolve(self):
        out = Path(__file__).resolve().parents[1] / "output/pdf/byd_pages_9_12"
        blocks = json.loads((out / "blocks.json").read_text(encoding="utf-8"))
        lookup = {b["block_id"]: b for b in blocks}
        self.assertEqual(len(lookup), len(blocks))
        for block in blocks:
            self.assertTrue(block["doc_id"].startswith("sha256:"))
            self.assertEqual(len(block["bbox"]), 4)
            for direction, inverse, delta in [("next_block_id", "previous_block_id", 1),
                                               ("previous_block_id", "next_block_id", -1)]:
                if block[direction] is not None:
                    adjacent = lookup[block[direction]]
                    self.assertEqual(adjacent[inverse], block["block_id"])
                    self.assertEqual(adjacent["page"], block["page"])
                    self.assertEqual(adjacent["order_index"], block["order_index"]+delta)
        chunks = json.loads((out / "table_chunks.json").read_text(encoding="utf-8"))
        self.assertEqual(len({c["chunk_id"] for c in chunks}), len(chunks))
        for chunk in chunks:
            self.assertTrue(set(chunk["source_block_ids"]) <= lookup.keys())
            for row in chunk["rows"]:
                self.assertTrue(all(s["fragment_id"] in lookup for s in row["sources"]))

    def test_duplicate_page_rejected(self):
        pages = self.sample()
        with self.assertRaises(ValueError):
            link_page_blocks(pages + copy.deepcopy(pages), "doc-A")


if __name__ == "__main__":
    unittest.main()

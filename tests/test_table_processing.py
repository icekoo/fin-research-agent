import copy
import json
from pathlib import Path
import unittest

from src.ingestion.table_processing import bind_metadata, compact, join_tables, process_tables, table_chunks, repeated_header_count

ROOT = Path(__file__).resolve().parents[1]


class TableProcessingTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.pages = json.loads((ROOT / "output/pdf/byd_pages_9_12/parsed_pages.json").read_text(encoding="utf-8"))

    def run_sample(self, **kwargs):
        return process_tables(copy.deepcopy(self.pages), **kwargs)

    def test_unit_title_note_binding(self):
        tables, _, _ = self.run_sample()
        quarter = next(t for t in tables if t["table_id"] == "p011_table_02")
        self.assertEqual(quarter["unit"], "元")
        self.assertEqual(quarter["unit_source"]["page"], 11)
        self.assertIn("分季度", quarter["table_title"])
        annual = next(t for t in tables if t["table_id"] == "p011_table_01")
        self.assertIsNone(annual["unit"])  # row-level 元、元/股、% must not be flattened
        self.assertIn("调整后的股数", "".join(n["content"] for n in annual["footnotes"]))

    def test_cross_page_label_and_cell_provenance(self):
        tables, _, decisions = self.run_sample()
        self.assertEqual(len(tables), 8)
        self.assertEqual(sum(d["status"] == "merged_by_rule" for d in decisions), 2)
        quarter = next(t for t in tables if t["table_id"] == "p011_table_02")
        self.assertEqual(len(quarter["rows"]), 5)
        row = quarter["rows"][2]
        self.assertEqual(row["cells"][0], "归属于上市公司股东的净利润")
        self.assertEqual({s["page"] for s in row["cell_sources"][0]}, {11, 12})
        self.assertEqual({s["page"] for s in row["cell_sources"][1]}, {11})
        self.assertEqual(row["cells"][1], "9,154,985,000.00")

    def test_text_cell_continuation(self):
        tables, _, _ = self.run_sample()
        merged = next(t for t in tables if t["table_id"] == "p009_table_04")
        self.assertEqual(len(merged["rows"]), 3)
        self.assertIn("手机零配件、模具、塑胶制品", compact(merged["rows"][1]["cells"][1]))
        self.assertEqual(merged["source_pages"], [9, 10])

    def test_chunks_keep_all_data_rows_and_local_headers(self):
        tables, chunks, _ = self.run_sample(max_rows=2, max_chars=650)
        for table in tables:
            expected = [r["cells"] for r in table["rows"] if not r["is_header"]]
            own = [c for c in chunks if c["table_id"] == table["table_id"]]
            self.assertEqual([r["cells"] for c in own for r in c["rows"]], expected)
            self.assertTrue(all(len(c["rows"]) <= 2 for c in own))
            self.assertTrue(all(c["over_budget"] or c["length_chars"] <= 650 for c in own))
        stock = next(c for c in chunks if any("总资产" in (r["cells"][0] or "") for r in c["rows"]))
        self.assertEqual(stock["header"][1], "2025年末")
        quarter_chunks = [c for c in chunks if c["table_id"] == "p011_table_02"]
        self.assertEqual(len(quarter_chunks), 2)
        self.assertTrue(all(c["unit"] == "元" and c["header"][1] == "第一季度" for c in quarter_chunks))
        self.assertEqual(quarter_chunks[-1]["source_pages"], [12])
        self.assertEqual(quarter_chunks[-1]["header_sources"][0]["page"], 11)

    def test_oversized_single_row_not_truncated(self):
        tables, _, _ = self.run_sample()
        t = next(t for t in tables if t["table_id"] == "p009_table_04")
        chunks = table_chunks([t], max_rows=1, max_chars=80)
        self.assertTrue(any(c["over_budget"] for c in chunks))
        self.assertEqual([r["cells"] for c in chunks for r in c["rows"]], [r["cells"] for r in t["rows"]])

    def test_default_keeps_small_tables_whole(self):
        tables, chunks, _ = self.run_sample()
        self.assertEqual(len(tables), 8)
        self.assertEqual(len(chunks), 8)
        self.assertTrue(all(c["split_reason"] == "whole_table_fits" for c in chunks))
        annual = next(c for c in chunks if c["table_id"] == "p011_table_01")
        self.assertIn("2025年末", annual["content"])
        self.assertEqual(len(annual["header_sections"]), 2)
        self.assertEqual(len(annual["rows"]), 9)

    def test_default_splits_only_over_length_budget(self):
        tables, _, _ = self.run_sample()
        annual = next(t for t in tables if t["table_id"] == "p011_table_01")
        chunks = table_chunks([annual], max_chars=600)
        self.assertGreater(len(chunks), 1)
        self.assertEqual([r["cells"] for c in chunks for r in c["rows"]],
                         [r["cells"] for r in annual["rows"] if not r["is_header"]])
        self.assertTrue(all(c["over_budget"] or c["length_chars"] <= 600 for c in chunks))

    def test_blank_metric_header_labeled_without_shifting_data(self):
        tables, chunks, _ = self.run_sample()
        quarter = next(c for c in chunks if c["table_id"] == "p011_table_02")
        self.assertEqual(quarter["header"], ["项目", "第一季度", "第二季度", "第三季度", "第四季度"])
        self.assertEqual(quarter["raw_header"][0], "")
        self.assertIn("| 项目 | 第一季度 | 第二季度 | 第三季度 | 第四季度 |", quarter["content"])
        self.assertEqual(quarter["rows"][0]["cells"][1:],
                         ["170,360,448,000.00", "200,920,500,000.00", "194,984,598,000.00", "237,699,412,000.00"])
        self.assertEqual(next(t for t in tables if t["table_id"] == "p011_table_02")["rows"][0]["cells"][0], "")
        self.assertTrue(quarter["header_display_adjustments"])

    def test_internal_year_end_header_starts_new_display_table_not_new_chunk(self):
        tables, chunks, _ = self.run_sample()
        own = [c for c in chunks if c["table_id"] == "p011_table_01"]
        self.assertEqual(len(own), 1)
        chunk = own[0]
        self.assertEqual(len(chunk["display_sections"]), 2)
        self.assertEqual(chunk["display_sections"][1]["header"],
                         ["项目", "2025年末", "2024年末", "本年末比上年末增减", "2023年末"])
        self.assertEqual(chunk["display_sections"][1]["rows"][0][1], "883,729,883,000.00")
        self.assertIn("| 项目 | 2025年末 | 2024年末 | 本年末比上年末增减 | 2023年末 |\n| ---", chunk["content"])
        self.assertEqual(len(chunk["rows"]), 9)
        self.assertEqual(next(t for t in tables if t["table_id"] == "p011_table_01")["rows"][8]["cells"][0], "")

    def test_conflicting_unit_and_title_not_merged(self):
        for change in ("unit", "table_title"):
            pages = bind_metadata(copy.deepcopy(self.pages))
            pages[3]["tables"][0][change] = "万元" if change == "unit" else "一、新的业务表"
            tables, decisions = join_tables(pages)
            self.assertTrue(any(d["next_id"].endswith("p012_table_01") and d["status"] == "needs_review" for d in decisions))
            self.assertTrue(next(t for t in tables if t["table_id"] == "p012_table_01")["review_required"])

    def test_geometry_with_incompatible_cell_types_not_enough(self):
        pages = bind_metadata(copy.deepcopy(self.pages))
        pages[3]["tables"][0]["rows"] = [["另一个指标", "不相容文字", "文字", "文字", "文字"]]
        _, decisions = join_tables(pages)
        self.assertTrue(any(d["next_id"].endswith("p012_table_01") and d["status"] == "needs_review" for d in decisions))

    def test_gree_multi_page_continuation_preserves_rows_and_separate_tables(self):
        path = ROOT / 'data/parsed_md/7cc972f2d199e2ec3797cc5da479e8268afa59b77875770de3bcd3648242fb8c/parsed_pages.json'
        pages = [p for p in json.loads(path.read_text(encoding='utf-8')) if 25 <= p['pdf_page'] <= 29]
        tables, _, decisions = process_tables(pages)
        chain = next(t for t in tables if 27 in t['source_pages'])
        self.assertEqual(chain['source_pages'], [26, 27, 28])
        self.assertNotIn(25, chain['source_pages'])
        self.assertNotIn(29, chain['source_pages'])  # Printed p28 starts a new table.
        self.assertEqual(len(chain['fragment_ids']), 3)
        expected = [r for p in pages for t in p['tables'] if t['block_id'] in chain['fragment_ids'] for r in t['rows']]
        self.assertEqual([r['cells'] for r in chain['rows']], expected)
        self.assertTrue(chain['rows'][0]['is_header'])
        self.assertEqual({s['page'] for r in chain['rows'] for s in r['sources']}, {26, 27, 28})
        self.assertEqual(sum(d['status'] == 'merged_by_rule' for d in decisions), 3)

    def test_prose_break_blocks_continuation(self):
        pages = bind_metadata(copy.deepcopy(self.pages))
        pages[3]['body'].append({'bbox': [50, 0, 500, 10], 'content': '一、新的章节'})
        # Remove special split-label evidence, so only the new row rule is tested.
        pages[3]['tables'][0]['rows'][0] = ['下一指标', '1', '2', '3', '4']
        _, decisions = join_tables(pages)
        self.assertTrue(any(d['next_id'].endswith('p012_table_01') and d['status'] == 'separated_by_rule' for d in decisions))

    def test_new_title_blocks_even_repeated_header(self):
        pages = bind_metadata(copy.deepcopy(self.pages))
        a, b = pages[2]['tables'][-1], pages[3]['tables'][0]
        b['rows'][0] = list(a['rows'][0])
        pages[3]['body'].append({'bbox': [50, 0, 500, 10], 'content': '公司研发人员情况'})
        _, decisions = join_tables(pages)
        self.assertTrue(any(d['next_id'].endswith('p012_table_01') and d['status'] == 'separated_by_rule' for d in decisions))

    def test_gree_three_repeated_headers(self):
        path = ROOT / 'data/parsed_md/7cc972f2d199e2ec3797cc5da479e8268afa59b77875770de3bcd3648242fb8c/parsed_pages.json'
        tables, chunks, decisions = process_tables(json.loads(path.read_text(encoding='utf-8')))
        for suffix in ['p158_table_01', 'p201_table_01', 'p202_table_01']:
            event = next(d for d in decisions if d['next_id'].endswith(suffix))
            self.assertEqual(event['reason'], 'aligned_columns_and_repeated_header')
            self.assertEqual(event['status'], 'merged_by_rule')
        t = next(t for t in tables if t['table_id'] == 'p200_table_03')
        self.assertEqual(len(t['repeated_header_sources']), 2)
        self.assertTrue(all(r['is_header'] for r in t['rows'][:2]))
        expected = [r['cells'] for r in t['rows'] if not r['is_header']]
        own = [c for c in chunks if c['table_id'] == t['table_id']]
        self.assertEqual([r['cells'] for c in own for r in c['rows']], expected)
        self.assertIn('期末余额 / 账面余额', own[0]['header'])
        self.assertEqual(len(own[0]['original_header_rows']), 2)

    def test_numeric_data_is_not_repeated_header(self):
        self.assertEqual(repeated_header_count([{'cells': ['合计', '100']}], [['合计', '100']]), 0)
        self.assertEqual(repeated_header_count([{'cells': ['关联方', '期末余额']}], [[' 关联方\n', '期末余额']]), 1)

    def test_repeated_header_removed(self):
        pages = bind_metadata(copy.deepcopy(self.pages))
        a, b = pages[2]["tables"][-1], pages[3]["tables"][0]
        b["rows"][0] = list(a["rows"][0])
        tables, decisions = join_tables(pages)
        self.assertTrue(any(d.get("reason") == "aligned_columns_and_repeated_header" for d in decisions))
        t = next(t for t in tables if t["table_id"] == "p011_table_02")
        self.assertEqual(sum(r["is_header"] for r in t["rows"]), 1)


if __name__ == "__main__":
    unittest.main()

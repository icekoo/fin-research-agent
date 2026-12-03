"""Bookmark section routing and table-level unit inheritance."""
import copy
from pathlib import Path
import unittest
from unittest.mock import MagicMock

from src.ingestion.pdf_parser import build_bookmark_section_map
from src.ingestion.table_processing import bind_metadata, _unit_value


class _FakeDoc:
    def __init__(self, toc, page_count):
        self._toc = toc
        self._page_count = page_count

    def get_toc(self):
        return self._toc

    def __len__(self):
        return self._page_count


class BookmarkSectionMapTests(unittest.TestCase):
    def test_empty_toc_returns_unavailable(self):
        section_map, available = build_bookmark_section_map(_FakeDoc([], 10))
        self.assertFalse(available)
        self.assertEqual(section_map, {})

    def test_hierarchical_path_and_page_ranges(self):
        toc = [
            [1, "财务报告", 1],
            [2, "合并资产负债表", 5],
            [3, "流动资产", 5],
            [2, "合并利润表", 9],
        ]
        section_map, available = build_bookmark_section_map(_FakeDoc(toc, 12))
        self.assertTrue(available)
        self.assertEqual(section_map[1], "财务报告")
        self.assertEqual(section_map[4], "财务报告")
        self.assertEqual(section_map[5], "财务报告 > 合并资产负债表 > 流动资产")
        self.assertEqual(section_map[8], "财务报告 > 合并资产负债表 > 流动资产")
        self.assertEqual(section_map[9], "财务报告 > 合并利润表")
        self.assertEqual(section_map[12], "财务报告 > 合并利润表")

    def test_out_of_range_and_non_integer_pages_skipped(self):
        toc = [
            [1, "正常章节", 1],
            [1, "越界章节", 999],
            [1, "非法页", "abc"],
            [2, "子章节", 2],
        ]
        section_map, available = build_bookmark_section_map(_FakeDoc(toc, 3))
        self.assertTrue(available)
        self.assertEqual(section_map[1], "正常章节")
        self.assertEqual(section_map[2], "正常章节 > 子章节")
        self.assertEqual(section_map[3], "正常章节 > 子章节")

    def test_same_page_multiple_bookmarks_last_wins(self):
        toc = [
            [1, "一级", 1],
            [2, "二级A", 2],
            [2, "二级B", 2],
        ]
        section_map, _ = build_bookmark_section_map(_FakeDoc(toc, 3))
        # The later bookmark at the same page is deeper/more specific.
        self.assertEqual(section_map[2], "一级 > 二级B")


def _body_blocks(entries):
    """entries: list of (y0, y1, content)."""
    return [{"bbox": [0, y0, 500, y1], "content": content, "chunk_type": "text",
             "page": None, "doc_name": "t.pdf", "block_id": f"b{i}"}
            for i, (y0, y1, content) in enumerate(entries)]


def _table(bbox, rows=None):
    return {"block_id": "t", "bbox": bbox, "rows": rows or [["项目", "金额"]],
            "page": None, "doc_name": "t.pdf"}


class UnitInheritanceTests(unittest.TestCase):
    def test_unit_value_extraction(self):
        self.assertEqual(_unit_value({"content": "单位：千元"}), "千元")
        self.assertEqual(_unit_value({"content": "单位:万元"}), "万元")
        # Traditional reports keep '單位' in the raw text layer until export.
        self.assertEqual(_unit_value({"content": "單位：千元"}), "千元")
        self.assertEqual(_unit_value({"content": "單位:百萬元"}), "百萬元")
        self.assertIsNone(_unit_value({"content": "普通正文"}))

    def test_explicit_within_80pt_wins(self):
        pages = [{
            "pdf_page": 1, "height": 800, "bookmark_section": "一、财务报告",
            "body": _body_blocks([(100, 110, "单位：千元")]),
            "tables": [_table([0, 120, 500, 300])],
        }]
        bind_metadata(pages)
        self.assertEqual(pages[0]["tables"][0]["unit"], "千元")
        self.assertEqual(pages[0]["tables"][0]["unit_inheritance"], "explicit")

    def test_same_page_inherited_when_declaration_far_above(self):
        pages = [{
            "pdf_page": 1, "height": 800, "bookmark_section": "一、财务报告",
            "body": _body_blocks([(100, 110, "单位：万元")]),
            "tables": [_table([0, 400, 500, 500])],  # >80pt below declaration
        }]
        bind_metadata(pages)
        self.assertEqual(pages[0]["tables"][0]["unit"], "万元")
        self.assertEqual(pages[0]["tables"][0]["unit_inheritance"], "same_page_inherited")

    def test_same_section_cross_page_inherited(self):
        pages = [
            {"pdf_page": 1, "height": 800, "bookmark_section": "一、财务报告",
             "body": _body_blocks([(100, 110, "单位：千元")]),
             "tables": [_table([0, 120, 500, 300])]},
            {"pdf_page": 2, "height": 800, "bookmark_section": "一、财务报告",
             "body": _body_blocks([]),
             "tables": [_table([0, 120, 500, 300])]},
        ]
        bind_metadata(pages)
        self.assertEqual(pages[1]["tables"][0]["unit"], "千元")
        self.assertEqual(pages[1]["tables"][0]["unit_inheritance"], "same_section_inherited")

    def test_section_change_resets_carry(self):
        pages = [
            {"pdf_page": 1, "height": 800, "bookmark_section": "一、财务报告",
             "body": _body_blocks([(100, 110, "单位：千元")]),
             "tables": [_table([0, 120, 500, 300])]},
            {"pdf_page": 2, "height": 800, "bookmark_section": "二、管理层讨论",
             "body": _body_blocks([]),
             "tables": [_table([0, 120, 500, 300])]},
        ]
        bind_metadata(pages)
        self.assertIsNone(pages[1]["tables"][0]["unit"])

    def test_no_declaration_anywhere_yields_none(self):
        pages = [{
            "pdf_page": 1, "height": 800, "bookmark_section": "一、财务报告",
            "body": _body_blocks([(100, 110, "普通段落")]),
            "tables": [_table([0, 400, 500, 500])],
        }]
        bind_metadata(pages)
        self.assertIsNone(pages[0]["tables"][0]["unit"])
        self.assertIsNone(pages[0]["tables"][0]["unit_inheritance"])

    def test_unknown_section_never_inherits_across_pages(self):
        # Bookmark-less PDF: both pages have no section label at all. The
        # carried unit must not leak just because None == None.
        pages = [
            {"pdf_page": 1, "height": 800, "bookmark_section": None,
             "body": _body_blocks([(100, 110, "单位：千元")]),
             "tables": [_table([0, 120, 500, 300])]},
            {"pdf_page": 2, "height": 800, "bookmark_section": None,
             "body": _body_blocks([]),
             "tables": [_table([0, 120, 500, 300])]},
        ]
        bind_metadata(pages)
        self.assertEqual(pages[0]["tables"][0]["unit"], "千元")  # explicit on page 1
        self.assertIsNone(pages[1]["tables"][0]["unit"])
        self.assertIsNone(pages[1]["tables"][0]["unit_inheritance"])

    def test_blank_section_normalized_and_never_matches(self):
        # Empty / whitespace section labels must behave like unknown.
        pages = [
            {"pdf_page": 1, "height": 800, "bookmark_section": "   ",
             "body": _body_blocks([(100, 110, "单位：万元")]),
             "tables": [_table([0, 120, 500, 300])]},
            {"pdf_page": 2, "height": 800, "bookmark_section": "",
             "body": _body_blocks([]),
             "tables": [_table([0, 120, 500, 300])]},
        ]
        bind_metadata(pages)
        self.assertIsNone(pages[1]["tables"][0]["unit"])

    def test_fallback_section_path_enables_cross_page_inheritance(self):
        # No bookmark, but ingestion resolved the same section_path from
        # headings on both pages: inheritance is allowed.
        pages = [
            {"pdf_page": 1, "height": 800, "bookmark_section": None,
             "section_path": "第八节 财务报告 > 合并资产负债表",
             "body": _body_blocks([(100, 110, "单位：千元")]),
             "tables": [_table([0, 120, 500, 300])]},
            {"pdf_page": 2, "height": 800, "bookmark_section": None,
             "section_path": "第八节 财务报告 > 合并资产负债表",
             "body": _body_blocks([]),
             "tables": [_table([0, 120, 500, 300])]},
        ]
        bind_metadata(pages)
        self.assertEqual(pages[1]["tables"][0]["unit"], "千元")
        self.assertEqual(pages[1]["tables"][0]["unit_inheritance"], "same_section_inherited")

    def test_fallback_section_path_change_resets(self):
        # Resolved section changes across pages (still bookmark-less): reset.
        pages = [
            {"pdf_page": 1, "height": 800, "bookmark_section": None,
             "section_path": "第八节 财务报告",
             "body": _body_blocks([(100, 110, "单位：千元")]),
             "tables": [_table([0, 120, 500, 300])]},
            {"pdf_page": 2, "height": 800, "bookmark_section": None,
             "section_path": "第九节 备查文件",
             "body": _body_blocks([]),
             "tables": [_table([0, 120, 500, 300])]},
        ]
        bind_metadata(pages)
        self.assertIsNone(pages[1]["tables"][0]["unit"])

    def test_page_section_prefers_section_path_over_bookmark(self):
        # The resolved section_path (which may be the heading fallback) is the
        # authority; a stale bookmark label must not win.
        pages = [
            {"pdf_page": 1, "height": 800, "bookmark_section": "旧书签",
             "section_path": "解析后章节",
             "body": _body_blocks([(100, 110, "单位：元")]),
             "tables": [_table([0, 120, 500, 300])]},
            {"pdf_page": 2, "height": 800, "bookmark_section": "旧书签",
             "section_path": "解析后章节",
             "body": _body_blocks([]),
             "tables": [_table([0, 120, 500, 300])]},
        ]
        bind_metadata(pages)
        self.assertEqual(pages[1]["tables"][0]["unit"], "元")


if __name__ == "__main__":
    unittest.main()

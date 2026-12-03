import unittest
from pathlib import Path
import pymupdf
from src.ingestion.review_rules import missing_table_evidence

ROOT=Path(__file__).resolve().parents[1]
BASE=ROOT/'data/raw_pdfs/appliance/filings/格力电器'


class ReviewRuleTests(unittest.TestCase):
    def test_confirmed_numeric_prose_is_not_missing_table(self):
        for filename,pages in [('格力电器：2025年年度报告.pdf',[10]),
                               ('格力电器：2026年半年度报告.pdf',[9,10,32,178])]:
            with pymupdf.open(BASE/filename) as doc:
                for n in pages:
                    with self.subTest(file=filename,page=n):
                        self.assertEqual(missing_table_evidence(doc[n-1],[]),[])

    def test_known_missed_table_has_alignment_evidence(self):
        with pymupdf.open(BASE/'格力电器：2025年年度报告.pdf') as doc:
            self.assertTrue(missing_table_evidence(doc[207],[]))

    def test_known_tables_are_excluded(self):
        with pymupdf.open(BASE/'格力电器：2025年年度报告.pdf') as doc:
            self.assertEqual(missing_table_evidence(doc[207],[{'bbox':[0,0,600,850]}]),[])

    def test_two_rows_are_insufficient(self):
        with pymupdf.open() as doc:
            page=doc.new_page()
            for y in [100,120]:
                page.insert_text((100,y),'100.00')
                page.insert_text((250,y),'200.00')
            self.assertEqual(missing_table_evidence(page,[]),[])


if __name__=='__main__':
    unittest.main()

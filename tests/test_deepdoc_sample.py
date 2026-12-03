import json
from pathlib import Path
import unittest
import pymupdf
from src.ingestion.deepdoc_visual import assemble_native_table, normalize_column_segments, refine_numeric_columns
import re

ROOT=Path(__file__).resolve().parents[1]


class DeepDocSampleTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        detection=json.loads((ROOT/'output/pdf/midea_deepdoc_page_11/detections.json').read_text(encoding='utf8'))
        cls.doc=pymupdf.open(detection['pdf'])
        cls.table=assemble_native_table(cls.doc[10],detection['tables'][0])

    @classmethod
    def tearDownClass(cls):cls.doc.close()

    def test_six_columns_ten_metrics_and_fifty_numbers(self):
        t=self.table
        self.assertEqual(len(t['header']),6)
        self.assertEqual(len(t['rows']),10)
        self.assertEqual(t['native_numeric_token_count'],50)
        self.assertTrue(t['numeric_coverage_passed'])
        self.assertTrue(t['native_text_coverage_passed'])

    def test_native_traditional_labels_units_and_years(self):
        t=self.table
        for header,year in zip(t['header'][1:],range(2025,2020,-1)):
            self.assertIn(str(year)+'年',header)
            self.assertIn('人民幣百萬元',header)
        self.assertEqual(t['rows'][1][0],'營業成本')
        self.assertEqual(t['rows'][1][1],'(338,462)')
        self.assertEqual(t['rows'][0][1:3],['458,502','409,084'])
        self.assertEqual(sum(v.startswith('(') for r in t['rows'] for v in r[1:]),25)

    def test_every_cell_keeps_word_source_and_corpus_not_auto_enabled(self):
        t=self.table
        self.assertFalse(t['automatic_ingestion_ready'])
        self.assertEqual(t['unassigned_words'],[])
        self.assertTrue(all(cell for row in t['cell_word_sources'] for cell in row))

    def test_complementary_predictions_merge_and_parent_header_is_inherited(self):
        path=ROOT/'output/pdf/midea_deepdoc_page_132/detections.json'
        data=json.loads(path.read_text(encoding='utf8'))
        with pymupdf.open(data['pdf']) as doc:
            table=assemble_native_table(doc[131],data['tables'][0])
        self.assertTrue(table['numeric_coverage_passed'])
        self.assertTrue(table['native_text_coverage_passed'])
        self.assertEqual(len(table['raw_visual_columns']),6)
        self.assertEqual(len(table['header']),5)
        self.assertEqual(len(table['column_merge_events']),1)
        self.assertEqual(table['header'][2:4],['每股價格 / 最高 / （人民幣元╱股）',
                                             '每股價格 / 最低 / （人民幣元╱股）'])
        self.assertEqual(table['rows'][0],['2025年6月','13,460,016','73.49','71.20','972,714,970'])
        self.assertEqual(table['rows'][-1],['總計','135,012,663','','','9,999,994,748'])
        self.assertEqual(table['native_numeric_token_count'],30)
        self.assertEqual(table['structural_warnings'],[])
        self.assertFalse(table['automatic_ingestion_ready'])

    def test_distinct_empty_column_is_not_deleted(self):
        cols=[{'bbox':[0,0,20,30]}, {'bbox':[30,35,50,100]}]
        words=[[33,40,48,50,'100'],[33,60,48,70,'200']]
        normalized,events=normalize_column_segments(cols,words,40,[0,0,50,100],re.compile(r'\d+'))
        self.assertEqual(len(normalized),2)
        self.assertEqual(events,[])

    def test_overlapping_columns_with_both_data_support_are_not_merged(self):
        cols=[{'bbox':[0,0,20,100]}, {'bbox':[2,0,22,100]}]
        words=[[5,40,15,50,'100'],[5,60,15,70,'200']]
        normalized,events=normalize_column_segments(cols,words,40,[0,0,22,100],re.compile(r'\d+'))
        self.assertEqual(len(normalized),2)
        self.assertEqual(events,[])

    def test_native_alignment_restores_metric_and_two_year_columns(self):
        path=ROOT/'tests/fixtures/midea_native_column_cases.json'
        data=json.loads(path.read_text(encoding='utf8'))
        with pymupdf.open(ROOT/'data/raw_pdfs/appliance/filings/美的集团/美的集团：2025年度报告.pdf') as doc:
            for page,metric,values in [(88,'非流動資產總額',['192,129','215,288']),
                (90,'銀行及手頭現金',['67,487','52,852']),
                (91,'資產總額（人民幣百萬元）',['608,792','604,352']),
                (92,'已訂約但未撥備的物業、廠房及設備採購',['3,913','4,595'])]:
                event=next(e for e in data if e['page']==page)
                table=assemble_native_table(doc[page-1],event['detection'])
                with self.subTest(page=page):
                    self.assertEqual(len(table['header']),3)
                    self.assertEqual(table['rows'][0],[metric]+values)
                    self.assertTrue(table['numeric_coverage_passed'])
                    self.assertTrue(table['native_text_coverage_passed'])
                    self.assertEqual(table['structural_warnings'],[])
                    self.assertTrue(table['column_refinement_events'])

    def test_empty_column_with_its_own_header_is_not_removed(self):
        columns=[{'bbox':[i*20,0,(i+1)*20,200]} for i in range(4)]
        lines=[{'y':y,'words':[[2,y,12,y+5,'项目'],[45,y,55,y+5,'100'],[65,y,75,y+5,'200']]} for y in [100,120]]
        words=[w for line in lines for w in line['words']]+[[25,5,35,15,'未披露期间']]
        cols,events=refine_numeric_columns(columns,lines,words,100,[0,0,80,200],re.compile(r'\d+'))
        self.assertEqual(len(cols),4)
        self.assertEqual(events,[])


if __name__=='__main__':unittest.main()

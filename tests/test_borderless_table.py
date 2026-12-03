import json
from pathlib import Path
import unittest
from unittest.mock import patch

import pymupdf
from src.ingestion.borderless_table import reconstruct_borderless,reconstruction_issues,compact,build_headers
from src.ingestion.deepdoc_visual import assemble_native_table
from src.ingestion.hybrid_pdf import apply_visual_fallback,acceptance_issues,native_record
from src.ingestion.pdf_parser import parse_pdf
from src.ingestion.table_structure import analyze_table
from src.ingestion.block_links import link_page_blocks
from src.ingestion.table_processing import process_tables

ROOT=Path(__file__).resolve().parents[1]


class BorderlessTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.cases=json.loads((ROOT/'tests/fixtures/byd_borderless_cases.json').read_text(encoding='utf8'))
        cls.tables={}
        for c in cls.cases:
            with pymupdf.open(ROOT/'data/raw_pdfs'/c['source_file']) as doc:
                cls.tables[c['name']]=reconstruct_borderless(doc[c['page']-1],c['detection'])

    def test_balance_sheet_columns_labels_and_totals(self):
        for name,cash,total in [('710d_p123',['1','75,424,747','102,738,734'],['883,729,883','783,355,855']),
                               ('9a50_p65',['1','58,737,867','75,424,747'],['941,278,424','883,729,883'])]:
            t=self.tables[name]
            self.assertEqual(len(t['header']),4)
            self.assertEqual(next(r[1:] for r in t['rows'] if compact(r[0])=='货币资金'),cash)
            self.assertEqual(t['rows'][-1][-2:],total)
            self.assertIn('流动资产',[compact(r[0]) for r in t['rows']])
            self.assertFalse(any('后附财务报表' in r[0] for r in t['rows']))

    def test_profit_statement_and_wrapped_metric_are_not_separate_records(self):
        t=self.tables['710d_p126']
        self.assertEqual(t['rows'][0][1:],['45','803,964,958','777,102,455'])
        self.assertTrue(any('以摊余成本计量的金融资产终止确认损失' in compact(r[0]) for r in t['rows']))
        self.assertFalse(any(compact(r[0])=='失' for r in t['rows']))

    def test_equity_header_scope_does_not_swallow_minority_column(self):
        t=self.tables['710d_p128'];h=t['header_structure']['header_paths']
        self.assertEqual(len(h),12)
        self.assertTrue(all(p[0]=='归属于母公司股东权益' for p in h[1:10]))
        self.assertEqual(h[10],['少数股东','权益'])
        self.assertEqual(h[11],['股东权益','合计'])
        self.assertEqual(t['rows'][-1][-3:],['246,274,606','12,264,579','258,539,185'])

    def test_group_headings_survive_without_becoming_numeric_rows(self):
        t=self.tables['9a50_p76']
        groups=[compact(r[0]) for role,r in zip(t['row_roles'],t['rows']) if role=='group_heading']
        self.assertEqual(groups,['二、本期增减变动金额','(二)股东投入和减少资本','(三)利润分配'])
        self.assertEqual(t['header'][1],'股本')
        self.assertEqual(t['header'][5],'其他综合 / 收益')

    def test_two_period_headers_cover_two_leaves_each_after_export(self):
        t=self.tables['9a50_p133'];record=native_record(t,133,'sample.pdf',1)
        s=analyze_table(record)
        self.assertEqual(s['header_paths'][1:3],[['2026年6月30日(未经审计)','抵销金额'],['2026年6月30日(未经审计)','抵销后余额']])
        self.assertEqual(s['cells'][0][1]['colspan'],2)
        self.assertEqual(s['cells'][0][2]['state'],'merged_covered')
        self.assertEqual(s['cells'][0][3]['colspan'],2)
        self.assertEqual(record['header_row_count'],2)

    def test_controlled_multilevel_headers_keep_true_blanks_and_wrapped_labels(self):
        # Controlled geometry, not a claim that visual inference recovered it.
        t=self.tables['gree_multilevel'];s=analyze_table(native_record(t,209,'sample.pdf',1))
        self.assertEqual(s['header_paths'][1],['期初余额','账面余额','金额'])
        self.assertEqual(s['header_paths'][3],['期初余额','坏账准备','金额'])
        row=next(r for r in t['rows'] if compact(r[0])=='无风险组合')
        self.assertEqual(row,['无风险组合','1,637,123,945.88','32.19','','','1,637,123,945.88'])
        self.assertEqual(len(t['rows']),5)
        self.assertIn('应收账款',compact(t['rows'][0][0]))

    def test_all_original_words_are_covered_and_new_results_pass_shared_checks(self):
        for name,t in self.tables.items():
            with self.subTest(name=name):
                self.assertEqual(reconstruction_issues(t),[])
                self.assertEqual(acceptance_issues(t),[])
                self.assertTrue(t['numeric_coverage_passed'])
                self.assertTrue(t['native_text_coverage_passed'])

    def test_uncertain_text_between_two_records_is_not_silently_attached(self):
        words=[]
        def add(y,label,a=None,b=None):
            words.append([2,y,42,y+8,label])
            if a is not None:words.append([100,y,120,y+8,a])
            if b is not None:words.append([200,y,220,y+8,b])
        add(5,'项目','本期','上期');add(25,'Alpha','100','200')
        add(37,'待确认续行');add(49,'Bravo','300','400')
        class Page:
            def get_text(self,*args,**kwargs):return words
        detection={'bbox':[0,0,240,65],'components':[
            {'type':'table column header','bbox':[0,0,240,18]},
            {'type':'table row','bbox':[0,20,240,60]},
            *[{'type':'table column','bbox':[a,0,b,65]} for a,b in [(0,80),(80,160),(160,240)]]]}
        t=reconstruct_borderless(Page(),detection)
        self.assertIn('ambiguous_text_continuation',reconstruction_issues(t))
        self.assertIn('待确认续行',[r[0] for r in t['rows']])
        self.assertEqual(next(r for r in t['rows'] if r[0]=='Alpha')[1:],['100','200'])

    def test_hybrid_integration_keeps_header_paths_and_group_roles_in_chunks(self):
        cases=[c for c in self.cases if c['name'].startswith('710d_')]
        path=ROOT/'data/raw_pdfs'/cases[0]['source_file'];pages,ds,_=parse_pdf(path,[c['page'] for c in cases])
        predictions={c['page']:c['detection'] for c in cases}
        with patch('src.ingestion.hybrid_pdf.DeepDocVisual') as engine:
            engine.return_value.detect_page.side_effect=lambda p:[predictions[p.number+1]]
            result=apply_visual_fallback(path,pages,ds,'cached sample detections')
        self.assertEqual(result['accepted_tables'],3)
        self.assertFalse(any(d['kind']=='visual_candidate_needs_review' for d in ds))
        link_page_blocks(pages,'test:borderless')
        logical,chunks,_=process_tables(pages)
        self.assertTrue(chunks)
        self.assertTrue(any(r['row_role']=='group_heading' for t in logical for r in t['rows']))
        self.assertTrue(any(len(p)>1 for t in logical for f in t['structure_fragments'] for p in f['header_paths']))


if __name__=='__main__':unittest.main()

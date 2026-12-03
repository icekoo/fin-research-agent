import copy
import hashlib
import json
from pathlib import Path
import unittest
import pymupdf
from src.ingestion.deepdoc_visual import assemble_native_table
from src.ingestion.joint_table_candidates import NativeTextView,recover_joint_candidates
from src.ingestion.borderless_table import compact
from src.ingestion.hybrid_pdf import acceptance_issues,native_record
from src.ingestion.table_structure import analyze_table

ROOT=Path(__file__).resolve().parents[1]
SOURCE=ROOT/'data/raw_pdfs/auto/filings/比亚迪/新能源车_比亚迪_2025年_年度报告.PDF'


class JointTableTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        assert hashlib.sha256(SOURCE.read_bytes()).hexdigest()=='710d8b2e08e37ba521f1c4071d2c3e2369d3cadabc21a45073215d9f72138b0b'
        cls.doc=pymupdf.open(SOURCE)
        cls.cases=json.loads((ROOT/'tests/fixtures/byd_joint_cases.json').read_text(encoding='utf8'))
        cls.tables={c['page']:assemble_native_table(cls.doc[c['page']-1],c['detection']) for c in cls.cases}

    @classmethod
    def tearDownClass(cls):cls.doc.close()

    def test_all_three_pass_and_keep_four_columns(self):
        for n,t in self.tables.items():
            with self.subTest(page=n):
                self.assertEqual(acceptance_issues(t),[])
                self.assertEqual(len(t['header']),4)
                self.assertEqual(t['joint_candidate_validation']['decision'],'unique_valid_cell_mapping')
                self.assertNotIn('报告全文',''.join(t['header']))

    def test_124_dates_amounts_and_group_rows(self):
        t=self.tables[124]
        self.assertEqual([compact(v) for v in t['header']],['负债','附注七','2025年12月31日','2024年12月31日'])
        self.assertEqual(next(r for r in t['rows'] if compact(r[0])=='短期借款'),['短期借款','24','38,484,710','12,103,272'])
        self.assertEqual([compact(r[0]) for role,r in zip(t['row_roles'],t['rows']) if role=='group_heading'],['流动负债','非流动负债'])
        blank=next(r for r in t['rows'] if compact(r[0])=='衍生金融负债')
        self.assertEqual(blank[1],'')
        s=analyze_table(native_record(t,124,SOURCE.name,1))
        ri=next(i for i,r in enumerate(t['rows'],1) if compact(r[0])=='衍生金融负债')
        self.assertEqual(s['cells'][ri][1]['state'],'empty')

    def test_127_sparse_note_is_supported_by_header_not_merged_with_amount(self):
        t=self.tables[127]
        row=next(r for r in t['rows'] if '归属于少数股东' in compact(r[0]))
        self.assertEqual(row[1:],['42','(18,075)','6,445'])
        self.assertEqual(compact(t['header'][-1]),'2024年（经重述）')
        attempts=t['joint_candidate_validation']['attempts']
        self.assertIn('multiple_numbers_in_one_data_cell',attempts[0]['issues'])
        self.assertEqual(attempts[-1]['issues'],[])
        self.assertIn('其中：',[compact(r[0]) for role,r in zip(t['row_roles'],t['rows']) if role=='group_heading'])

    def test_131_indented_labels_and_dash_are_not_new_columns(self):
        t=self.tables[131]
        row=next(r for r in t['rows'] if compact(r[0])=='其中：子公司吸收少数股东投资收到的现金')
        self.assertEqual(row[1:],['','147,245','98,000'])
        row=next(r for r in t['rows'] if compact(r[0])=='收到的其他与筹资活动有关的现金')
        self.assertEqual(row[1:],['','-','105,558'])
        self.assertTrue(any(compact(r[0])=='支付给其他权益所有者利息' and r[-2]=='546,796' for r in t['rows']))

    def test_missing_period_evidence_does_not_force_four_columns(self):
        c=copy.deepcopy(self.cases[0]);d=c['detection'];pg=self.doc[c['page']-1]
        class WithoutPeriod:
            def get_text(self,*args,**kwargs):
                return [w for w in pg.get_text(*args,**kwargs) if w[4] not in {'2025','2024'}]
        with self.assertRaisesRegex(ValueError,'No supported period header'):
            recover_joint_candidates(NativeTextView(WithoutPeriod(),d['excluded_text_regions']),d)

    def test_every_adapter_sees_the_same_confirmed_margin_exclusions(self):
        c=self.cases[1];d=c['detection'];page=self.doc[c['page']-1]
        view=NativeTextView(page,d['excluded_text_regions'])
        self.assertLess(len(view.get_text('words')),len(page.get_text('words')))
        self.assertFalse(any('报告全文' in w[4] for w in view.get_text('words')))

    def test_unpredicted_parent_band_is_not_silently_discarded(self):
        c=self.cases[0];d=c['detection'];page=self.doc[c['page']-1]
        clean=NativeTextView(page,d['excluded_text_regions'])
        class ExtraParent:
            def get_text(self,*args,**kwargs):
                return clean.get_text(*args,**kwargs)+[[100,65,220,74,'尚未解释的父表头']]
        with self.assertRaisesRegex(ValueError,'possible parent band'):
            recover_joint_candidates(ExtraParent(),d)

    def test_numbered_whole_table_caption_does_not_block_137(self):
        c=json.loads((ROOT/'tests/fixtures/byd_joint_137_case.json').read_text(encoding='utf8'))
        t=assemble_native_table(self.doc[136],c['detection'])
        self.assertEqual(acceptance_issues(t),[])
        self.assertEqual([compact(v) for v in t['header']],['项目','2025年','2024年'])
        self.assertEqual(t['table_context'][0]['text'],'8、公司现金流量表')
        self.assertEqual(t['table_context'][0]['role'],'whole_table_caption')
        self.assertTrue(t['table_context'][0]['source_words'])
        record=native_record(t,137,SOURCE.name,1)
        self.assertEqual(record['table_context'],t['table_context'])
        self.assertEqual(t['joint_candidate_validation']['attempts'][0]['name'],'model_columns')
        self.assertTrue(t['joint_candidate_validation']['attempts'][0]['issues'])


if __name__=='__main__':unittest.main()

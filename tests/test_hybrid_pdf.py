import copy
import json
from pathlib import Path
import unittest
from unittest.mock import patch
import pymupdf
from src.ingestion.pdf_parser import parse_pdf
from src.ingestion.hybrid_pdf import apply_visual_fallback, acceptance_issues, rule_table_complete
from src.ingestion.deepdoc_visual import REVISION
from src.ingestion.block_links import link_page_blocks
from src.ingestion.table_processing import process_tables

ROOT=Path(__file__).resolve().parents[1]
PDF=ROOT/'data/raw_pdfs/appliance/filings/美的集团/美的集团：2025年度报告.pdf'


class HybridTests(unittest.TestCase):
    def test_rule_cells_keep_text_tables_but_detect_wrong_columns(self):
        table={'bbox':[0,0,100,20], 'rows':[['A','B']],
               'row_cell_bboxes':[[[0,0,50,20],[50,0,100,20]]]}
        lines=[{'chars':[{'c':'A','bbox':[10,5,20,15]},
                         {'c':'B','bbox':[60,5,70,15]}]}]
        with patch('src.ingestion.hybrid_pdf.page_lines',return_value=lines):
            self.assertTrue(rule_table_complete(None,table))
            table['rows']=[['B','A']]
            self.assertFalse(rule_table_complete(None,table))
            table['rows']=[['A','']]
            self.assertFalse(rule_table_complete(None,table))

    def test_complete_rule_target_never_initializes_visual_model(self):
        pages,diagnostics,_=parse_pdf(PDF,[11])
        pages[0]['tables']=[{'bbox':[0,0,1000,1000],'rows':[['a','b']]}]
        with patch('src.ingestion.hybrid_pdf.rule_table_complete',return_value=True), \
             patch('src.ingestion.hybrid_pdf.DeepDocVisual') as engine:
            report=apply_visual_fallback(PDF,pages,diagnostics,'unused')
        self.assertEqual(report['attempted_pages'],0)
        engine.assert_not_called()

    def test_real_single_column_failure_becomes_complete_native_table(self):
        pages,diagnostics,_=parse_pdf(PDF,[11])
        report=apply_visual_fallback(PDF,pages,diagnostics,ROOT/'data/models/deepdoc'/REVISION)
        self.assertEqual(report['accepted_tables'],1)
        self.assertEqual(len(pages[0]['tables']),1)
        table=pages[0]['tables'][0]
        self.assertEqual(table['table_strategy'],'deepdoc_visual_native_text')
        self.assertEqual(len(table['rows'][0]),6)
        self.assertEqual(table['rows'][1][1],'458,502')
        self.assertFalse(any('458,502' in b['content'] for b in pages[0]['body']))
        self.assertFalse(any(d['kind']=='rejected_degenerate_table' for d in diagnostics))
        link_page_blocks(pages,'test:hybrid')
        _,chunks,_=process_tables(pages)
        self.assertTrue(all(c['header'][1].startswith('2025年') for c in chunks))
        self.assertTrue(all(c['parsing_provenance'][0]['strategy']=='deepdoc_visual_native_text' for c in chunks))

    def test_failed_candidate_does_not_remove_rule_or_body_evidence(self):
        pages,diagnostics,_=parse_pdf(PDF,[11])
        before=copy.deepcopy(pages)
        prediction=json.loads((ROOT/'output/pdf/midea_deepdoc_page_11/detections.json').read_text(encoding='utf8'))['tables']
        with patch('src.ingestion.hybrid_pdf.DeepDocVisual') as engine:
            engine.return_value.detect_page.return_value=prediction
            with patch('src.ingestion.hybrid_pdf.assemble_native_table',side_effect=ValueError('uncertain structure')):
                report=apply_visual_fallback(PDF,pages,diagnostics,'unused')
        self.assertEqual(report['accepted_tables'],0)
        self.assertEqual(pages,before)
        self.assertTrue(any(d['kind']=='rejected_degenerate_table' for d in diagnostics))
        self.assertTrue(any(d['kind']=='visual_candidate_needs_review' for d in diagnostics))


if __name__=='__main__':unittest.main()

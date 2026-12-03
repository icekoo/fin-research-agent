import unittest
from pathlib import Path
from src.ingestion.pdf_parser import parse_pdf
from src.ingestion.block_links import link_page_blocks
from src.ingestion.table_processing import process_tables

ROOT = Path(__file__).resolve().parents[1]
PDF = ROOT / 'data/raw_pdfs/appliance/filings/格力电器/格力电器：2025年年度报告.pdf'


class HorizontalRecoveryTests(unittest.TestCase):
    def test_quarter_continuation_allows_blank_numeric_rows(self):
        pages,_,_=parse_pdf(ROOT/'data/raw_pdfs/appliance/filings/格力电器/格力电器：2026年三季度报告.pdf',[5,6])
        link_page_blocks(pages,'test:quarter-empty')
        tables,_,decisions=process_tables(pages)
        self.assertTrue(any(d['status']=='merged_by_rule' for d in decisions))
        target=next(t for t in tables if t['source_pages']==[5,6])
        row=next(r for r in target['rows'] if r['cells'][0]=='应付债券')
        self.assertEqual(row['cells'][1:],['',''])

    def test_half_year_top_fragment_restores_columns_before_filter(self):
        path=ROOT/'data/raw_pdfs/appliance/filings/格力电器/格力电器：2026年半年度报告.pdf'
        pages,diagnostics,_=parse_pdf(path,[141,142])
        self.assertEqual(pages[1]['tables'][0]['rows'],[['项目','期末余额','期初余额'],['合计','','']])
        self.assertFalse(any(d['kind']=='rejected_degenerate_table' and d['page']==142 for d in diagnostics))
        link_page_blocks(pages,'test:half-empty')
        tables,_,_=process_tables(pages)
        target=next(t for t in tables if t['source_pages']==[141,142])
        self.assertEqual(target['rows'][-1]['cells'],['合计','',''])
        self.assertEqual(target['rows'][-1]['sources'][0]['page'],142)

    def test_top_single_row_without_prose_joins_previous_table(self):
        pages,diagnostics,_=parse_pdf(PDF,[24,25])
        single=pages[1]['tables'][0]
        self.assertTrue(single['single_row_continuation'])
        self.assertEqual(single['rows'][0][0],'外销-主营业务')
        self.assertFalse(any(d['kind']=='rejected_degenerate_table' and d['page']==25 for d in diagnostics))
        link_page_blocks(pages,'test:single-row')
        tables,_,_=process_tables(pages)
        merged=next(t for t in tables if t['source_pages']==[24,25])
        self.assertEqual(merged['rows'][-1]['cells'],single['rows'][0])
        self.assertEqual(merged['rows'][-1]['sources'][0]['page'],25)

    def test_bottom_single_row_is_retained_only_as_header_fragment(self):
        pages,_,_=parse_pdf(PDF,[205])
        self.assertTrue(pages[0]['tables'][0]['header_fragment'])
        self.assertFalse(pages[0]['tables'][0]['single_row_continuation'])
        link_page_blocks(pages,'test:pending-header')
        _,chunks,_=process_tables(pages)
        self.assertEqual(chunks,[])  # No fabricated data without the next page.

    def test_text_tables_restore_outer_columns(self):
        pages,diagnostics,_=parse_pdf(PDF,[129,139])
        tax=next(t for t in pages[0]['tables'] if t['bbox'][1]>660)
        self.assertEqual(tax['rows'][0],['编号','纳税主体名称','起始时间'])
        self.assertEqual(tax['rows'][1][1],'珠海明睿达供应链科技有限公司')
        basis=next(t for t in pages[1]['tables'] if 560<t['bbox'][1]<570)
        self.assertEqual(len(basis['rows']),3)
        self.assertEqual(len(basis['rows'][0]),3)
        self.assertEqual(basis['rows'][1][0],'原材料')
        self.assertIn('存货成本与可变现净值孰低',basis['rows'][1])
        self.assertFalse(any(d['kind']=='rejected_degenerate_table' for d in diagnostics))

    def test_non_balance_header_links_to_next_page(self):
        pages,_,_=parse_pdf(PDF,[205,206])
        link_page_blocks(pages,'test:profit-header')
        tables,chunks,decisions=process_tables(pages)
        table=next(t for t in tables if t['source_pages']==[205,206])
        self.assertEqual(len(table['rows'][0]['cells']),8)
        self.assertTrue(any(d['reason']=='aligned_columns_and_header_fragment' for d in decisions))
        own=[c for c in chunks if c['table_id']==table['table_id']]
        self.assertTrue(own)
        self.assertTrue(any('利润总额' in c['header'] for c in own))
        self.assertTrue(any(s['page']==205 for c in own for s in c['header_sources']))

    def test_missing_columns_recovered_without_promoting_header_fragment(self):
        pages, diagnostics, _ = parse_pdf(PDF, [208])
        self.assertEqual(len(pages[0]['tables']), 2)
        table = pages[0]['tables'][0]
        self.assertEqual(table['rows'][0], ['账龄', '期末余额', '期初余额'])
        self.assertEqual(len(table['rows']), 8)
        self.assertEqual(table['rows'][-1], ['合计', '3,917,930,894.88', '4,827,772,360.37'])
        self.assertFalse(any('3,917,930,894.88' in b['content'] for b in pages[0]['body']))
        rejected = [d for d in diagnostics if d['kind'] == 'rejected_degenerate_table']
        self.assertEqual(len(rejected), 0)
        self.assertTrue(pages[0]['tables'][1]['header_fragment'])
        link_page_blocks(pages, 'test:recovery')
        _, chunks, _ = process_tables(pages)
        self.assertEqual(chunks[0]['header'], ['账龄', '期末余额', '期初余额'])

    def test_page_bottom_header_connects_to_next_page_with_finer_columns(self):
        pages, _, _ = parse_pdf(PDF, [208,209])
        link_page_blocks(pages,'test:recovery')
        tables,chunks,decisions=process_tables(pages)
        self.assertTrue(any(d['reason']=='aligned_columns_and_header_fragment' for d in decisions))
        table=next(t for t in tables if t['source_pages']==[208,209])
        own=[c for c in chunks if c['table_id']==table['table_id']]
        self.assertEqual(own[0]['header'][3],'期末余额 / 坏账准备 / 金额')
        self.assertTrue(any(s['page']==208 for s in own[0]['header_sources']))
        self.assertTrue(any('3,917,930,894.88' in r['cells'] for c in own for r in c['rows']))
        self.assertEqual(len(own[0]['header']),6)

    def test_prose_page_not_promoted_to_table(self):
        _, diagnostics, _ = parse_pdf(PDF, [10])
        self.assertFalse(any(d['kind'] == 'recovered_horizontal_table' for d in diagnostics))

    def test_three_level_opening_balance_header_and_real_empty_cells(self):
        pages,_,_=parse_pdf(PDF,[209])
        raw=next(t for t in pages[0]['tables'] if any('5,081,100,869.49' in r for r in t['rows']))
        expected_data=[list(r) for r in raw['rows'][3:]]
        link_page_blocks(pages,'test:opening-balance')
        tables,chunks,_=process_tables(pages)
        logical=next(t for t in tables if any('5,081,100,869.49' in r['cells'] for r in t['rows']))
        own=[c for c in chunks if c['table_id']==logical['table_id']]
        self.assertEqual(own[0]['header'], ['类别','期初余额 / 账面余额 / 金额',
            '期初余额 / 账面余额 / 比例（%）','期初余额 / 坏账准备 / 金额',
            '期初余额 / 坏账准备 / 信用损失率（%）','期初余额 / 账面价值'])
        data=[r['cells'] for c in own for r in c['rows']]
        self.assertEqual(data,expected_data)
        self.assertEqual(len(data),5)
        self.assertEqual(data[0][5],'')
        self.assertEqual(data[3][3:5],['',''])
        self.assertIn('32.19 | 〔原文空白〕 | 〔原文空白〕 | 1,637,123,945.88', own[0]['display_content'])
        self.assertNotIn('〔原文空白〕', own[0]['content'])
        structure=logical['structure_fragments'][0]
        self.assertEqual(structure['cells'][0][2]['state'],'merged_covered')
        self.assertEqual(structure['cells'][3][5]['state'],'empty')
        self.assertIn('colspan="5"',structure['html'])
        self.assertIn('rowspan="3"',structure['html'])


if __name__ == '__main__':
    unittest.main()

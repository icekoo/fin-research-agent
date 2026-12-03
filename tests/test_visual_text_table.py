"""Controlled geometry: test assembly independently of model accuracy."""
from types import SimpleNamespace
import unittest

from src.ingestion.visual_text_table import recover_visual_grid,text_table_evidence
from src.ingestion.hybrid_pdf import native_record,acceptance_issues
from src.ingestion.borderless_table import build_headers,lines_from_words
from src.ingestion.table_structure import analyze_table
from src.ingestion.table_processing import process_tables
from test_borderless_continuation import sample_pages,prefix


class Page:
    rect=SimpleNamespace(width=300,height=400)
    def __init__(self,words):self.words=words
    def get_text(self,*args,**kwargs):return self.words


def word(x,y,value,width=50):return [x,y,x+width,y+8,value]


def case(header=True):
    ws=[word(5,40,'项目'),word(105,40,'职责'),word(205,40,'说明')] if header else []
    ws += [word(5,60,'采购'),word(105,60,'审核'),word(205,60,'流程'),
           word(205,72,'续行'),word(5,90,'销售'),word(105,90,'执行'),word(205,90,'检查')]
    cs=[{'type':'table column','bbox':[x,35,x+100,105]} for x in (0,100,200)]
    cs += [{'type':'table row','bbox':[0,55,300,83]}, {'type':'table row','bbox':[0,85,300,105]}]
    if header:cs.append({'type':'table column header','bbox':[0,35,300,52]})
    return Page(ws),{'bbox':[0,35,300,105],'components':cs}


class VisualTextRecoveryTests(unittest.TestCase):
    def test_text_without_numbers_and_wrapped_cell_keep_two_records(self):
        p,d=case();t=recover_visual_grid(p,d)
        self.assertEqual(acceptance_issues(t),[])
        self.assertEqual(t['column_kinds'],['text']*3)
        self.assertEqual(len(t['rows']),2)
        self.assertEqual(t['rows'][0],['采购','审核','流程\n续行'])
        self.assertTrue(t['native_text_coverage_passed'])

    def test_same_grid_handles_mixed_text_and_numbers(self):
        p,d=case();p.words[4][4]='100';p.words[8][4]='200'
        p.words[5][4]='2026年流程';t=recover_visual_grid(p,d)
        self.assertEqual(acceptance_issues(t),[])
        self.assertEqual(t['column_kinds'],['text','numeric','text'])

    def test_two_amounts_inside_one_cell_are_rejected(self):
        p,d=case();p.words[4][4]='100';p.words.append(word(160,60,'200',25))
        t=recover_visual_grid(p,d)
        self.assertIn('multiple_numbers_in_one_data_cell',acceptance_issues(t))

    def test_missing_row_predictions_keep_uncertain_single_column_line(self):
        p,d=case();d['components']=[c for c in d['components'] if c['type']!='table row']
        t=recover_visual_grid(p,d)
        self.assertIn('ambiguous_text_record_boundary',acceptance_issues(t))
        self.assertTrue(any('续行' in r for r in t['rows']))

    def test_headerless_fragment_does_not_consume_first_record_as_header(self):
        p,d=case(False);t=recover_visual_grid(p,d);record=native_record(t,1,'sample.pdf',1)
        self.assertFalse(record['has_header']);self.assertEqual(record['header_row_count'],0)
        self.assertEqual(record['rows'][0][0],'采购')
        pages=[{'pdf_page':1,'width':300,'height':400,'tables':[record],'body':[]}]
        logical,chunks,events=process_tables(pages)
        self.assertTrue(logical[0]['header_context_pending'])
        self.assertIn('standalone_headerless_visual_fragment',[e['reason'] for e in events])
        self.assertIn('采购',chunks[0]['content'])

    def test_header_like_data_label_stays_data_when_header_is_absent(self):
        p,d=case(False);p.words[0][4]='项目'
        record=native_record(recover_visual_grid(p,d),1,'sample.pdf',1)
        logical,chunks,_=process_tables([{'pdf_page':1,'width':300,'height':400,'tables':[record],'body':[]}])
        self.assertFalse(logical[0]['rows'][0]['is_header'])
        self.assertTrue(chunks[0]['header_is_synthetic'])
        self.assertEqual(chunks[0]['rows'][0]['cells'][0],'项目')

    def test_merged_body_owner_and_true_blank_are_different(self):
        p,d=case();p.words=[w for w in p.words if w[4] not in {'销售','检查'}]
        d['components'].append({'type':'table spanning cell','bbox':[0,55,100,105]})
        t=recover_visual_grid(p,d);record=native_record(t,1,'sample.pdf',1)
        s=analyze_table(record)
        self.assertEqual(s['cells'][1][0]['rowspan'],2)
        self.assertEqual(s['cells'][2][0]['state'],'merged_covered')
        self.assertEqual(s['cells'][2][2]['state'],'empty')
        self.assertIsNone(t['rows'][1][0]);self.assertEqual(t['rows'][1][2],'')

    def test_wrapped_label_and_real_parent_span_are_distinct(self):
        ws=[word(5,10,'项目'),word(140,10,'余额',25),
            word(105,24,'金额'),word(205,24,'信用损失率'),word(205,36,'（%）')]
        cs=[{'type':'table spanning cell','bbox':[100,5,300,22]}]
        h=build_headers(lines_from_words(ws),[0,100,200,300],cs,merge_wrapped=True)
        self.assertEqual(h['warnings'],[])
        self.assertEqual(h['header_paths'][1],['余额','金额'])
        self.assertEqual(h['header_paths'][2],['余额','信用损失率（%）'])
        self.assertTrue(any(c['colspan']==2 for c in h['cells']))

    def test_proposal_does_not_require_digits_but_excludes_existing_tables(self):
        ws=[w for y in (60,85,110) for w in [word(5,y,'职责'),word(170,y,'说明')]]
        p=Page(ws);proposals=text_table_evidence(p,[])
        self.assertEqual(len(proposals),1)
        self.assertEqual(text_table_evidence(p,[{'bbox':[0,35,300,130]}]),[])
        self.assertEqual(text_table_evidence(Page([word(5,y,'普通段落') for y in (60,85,110)]),[]),[])

    def test_gross_overlapping_visual_columns_are_not_accepted(self):
        p,d=case();d['components'][1]['bbox']=[10,35,200,105]
        with self.assertRaisesRegex(ValueError,'Overlapping visual columns'):recover_visual_grid(p,d)

    def test_dense_shifted_headers_use_monotonic_column_assignment(self):
        ws=[word(5,10,'项目',20),word(165,10,'金额',15),word(192,10,'比例',14)]
        h=build_headers(lines_from_words(ws),[0,100,200,300],[],merge_wrapped=True)
        self.assertEqual(h['header_paths'],[['项目'],['金额'],['比例']])

    def test_inherited_columns_remain_an_explicit_recovery_hint(self):
        p,d=case(False);d['components']=[c for c in d['components'] if c['type']!='table column']
        with self.assertRaisesRegex(ValueError,'Insufficient visual column'):recover_visual_grid(p,d)
        d['continuation_context']={'column_boundaries':[0,100,200,300]}
        t=recover_visual_grid(p,d)
        self.assertTrue(t['column_refinement_events'][0]['inherited_columns'])
        self.assertEqual(t['header_status'],'absent')

    def test_projected_group_heading_does_not_become_a_record(self):
        p,d=case();p.words += [word(5,110,'二、销售阶段')]
        d['bbox'][3]=125
        d['components'] += [{'type':'table row','bbox':[0,106,300,125]},
                            {'type':'table projected row header','bbox':[0,106,300,125]}]
        t=recover_visual_grid(p,d)
        self.assertEqual(acceptance_issues(t),[])
        self.assertEqual(t['row_roles'][-1],'group_heading')
        self.assertEqual(t['body_spans'][-1]['colspan'],3)

    def test_repeated_internal_header_is_preserved_without_duplicate_data(self):
        p,d=case();p.words += [word(5,110,'项目'),word(105,110,'职责'),word(205,110,'说明')]
        d['bbox'][3]=125;d['components'].append({'type':'table row','bbox':[0,106,300,125]})
        t=recover_visual_grid(p,d)
        self.assertEqual(t['row_roles'][-1],'repeated_header')
        record=native_record(t,1,'sample.pdf',1)
        _,chunks,_=process_tables([{'pdf_page':1,'width':300,'height':400,'tables':[record],'body':[]}])
        self.assertEqual(len(chunks[0]['rows']),2)
        self.assertEqual(len(chunks[0]['header_sections']),2)


class RecordContinuationTests(unittest.TestCase):
    def test_record_split_preserves_both_cell_sources(self):
        pages=sample_pages();a,b=[p['tables'][0] for p in pages]
        a['rows'][-1]=['采购','负责采购','流程（']
        b['rows'][1]=['采购','负责采购','本期）']
        tables,_,events=process_tables(pages)
        self.assertEqual(len(tables),1);self.assertEqual(len(tables[0]['rows']),2)
        row=tables[0]['rows'][-1]
        self.assertEqual(row['cells'],['采购','负责采购','流程（\n本期）'])
        self.assertEqual({s['page'] for s in row['cell_sources'][2]},{1,2})
        self.assertEqual(row['cell_structure'][2]['raw_text'],row['cells'][2])
        self.assertEqual(events[0]['context_policy']['mode'],'split_record')

    def test_new_numbers_are_not_concatenated_during_record_merge(self):
        pages=sample_pages();a,b=[p['tables'][0] for p in pages]
        a['rows'][-1]=['采购','100','流程（'];b['rows'][1]=['采购','200','本期）']
        tables,_,_=process_tables(pages)
        self.assertEqual([r['cells'][1] for r in tables[0]['rows'][1:]],['100','200'])

    def test_outside_cell_prefix_is_consumed_only_after_confirmed_join(self):
        pages=sample_pages();pages[0]['tables'][0]['rows'][-1][-1]='流程（'
        block=prefix(pages,'本期）',410,490)
        tables,_,_=process_tables(pages)
        self.assertEqual(len(tables),1)
        self.assertEqual(tables[0]['rows'][1]['cells'][-1],'流程（\n本期）')
        self.assertEqual(block['consumed_by_table'],tables[0]['table_id'])
        self.assertIn(block,pages[1]['body'])
        self.assertIn('p2_prefix',tables[0]['fragment_ids'])

    def test_different_header_starts_a_new_table(self):
        pages=sample_pages();pages[1]['tables'][0]['rows'][0]=['项目','金额','比例']
        tables,_,events=process_tables(pages)
        self.assertEqual(len(tables),2)
        self.assertEqual(events[0]['reason'],'different_header_structure')

    def test_headerless_confirmed_continuation_uses_prior_header(self):
        pages=sample_pages();b=pages[1]['tables'][0]
        b['rows']=b['rows'][1:];b['row_bboxes']=b['row_bboxes'][1:]
        b['row_cell_bboxes']=b['row_cell_bboxes'][1:];b['row_roles']=['data']
        b['header_row_count']=0;b['requires_header_context']=True
        prefix(pages,'续表')
        tables,chunks,_=process_tables(pages)
        self.assertEqual(len(tables),1);self.assertFalse(tables[0]['header_context_pending'])
        self.assertEqual(tables[0]['rows'][-1]['cells'][0],'销售')

    def test_wrapped_repeat_header_does_not_drop_a_data_record(self):
        pages=sample_pages();a,b=[p['tables'][0] for p in pages]
        # Same canonical labels, different physical line count on page two.
        b['rows']=[['项目','职','说'],['','责','明'],b['rows'][-1]]
        b['header_row_count']=2;b['row_roles']=['header','header','data']
        b['row_bboxes']=[[50,60,550,80],[50,80,550,100],[50,100,550,260]]
        b['row_cell_bboxes']=[[[50,y,200,z],[200,y,400,z],[400,y,550,z]] for y,z in [(60,80),(80,100),(100,260)]]
        tables,_,events=process_tables(pages)
        self.assertEqual(len(tables),1)
        self.assertEqual([r['cells'][0] for r in tables[0]['rows']],['项目','采购','销售'])
        self.assertEqual(len(tables[0]['repeated_header_sources']),2)


if __name__=='__main__':unittest.main()

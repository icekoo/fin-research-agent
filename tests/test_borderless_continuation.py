import copy
import unittest

from src.ingestion.table_processing import process_tables
from src.ingestion.table_continuation import is_borderless


def sample_pages(style='borderless'):
    def table(page,top,bottom,rows):
        width=len(rows[0]);step=(bottom-top)/len(rows);xs=[50,200,400,550]
        bands=[[50,top+i*step,550,top+(i+1)*step] for i in range(len(rows))]
        return {'block_id':f'p{page}_table','doc_name':'sample.pdf','page':page,'chunk_type':'table',
                'bbox':[50,top,550,bottom],'rows':rows,'column_boundaries':xs,
                'row_bboxes':bands,'row_cell_bboxes':[[[xs[c],r[1],xs[c+1],r[3]] for c in range(width)] for r in bands],
                'border_style':style,'header_row_count':1,'table_strategy':'test_geometry',
                'row_roles':['header']+['data']*(len(rows)-1)}
    header=['项目','职责','说明']
    a=table(1,600,790,[header,['采购','负责采购','流程说明']])
    b=table(2,60,260,[list(header),['销售','负责销售','流程说明']])
    return [{'pdf_page':1,'width':600,'height':800,'tables':[a],
             'body':[{'block_id':'p1_title','page':1,'bbox':[50,555,550,570],'content':'1、职责分工表'}]},
            {'pdf_page':2,'width':600,'height':800,'tables':[b],'body':[]}]


def prefix(pages,value,x0=50,x1=550):
    block={'block_id':'p2_prefix','page':2,'bbox':[x0,15,x1,35],'content':value}
    pages[1]['body'].append(block)
    return block


class BorderlessContinuationTests(unittest.TestCase):
    def test_grid_tables_keep_the_existing_prose_break(self):
        pages=sample_pages('grid');prefix(pages,'二、执行阶段')
        tables,_,events=process_tables(pages)
        self.assertEqual(len(tables),2)
        self.assertEqual(events[0]['reason'],'intervening_body_or_new_title')
        self.assertNotIn('context_policy',events[0])

    def test_unknown_border_style_does_not_enable_relaxed_policy(self):
        pages=sample_pages()
        for p in pages:
            p['tables'][0].pop('border_style')
            p['tables'][0]['table_strategy']='validated_horizontal_rules'
        self.assertFalse(is_borderless(pages[0]['tables'][0]))
        prefix(pages,'未确认的表前文字')
        tables,_,events=process_tables(pages)
        self.assertEqual(len(tables),2)
        self.assertEqual(events[0]['status'],'separated_by_rule')

    def test_known_group_heading_can_precede_a_borderless_continuation(self):
        pages=sample_pages();a=pages[0]['tables'][0]
        a['rows'][-1]=['二、执行阶段','',''];a['row_roles'][-1]='group_heading'
        block=prefix(pages,'二、执行阶段')
        tables,_,events=process_tables(pages)
        self.assertEqual(len(tables),1)
        self.assertEqual(events[0]['status'],'merged_by_rule')
        self.assertEqual(events[0]['context_policy']['text_roles'][0]['role'],'group_heading')
        self.assertEqual(tables[0]['intervening_text_associations'][0]['block_id'],'p2_prefix')
        self.assertIn(block,pages[1]['body'])  # Association does not rewrite text.

    def test_ambiguous_numbered_text_is_reviewed_instead_of_forced_separation(self):
        pages=sample_pages();prefix(pages,'二、执行阶段')
        tables,_,events=process_tables(pages)
        self.assertEqual(len(tables),2)
        self.assertEqual(events[0]['status'],'needs_review')
        self.assertEqual(events[0]['context_policy']['text_roles'][0]['role'],'possible_group_or_title')
        self.assertEqual(tables[1]['possible_continuation_of'],tables[0]['table_id'])
        self.assertTrue(all(t['review_required'] for t in tables))

    def test_unknown_prose_is_preserved_as_a_reviewable_relationship(self):
        pages=sample_pages();prefix(pages,'下列事项需要进一步说明。')
        tables,_,events=process_tables(pages)
        self.assertEqual(len(tables),2)
        self.assertEqual(events[0]['reason'],'unresolved_intervening_text_role')
        self.assertEqual(events[0]['context_policy']['text_roles'][0]['bbox'],[50,15,550,35])

    def test_explicit_new_caption_starts_a_new_table(self):
        pages=sample_pages();prefix(pages,'2、风险清单')
        tables,_,events=process_tables(pages)
        self.assertEqual(len(tables),2)
        self.assertEqual(events[0]['status'],'separated_by_rule')
        self.assertEqual(events[0]['reason'],'distinct_table_title')

    def test_repeat_header_text_outside_table_does_not_break_it(self):
        pages=sample_pages();prefix(pages,'项目 职责 说明')
        tables,_,events=process_tables(pages)
        self.assertEqual(len(tables),1)
        self.assertEqual(events[0]['context_policy']['text_roles'][0]['role'],'repeated_header')
        self.assertEqual([r['cells'][0] for r in tables[0]['rows']],['项目','采购','销售'])

    def test_text_only_rows_continue_with_matching_caption_without_numeric_evidence(self):
        pages=sample_pages();b=pages[1]['tables'][0]
        b['rows']=[['销售','负责销售','流程说明']];b['header_row_count']=0;b['row_roles']=['data']
        b['row_bboxes']=[[50,60,550,260]];b['row_cell_bboxes']=[[[50,60,200,260],[200,60,400,260],[400,60,550,260]]]
        prefix(pages,'职责分工表（续）')
        tables,_,events=process_tables(pages)
        self.assertEqual(len(tables),1)
        self.assertEqual(events[0]['reason'],'borderless_explicit_continuation_with_compatible_columns')
        self.assertEqual(tables[0]['rows'][-1]['cells'],['销售','负责销售','流程说明'])

    def test_conflicting_units_are_not_joined(self):
        pages=sample_pages();pages[0]['body'].append({'block_id':'u1','page':1,'bbox':[50,575,550,585],'content':'单位：元'})
        prefix(pages,'单位：万元')
        tables,_,events=process_tables(pages)
        self.assertEqual(len(tables),2)
        self.assertEqual(events[0]['reason'],'conflicting_units')

    def test_small_column_shift_is_only_tolerated_by_borderless_policy(self):
        for style,expected in [('borderless',1),('grid',2)]:
            pages=sample_pages(style);b=pages[1]['tables'][0]
            b['bbox'][0]+=5;b['bbox'][2]+=5;b['column_boundaries']=[x+5 for x in b['column_boundaries']]
            tables,_,_=process_tables(pages)
            self.assertEqual(len(tables),expected)

    def test_three_page_chain_keeps_one_logical_table_and_page_sources(self):
        pages=sample_pages();third=copy.deepcopy(pages[1]);third['pdf_page']=3
        t=third['tables'][0];t['block_id']='p3_table';t['page']=3;t['rows'][1]=['研发','负责研发','流程说明']
        # The middle fragment needs to reach the bottom before considering p3.
        pages[1]['tables'][0]['bbox'][3]=790
        third['body']=[{'block_id':'p3_marker','page':3,'bbox':[50,15,550,35],'content':'续表'}]
        pages.append(third)
        tables,_,events=process_tables(pages)
        self.assertEqual(len(tables),1)
        self.assertEqual(tables[0]['source_pages'],[1,2,3])
        self.assertEqual(sum(e['status']=='merged_by_rule' for e in events),2)
        self.assertEqual([r['cells'][0] for r in tables[0]['rows']],['项目','采购','销售','研发'])


if __name__=='__main__':unittest.main()

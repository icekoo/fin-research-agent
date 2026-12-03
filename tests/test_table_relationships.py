import json
from pathlib import Path
import unittest
import re
import pymupdf
from src.ingestion.deepdoc_visual import assemble_native_table
from src.ingestion.hybrid_pdf import acceptance_issues, native_record
from src.ingestion.table_structure import analyze_table
from src.ingestion.table_relationships import assemble_shareholder_records

ROOT=Path(__file__).resolve().parents[1]


class ShareholderRelationshipTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        fixtures=json.loads((ROOT/'tests/fixtures/midea_shareholder_cases.json').read_text(encoding='utf8'))
        with pymupdf.open(ROOT/'data/raw_pdfs/appliance/filings/美的集团/美的集团：2025年度报告.pdf') as doc:
            cls.tables={f['page']:assemble_native_table(doc[f['page']-1],f['detection']) for f in fixtures}

    def test_170_suffixes_and_positions_stay_with_their_own_record(self):
        t=self.tables[170];g=t['record_relationships']
        self.assertTrue(t['native_text_coverage_passed'])
        self.assertTrue(t['numeric_coverage_passed'])
        self.assertEqual(len(t['rows']),5)
        self.assertEqual(len(g['record_groups']),5)
        self.assertEqual(t['rows'][0][1],'執行董事、董事長\n兼總裁')
        self.assertIn('配偶權益',t['rows'][3][2])
        self.assertNotIn('配偶權益',t['rows'][2][2])
        self.assertIn('代表董事',t['rows'][4][1])
        self.assertTrue(all('（好倉）' in row[4] for row in t['rows']))
        self.assertEqual(acceptance_issues(t),[])

    def test_168_identity_groups_cross_records_but_not_companies(self):
        t=self.tables[168];g=t['record_relationships']
        self.assertTrue(t['native_text_coverage_passed'])
        self.assertTrue(t['numeric_coverage_passed'])
        self.assertEqual(len(t['rows']),11)
        self.assertEqual(len(g['record_groups']),8)
        self.assertEqual(g['record_groups'][1]['record_indices'],[1,2])
        self.assertEqual(g['record_groups'][2]['record_indices'],[3,4])
        self.assertEqual(g['record_groups'][3]['record_indices'],[5,6])
        self.assertEqual(t['rows'][2][0],'')
        self.assertIn('(International) Limited)',t['rows'][1][0])
        self.assertNotIn('Hong Kong Securities',t['rows'][1][0])
        self.assertIn('Hong Kong Securities Limited)',t['rows'][3][0])
        self.assertIn('Ltd.)(3)',g['record_groups'][6]['identity_text'])
        self.assertIn('（淡倉）',t['rows'][2][3])
        self.assertIn('record_relationships_uncertain',acceptance_issues(t)) # Missing continued headings.

    def test_167_blank_names_remain_proposals_not_forward_filled(self):
        t=self.tables[167];g=t['record_relationships']
        self.assertTrue(t['native_text_coverage_passed'])
        self.assertEqual([p['record_index'] for p in g['pending_group_links']],[2,4])
        self.assertIsNone(g['record_group_refs'][2])
        self.assertIsNone(g['record_group_refs'][4])
        self.assertEqual(t['rows'][2][0],'')
        self.assertEqual(t['rows'][4][0],'')
        self.assertTrue(all('（好倉）' in row[3] for row in t['rows']))
        self.assertIn('record_relationships_uncertain',acceptance_issues(t))

    def test_confirmed_group_is_a_merged_identity_not_a_true_blank(self):
        table=native_record(self.tables[168],168,'sample.pdf',1)
        structure=analyze_table(table)
        self.assertEqual(structure['cells'][2][0]['rowspan'],2)
        self.assertEqual(structure['cells'][3][0]['state'],'merged_covered')
        self.assertEqual(table['record_group_refs'][2],table['record_group_refs'][3])
        self.assertNotEqual(table['record_group_refs'][3],table['record_group_refs'][4])

    def synthetic_records(self,extra):
        columns=[{'bbox':[i*100,0,(i+1)*100,200]} for i in range(6)]
        headers=['股東姓名','權益性質','股份類別','股份數量','股份百分比','總額百分比']
        anchors=[]
        for y,name in [(100,'甲股東'),(140,'乙股東')]:
            values=[name,'實益擁有人','H股','100','10%','5%']
            anchors.append({'y':y,'words':[[i*100+5,y-2,i*100+45,y+2,value] for i,value in enumerate(values)]})
        lines=[anchors[0],{'y':125,'words':[extra]},anchors[1]]
        return assemble_shareholder_records(anchors,lines,columns,headers,[],re.compile(r'\d+%?'))

    def test_new_chinese_identity_between_anchors_is_not_appended_to_previous(self):
        word=[5,123,45,127,'新的股東']
        result=self.synthetic_records(word)
        self.assertIn(word,result['unassigned_words'])
        self.assertEqual(result['rows'][0][0],'甲股東')
        self.assertEqual(result['rows'][1][0],'乙股東')
        self.assertTrue(any(w['kind']=='ambiguous_cell_continuation' for w in result['relationship_warnings']))

    def test_unanchored_number_is_not_attached_to_previous_record(self):
        word=[405,123,445,127,'20%']
        result=self.synthetic_records(word)
        self.assertIn(word,result['unassigned_words'])
        self.assertEqual(result['rows'][0][4],'10%')


if __name__=='__main__':unittest.main()

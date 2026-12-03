import hashlib
import json
from pathlib import Path
import unittest

from src.ingestion.ragflow_table_backend import html_grid,official_record
from src.ingestion.table_structure import analyze_table

ROOT=Path(__file__).resolve().parents[1]


class OfficialTableTests(unittest.TestCase):
    def test_chinese_empty_and_spans_keep_distinct_meanings(self):
        markup='<table><tr><th rowspan="2">类别</th><th colspan="2">期初余额</th></tr><tr><th>金额</th><th>比例</th></tr><tr><td>无风险组合</td><td>12.30</td><td></td></tr></table>'
        rows,spans,depth=html_grid(markup)
        self.assertEqual(rows,[['类别','期初余额',None],[None,'金额','比例'],['无风险组合','12.30','']])
        self.assertEqual(depth,2)
        table=official_record({'rows':rows,'spans':spans,'header_row_count':depth,
                               'bbox':[0,0,300,90],'html':markup,'issues':[],
                               'native_boxes':[]},1,'test.pdf',1)
        structure=analyze_table(table)
        self.assertEqual(structure['cells'][1][0]['state'],'merged_covered')
        self.assertEqual(structure['cells'][2][2]['state'],'empty')
        self.assertEqual(structure['header_paths'][2],['期初余额','比例'])

    def test_escaped_native_text_is_not_interpreted_as_markup(self):
        rows,_,_=html_grid('<table><tr><td>收益&lt;0 &amp; 风险</td><td>1</td></tr></table>')
        self.assertEqual(rows[0][0],'收益<0 & 风险')

    def test_invalid_spans_rejected(self):
        with self.assertRaises(ValueError):html_grid('<table><tr><td colspan="999999">x</td></tr></table>')

    def test_vendored_originals_match_fixed_commit_manifest(self):
        folder=ROOT/'third_party/ragflow_v022'
        manifest=json.loads((folder/'UPSTREAM.json').read_text(encoding='utf8'))
        self.assertEqual(manifest['commit'],'a36a0fe71c58993d629016b3f3eab224e25be306')
        for name,digest in manifest['files'].items():
            self.assertEqual(hashlib.sha256((folder/name).read_bytes()).hexdigest(),digest)


if __name__=='__main__':unittest.main()

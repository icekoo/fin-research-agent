"""Inspect real DeepDoc visual detections on one PDF page (no corpus changes)."""
import argparse
import hashlib
import json
import html
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
import pymupdf
from src.ingestion.deepdoc_visual import DeepDocVisual,REVISION,assemble_native_table
from src.ingestion.table_processing import md


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--pdf',type=Path,required=True)
    ap.add_argument('--page',type=int,required=True)
    ap.add_argument('--out',type=Path,required=True)
    args=ap.parse_args();args.out.mkdir(parents=True,exist_ok=True)
    models=ROOT/'data/models/deepdoc'/REVISION
    engine=DeepDocVisual(models)
    with pymupdf.open(args.pdf) as doc:
        page=doc[args.page-1];tables=engine.detect_page(page)
        assembled=[assemble_native_table(page,t) for t in tables]
        (args.out/'tables.json').write_text(json.dumps(assembled,ensure_ascii=False,indent=2),encoding='utf8')
        (args.out/'table.md').write_text('\n\n'.join('公共表头：'+''.join(w[4] for w in t['shared_header_words'])+'\n\n'+md([t['header']]+t['rows']) for t in assembled),encoding='utf8')
        parts=['<!doctype html><meta charset="utf-8"><title>DeepDoc视觉结构样本</title>',
               '<style>body{font:15px sans-serif;margin:24px}table{border-collapse:collapse}th,td{border:1px solid #aaa;padding:8px}th{background:#eee}td{text-align:right}td:first-child{text-align:left}</style>',
               f'<h1>PDF第{args.page}页：视觉结构＋原生文字</h1><p>实验输出，未覆盖正式语料分块。</p>']
        for t in assembled:
            parts.append('<p>'+html.escape(''.join(w[4] for w in t['shared_header_words']))+'</p><table><tr>')
            parts.extend('<th>'+html.escape(h)+'</th>' for h in t['header'])
            parts.append('</tr>')
            for row in t['rows']:
                parts.append('<tr>'+''.join('<td>'+html.escape(c)+'</td>' for c in row)+'</tr>')
            parts.append('</table>')
        (args.out/'table.html').write_text('\n'.join(parts),encoding='utf8')
        print([(t['bbox'],{label:sum(x['type']==label for x in t['components']) for label in ['table row','table column','table column header','table spanning cell']}) for t in tables])
        colors={'table row':(0,.6,0),'table column':(0,.2,1),'table column header':(1,.5,0),'table spanning cell':(1,0,0)}
        for table in tables:
            for item in table['components']:
                if item['type'] in colors:page.draw_rect(pymupdf.Rect(item['bbox']),color=colors[item['type']],width=.6)
        page.get_pixmap(matrix=pymupdf.Matrix(1.5,1.5)).save(str(args.out/'detections.png'))
    result={'pdf':str(args.pdf.resolve()),'pdf_sha256':hashlib.sha256(args.pdf.read_bytes()).hexdigest(),
            'page':args.page,'model_repository':'InfiniFlow/deepdoc','model_revision':REVISION,
            'models':{p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in models.glob('*.onnx')},
            'tables':tables,'sample_checks':[{'columns':len(t['header']),'data_rows':len(t['rows']),
                'native_numeric_token_count':t['native_numeric_token_count'],
                'numeric_coverage_passed':t['numeric_coverage_passed'],'unassigned_words':t['unassigned_words']}
                for t in assembled]}
    for check,t in zip(result['sample_checks'],assembled):
        check['native_text_coverage_passed']=t['native_text_coverage_passed']
        check['structural_warnings']=t['structural_warnings']
    (args.out/'detections.json').write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf8')


if __name__=='__main__':main()

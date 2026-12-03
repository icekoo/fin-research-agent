"""Real native text-table checks, isolated from official corpus outputs."""
import hashlib
import html
import json
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
import pymupdf
from src.ingestion.deepdoc_visual import DeepDocVisual,REVISION,assemble_native_table
from src.ingestion.visual_text_table import text_table_evidence
from src.ingestion.hybrid_pdf import acceptance_issues,native_record
from src.ingestion.table_structure import analyze_table


def main():
    doc_id='710d8b2e08e37ba521f1c4071d2c3e2369d3cadabc21a45073215d9f72138b0b'
    path=ROOT/'data/raw_pdfs/auto/filings/比亚迪/新能源车_比亚迪_2025年_年度报告.PDF'
    assert hashlib.sha256(path.read_bytes()).hexdigest()==doc_id
    cached=json.loads((ROOT/'data/parsed_md'/doc_id/'visual_fallback.json').read_text(encoding='utf8'))
    out=ROOT/'output/pdf/visual_text_structure_validation';out.mkdir(parents=True,exist_ok=True)
    results=[];engine=None
    sections=['<!doctype html><meta charset="utf-8"><title>纯文字表验证</title>',
              '<style>body{font:14px sans-serif;margin:24px}table{border-collapse:collapse}td,th{border:1px solid #888;padding:5px;vertical-align:top}th{background:#eee}pre{white-space:pre-wrap}</style>',
              '<h1>真实纯文字表样本验证</h1><p>文字来自原 PDF；结构来自固定 DeepDoc 模型及项目适配层。此报告不修改正式分块和复核表，也不代表全库准确率。</p>']
    with pymupdf.open(path) as doc:
        for n in (140,141):
            page=doc[n-1]
            detections=[e['detection'] for e in cached['events'] if e.get('page')==n and e.get('detection')]
            provenance='cached_fixed_model_prediction'
            if not detections:
                engine=engine or DeepDocVisual(ROOT/'data/models/deepdoc'/REVISION)
                detections=engine.detect_page(page)
                provenance='live_fixed_model_prediction'
                for p in text_table_evidence(page,[]):
                    if not detections:detections.append(engine.detect_region(page,p['bbox']))
            page.get_pixmap(matrix=pymupdf.Matrix(1,1)).save(out/f'byd_p{n}_source.png')
            for i,d in enumerate(detections):
                result={'pdf_page':n,'detection':d,'provenance':provenance}
                try:
                    t=assemble_native_table(page,d);issues=acceptance_issues(t)
                    s=analyze_table(native_record(t,n,path.name,i+1))
                    result.update(table=t,issues=issues,structure=s)
                    if n==141:
                        assert len(t['rows'])==10,(len(t['rows']),t['rows'])
                        assert t['rows'][0]==['重要的外购在研项目','单项占研发投入总额的10%以上']
                        assert not issues,issues
                    sections.extend([f'<h2>PDF 第 {n} 页 / 候选 {i+1}</h2>',
                                     '<p>'+html.escape(provenance)+'；自动检查：'+html.escape('、'.join(issues) or '通过')+'；表头状态：'+t.get('header_status','present')+'</p>',s['html']])
                    if n==141:
                        with pymupdf.open() as preview:
                            p=preview.new_page(width=1100,height=760)
                            p.insert_htmlbox(pymupdf.Rect(15,15,1085,745),s['html'],css='table{border-collapse:collapse;width:100%}td,th{border:1px solid #777;padding:5px;font-size:13px}')
                            p.get_pixmap().save(out/f'byd_p{n}_reconstructed.png')
                except (ValueError,KeyError) as exc:
                    result['issues']=[str(exc)]
                results.append(result)
    assert any(r['pdf_page']==141 and not r['issues'] for r in results)
    report={'source_file':str(path),'source_sha256':doc_id,'model_revision':REVISION,
            'corpus_updated':False,'results':results}
    (out/'results.json').write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf8')
    (out/'tables.html').write_text('\n'.join(sections),encoding='utf8')
    assert hashlib.sha256(path.read_bytes()).hexdigest()==doc_id
    print(json.dumps({'results':[{'page':r['pdf_page'],'issues':r['issues'],
                      'rows':len(r.get('table',{}).get('rows',[]))} for r in results],
                      'corpus_updated':False,'out':str(out)},ensure_ascii=False))


if __name__=='__main__':main()

"""Export fixed, real PDF candidate comparisons without changing the corpus."""
import hashlib
import html
import json
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
import pymupdf
from src.ingestion.deepdoc_visual import assemble_native_table
from src.ingestion.hybrid_pdf import acceptance_issues,native_record
from src.ingestion.table_structure import analyze_table


def main():
    cases=json.loads((ROOT/'tests/fixtures/byd_joint_cases.json').read_text(encoding='utf8'))
    path=ROOT/'data/raw_pdfs/auto/filings/比亚迪/新能源车_比亚迪_2025年_年度报告.PDF'
    digest=hashlib.sha256(path.read_bytes()).hexdigest()
    assert digest=='710d8b2e08e37ba521f1c4071d2c3e2369d3cadabc21a45073215d9f72138b0b'
    out=ROOT/'output/pdf/byd_joint_candidate_validation';out.mkdir(parents=True,exist_ok=True)
    sections=['<!doctype html><meta charset="utf-8"><title>候选结构与联合校验</title>',
              '<style>body{font:15px sans-serif;margin:24px}table{border-collapse:collapse;width:100%;margin:20px 0}td,th{border:1px solid #999;padding:6px;vertical-align:top}th{background:#eee}pre{white-space:pre-wrap}img{max-width:650px;width:100%}</style>',
              '<h1>比亚迪年报：候选结构与联合校验</h1><p>复用原模型预测，不重训模型。适配分支面向有期间表头的数字表；复杂未知父表头保持复核。本页面不代表全库准确率。</p>']
    results=[]
    with pymupdf.open(path) as doc:
        for case in cases:
            n=case['page'];page=doc[n-1]
            t=assemble_native_table(page,case['detection']);issues=acceptance_issues(t)
            assert not issues,(n,issues)
            assert len(t['header'])==4
            s=analyze_table(native_record(t,n,path.name,1))
            results.append({'pdf_page':n,'issues':issues,'table':t,'structure':s})
            page.get_pixmap(matrix=pymupdf.Matrix(1,1)).save(out/f'p{n}_source.png')
            with pymupdf.open() as preview:
                p=preview.new_page(width=1150,height=1000)
                spare,scale=p.insert_htmlbox(pymupdf.Rect(15,15,1135,985),s['html'],css='table{border-collapse:collapse;width:100%}th,td{border:1px solid #888;padding:5px;font-size:13px}th{background:#eee}')
                assert spare>=0
                p.get_pixmap().save(out/f'p{n}_reconstructed.png')
            sections += [f'<h2>PDF第 {n} 页</h2>',f'<details><summary>原PDF页</summary><img src="p{n}_source.png"></details>',
                         '<p>恢复后（空白格及原始空表头保留；检索用展示可另外补“项目”标签）：</p>',s['html'],
                         '<details><summary>候选与检查结果</summary><pre>'+html.escape(json.dumps(t['joint_candidate_validation'],ensure_ascii=False,indent=2))+'</pre></details>']
    result={'source_file':str(path),'sha256':digest,'results':results,'corpus_updated':False}
    (out/'results.json').write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf8')
    (out/'tables.html').write_text('\n'.join(sections),encoding='utf8')
    assert hashlib.sha256(path.read_bytes()).hexdigest()==digest
    print(json.dumps({'pages':[r['pdf_page'] for r in results],'row_counts':[len(r['table']['rows']) for r in results],
                      'checks_passed':True,'out':str(out)},ensure_ascii=False))


if __name__=='__main__':main()

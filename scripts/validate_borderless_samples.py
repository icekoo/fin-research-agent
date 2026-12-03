"""Verify borderless reconstruction on fixed source samples; no corpus writes."""
import hashlib
import html
import json
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
import pymupdf
from src.ingestion.deepdoc_visual import assemble_native_table,_assemble_numeric_table
from src.ingestion.hybrid_pdf import acceptance_issues,native_record
from src.ingestion.table_structure import analyze_table
from src.ingestion.pdf_parser import markdown


def main():
    cases=json.loads((ROOT/'tests/fixtures/byd_borderless_cases.json').read_text(encoding='utf8'))
    out=ROOT/'output/pdf/borderless_structure_validation';out.mkdir(parents=True,exist_ok=True)
    result=[];fragments=['<!doctype html><meta charset="utf-8"><title>无框表与多行表头验证</title>',
        '<style>body{font:14px sans-serif;margin:24px}table{border-collapse:collapse;margin-bottom:24px}th,td{border:1px solid #888;padding:5px;vertical-align:top}th{background:#eee}pre{white-space:pre-wrap}</style>',
        '<h1>无框表与多行表头样本验证</h1><p>比亚迪6页使用已保存的固定模型检测框；格力1页用已知行列几何作受控验证。此处检查不等于全库准确率。原PDF和正式分块、复核表均不修改。</p>']
    summary=['# 无框表与多行表头样本验证','','沿用现有视觉定位；新增原生文字行列恢复与表头树。规则成功结果继续保留。',
             '比亚迪6页复用固定模型的历史检测；格力209页为规则几何的受控结构测试，不能计为视觉识别成功案例。',
             '原PDF、正式分块与复核表未改写。检查通过不等于全库准确率。','',
             '| 样本 | PDF页 | 列数 | 表头物理行 | 数据及分组行 | 旧方案提示 | 新方案提示 |',
             '|---|---:|---:|---:|---:|---|---|']
    source_hashes={}
    for c in cases:
        path=ROOT/'data/raw_pdfs'/c['source_file']
        if path not in source_hashes:
            source_hashes[path]=hashlib.sha256(path.read_bytes()).hexdigest()
        assert source_hashes[path]==c['sha256']
        with pymupdf.open(path) as doc:
            page=doc[c['page']-1]
            try:old_issues=acceptance_issues(_assemble_numeric_table(page,c['detection']))
            except ValueError as exc:old_issues=[str(exc)]
            table=assemble_native_table(page,c['detection']);issues=acceptance_issues(table)
            assert not issues,(c['name'],issues)
            record=native_record(table,c['page'],path.name,1);structure=analyze_table(record)
            item={'case':c,'previous_issues':old_issues,'issues':issues,'table':table,'structure':structure}
            result.append(item)
            fragments.extend(['<h2>'+html.escape(path.name)+f' — PDF第{c["page"]}页</h2>',
                              '<p>'+html.escape(c['provenance'])+'</p>',structure['html'],
                              '<details><summary>检索用完整列名与数据行</summary><pre>'+html.escape(markdown([table['header']]+table['rows'],True))+'</pre></details>'])
            summary.append(f"| {c['name']} | {c['page']} | {len(table['header'])} | {record['header_row_count']} | {len(table['rows'])} | {', '.join(old_issues) or '无'} | {'、'.join(issues) or '无'} |")
            # Render a small, reconstructed HTML table for visual QA. This is an
            # in-memory page, not a replacement source PDF or corpus document.
            if c['name'] in {'9a50_p133','gree_multilevel','710d_p128'}:
                with pymupdf.open() as preview:
                    p=preview.new_page(width=1200,height=760)
                    content='<html><body><h3>'+html.escape(c['name'])+'</h3>'+structure['html']+'</body></html>'
                    css='body{font-family:sans-serif;font-size:12px}table{border-collapse:collapse;width:100%}td,th{border:1px solid #888;padding:4px}th{background:#eee}'
                    spare,scale=p.insert_htmlbox(pymupdf.Rect(15,15,1185,745),content,css=css,scale_low=0)
                    assert spare>=0
                    p.get_pixmap().save(out/f'{c["name"]}_reconstructed.png')
    assert all(hashlib.sha256(p.read_bytes()).hexdigest()==h for p,h in source_hashes.items())
    (out/'tables.json').write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf8')
    (out/'tables.html').write_text('\n'.join(fragments),encoding='utf8')
    (out/'样本验证汇总.md').write_text('\n'.join(summary)+'\n',encoding='utf8')
    print(json.dumps({'samples':len(result),'checks_passed':len(result),'source_files_unchanged':True,
                      'corpus_updated':False,'out':str(out)},ensure_ascii=False))


if __name__=='__main__':main()

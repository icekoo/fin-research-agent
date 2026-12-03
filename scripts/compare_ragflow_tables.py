"""Read-only representative-page comparison, never changes corpus outputs."""
import hashlib
import html
import json
import sys
import time
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
import pymupdf
from src.ingestion.deepdoc_visual import DeepDocVisual,REVISION,assemble_native_table
from src.ingestion.hybrid_pdf import rule_table_complete,acceptance_issues
from src.ingestion.ragflow_table_backend import assemble_official_table, BACKEND_VERSION, UPSTREAM_COMMIT
from src.ingestion.pdf_parser import parse_pdf,markdown


def main():
    out=ROOT/'output/pdf/ragflow_v022_comparison';out.mkdir(parents=True,exist_ok=True)
    samples=[('auto/filings/比亚迪/比亚迪：2026年半年度报告.pdf',[38,45,52]),
             ('appliance/filings/格力电器/格力电器：2025年年度报告.pdf',[25,26,27,209]),
             ('appliance/filings/美的集团/美的集团：2025年度报告.pdf',[11,139,167,168,170])]
    engine=DeepDocVisual(ROOT/'data/models/deepdoc'/REVISION)
    results=[];parts=['<!doctype html><meta charset="utf-8"><style>body{font:15px sans-serif;margin:24px}table{border-collapse:collapse;margin-bottom:20px}td,th{border:1px solid #999;padding:5px;max-width:360px}th{background:#ddd}pre{white-space:pre-wrap}</style>',
        '<h1>规则 / 当前视觉组装 / 官方表格核心适配 对照</h1><p>实验输出，未替换正式分块。官方 v0.22.0 核心算法＋原生文字＋jieba 兼容分词；不是完整 OCR 管线。覆盖检查通过不等于单元格人工验真。跨页仍使用本项目逻辑。</p>']
    for relative,selected in samples:
        path=ROOT/'data/raw_pdfs'/relative;before=hashlib.sha256(path.read_bytes()).hexdigest()
        parsed,_,_=parse_pdf(path,selected)
        with pymupdf.open(path) as doc:
            for p in parsed:
                n=p['pdf_page'];page=doc[n-1];start=time.perf_counter();detections=engine.detect_page(page)
                record={'source_file':relative,'page':n,'rule_tables':len(p['tables']),
                        'complete_rule_tables':sum(rule_table_complete(page,t) for t in p['tables']),
                        'visual_tables':[]}
                parts.append('<h2>'+html.escape(path.name)+f' — PDF 第 {n} 页</h2>')
                for ri,t in enumerate(p['tables']):
                    parts.append(f'<details><summary>规则表 {ri+1}</summary><pre>'+html.escape(markdown(t['rows'],True))+'</pre></details>')
                for i,d in enumerate(detections):
                    item={'bbox':d['bbox']};parts.append(f'<h3>视觉区域 {i+1}</h3>')
                    try:
                        old=assemble_native_table(page,d);item['current_issues']=acceptance_issues(old)
                        item['current_rows']=len(old['rows']);item['current_columns']=len(old['header'])
                        parts.append('<details><summary>当前视觉组装</summary><pre>'+html.escape(markdown([old['header']]+old['rows'],True))+'</pre></details>')
                    except Exception as e:item['current_issues']=[str(e)]
                    start_official=time.perf_counter()
                    try:
                        new=assemble_official_table(page,d);item['official']=new
                        parts.append('<p>官方核心适配检查：'+html.escape(str(new['issues']))+'</p>'+new['html'])
                    except Exception as e:
                        item['official']={'issues':[str(e)]};parts.append('<p>'+html.escape(str(e))+'</p>')
                    item['official_seconds']=time.perf_counter()-start_official
                    record['visual_tables'].append(item)
                record['elapsed_seconds']=time.perf_counter()-start;results.append(record)
                print(json.dumps({'file':path.name,'page':n,'tables':len(detections)},ensure_ascii=False),flush=True)
                for d in detections:page.draw_rect(pymupdf.Rect(d['bbox']),color=(1,0,0),width=1)
                page.get_pixmap(matrix=pymupdf.Matrix(1,1)).save(str(out/f'{path.stem}_p{n}.png'))
        assert hashlib.sha256(path.read_bytes()).hexdigest()==before
    (out/'comparison.html').write_text('\n'.join(parts),encoding='utf8')
    (out/'comparison.json').write_text(json.dumps({'backend':BACKEND_VERSION,'upstream_commit':UPSTREAM_COMMIT,'model_revision':REVISION,'pages':results},ensure_ascii=False,indent=2),encoding='utf8')
    lines=['# RAGFlow 表格核心接入验证','',f'固定源码：v0.22.0 / `{UPSTREAM_COMMIT}`。',
           '官方表格后处理适配，原生文字输入，jieba 分词；未运行完整官方 OCR/PDF 管线。',
           '检查仅表示自动验收结果；不同方法输出表格范围可能不同，不能当作准确率。','',
           '| 文件 | PDF 页 | 规则表/完整 | 视觉区域 | 当前组装通过 | 官方适配通过 |','|---|---:|---:|---:|---:|---:|']
    for r in results:
        lines.append(f"| {Path(r['source_file']).name} | {r['page']} | {r['rule_tables']}/{r['complete_rule_tables']} | {len(r['visual_tables'])} | {sum(not t['current_issues'] for t in r['visual_tables'])} | {sum(not t['official']['issues'] for t in r['visual_tables'])} |")
    (out/'验证汇总.md').write_text('\n'.join(lines)+'\n',encoding='utf8')


if __name__=='__main__':main()

"""Read-only backend replay using pinned cached visual detections.

No source PDF, parsed document, chunk or review queue is replaced. Results are
automatic checks, not a human gold-standard accuracy measurement.
"""
import argparse
import copy
import hashlib
import html
import json
import sys
import time
from collections import Counter,defaultdict
from pathlib import Path
from unittest.mock import patch

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from src.ingestion.pdf_parser import parse_pdf,markdown
from src.ingestion.hybrid_pdf import apply_visual_fallback,HYBRID_VERSION
from src.ingestion.ragflow_table_backend import BACKEND_VERSION,UPSTREAM_COMMIT


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def candidate_key(event):
    return event['page'],tuple(round(v,4) for v in event['bbox'])


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--sha256',required=True)
    ap.add_argument('--out',type=Path,required=True)
    args=ap.parse_args();data=ROOT/'data';args.out.mkdir(parents=True,exist_ok=True)
    parsed=data/'parsed_md'/args.sha256
    status=json.loads((parsed/'processing_status.json').read_text(encoding='utf8'))
    path=data/'raw_pdfs'/status['source_file']
    cached=json.loads((parsed/'visual_fallback.json').read_text(encoding='utf8'))
    if cached['hybrid_version']!=HYBRID_VERSION:raise ValueError('Replay needs the current hybrid rule version')
    if digest(path)!=args.sha256:raise ValueError('Source has changed since cached inference')
    protected=[path,data/'review_queue.json',data/'processing_report.json',data/'chunks/all_chunks.jsonl',
               *parsed.glob('*')]
    hashes={str(p):digest(p) for p in protected if p.is_file()}
    detections=defaultdict(list)
    for e in cached['events']:
        if 'detection' in e:detections[e['page']].append(e['detection'])

    class CachedVisual:
        def __init__(self,*args,**kwargs):pass
        def detect_page(self,page):return copy.deepcopy(detections[page.number+1])

    start=time.perf_counter();pages,diagnostics,_=parse_pdf(path)
    raw_tables=sum(len(p['tables']) for p in pages)
    outputs={}
    with patch('src.ingestion.hybrid_pdf.DeepDocVisual',CachedVisual):
        for backend in ['native','ragflow']:
            working=copy.deepcopy(pages);ds=copy.deepcopy(diagnostics)
            report=apply_visual_fallback(path,working,ds,'cached inference',table_backend=backend)
            outputs[backend]=report
            print(json.dumps({'backend':backend,'accepted':report['accepted_tables'],
                              'review':sum(e['status']=='needs_review' for e in report['events'])}),flush=True)
    baseline={candidate_key(e):e for e in outputs['native']['events'] if 'detection' in e}
    previous={candidate_key(e):e for e in cached['events'] if 'detection' in e}
    if {k:(v['status'],v.get('issues')) for k,v in baseline.items()}!={k:(v['status'],v.get('issues')) for k,v in previous.items()}:
        raise ValueError('Native replay differs from saved baseline; do not compare silently')
    official={candidate_key(e):e for e in outputs['ragflow']['events'] if 'detection' in e}
    if set(baseline)!=set(official):raise ValueError('Backend candidate scope differs')
    transitions=Counter();items=[]
    parts=['<!doctype html><meta charset="utf-8"><title>比亚迪半年报后端对照</title>',
           '<style>body{font:15px sans-serif;margin:24px}table{border-collapse:collapse;margin:16px 0}td,th{border:1px solid #999;padding:5px;max-width:350px;vertical-align:top}th{background:#eee}pre{white-space:pre-wrap}img{max-width:900px;width:100%}</style>',
           '<h1>同一检测区域的后处理比较</h1><p>读取既有模型检测缓存，不重新改变检测框。正式语料未修改。官方核心＋原生文字＋jieba 适配，不是完整官方 OCR 管线。自动检查条件不同，通过数不能视作准确率。</p>']
    lines=['# 比亚迪2026半年报：当前后端与RAGFlow表格核心适配比较','',
           '复用同一固定模型的检测结果，保持规则优先。页码为 PDF 文件页序，从1开始。',
           '完整复放当前后端并核对候选状态与历史记录一致，再比较新后端。',
           '自动验收条件不同，结果只用于筛选人工对照对象，不能当作准确率。','',
           '| PDF 页 | 候选 | 当前 | 官方核心适配 | 新后端提示 |','|---:|---:|---|---|---|']
    for index,key in enumerate(sorted(baseline),1):
        old,new=baseline[key],official[key];transitions[(old['status'],new['status'])]+=1
        item={'candidate':index,'page':old['page'],'bbox':old['bbox'],
              'native_status':old['status'],'native_issues':old.get('issues',[]),
              'ragflow_status':new['status'],'ragflow_issues':new.get('issues',[]),
              'ragflow_assembly':new.get('assembly')}
        items.append(item)
        lines.append(f"| {old['page']} | {index} | {old['status']} | {new['status']} | {', '.join(new.get('issues',[]))} |")
        parts.extend([f'<h2 id="c{index}">候选 {index} — PDF 第 {old["page"]} 页</h2>',
                      '<p>当前：'+html.escape(old['status']+' / '+str(old.get('issues',[])))+'</p>',
                      '<p>官方核心适配：'+html.escape(new['status']+' / '+str(new.get('issues',[])))+'</p>'])
        assembly=old.get('assembly')
        if assembly:
            parts.append('<details><summary>当前组装输出</summary><pre>'+html.escape(markdown([assembly['header']]+assembly['rows'],True))+'</pre></details>')
        if new.get('assembly'):parts.append(new['assembly']['html'])
        else:parts.append('<p>新后端未构建出表格。</p>')
    invariant=all(digest(Path(p))==h for p,h in hashes.items())
    if not invariant:raise RuntimeError('Read-only comparison unexpectedly changed protected files')
    summary={'source_file':status['source_file'],'source_sha256':args.sha256,'pdf_pages':len(pages),
             'rule_table_fragments':raw_tables,'native_replay_matches_saved':True,
             'candidate_count':len(items),'previous_review_candidates':sum(e['status']=='needs_review' for e in baseline.values()),
             'native_accepted':outputs['native']['accepted_tables'],'ragflow_accepted':outputs['ragflow']['accepted_tables'],
             'ragflow_review_candidates':sum(e['status']=='needs_review' for e in official.values()),
             'transitions':{a+' -> '+b:n for (a,b),n in transitions.items()},
             'protected_files_unchanged':invariant,'elapsed_seconds_excluding_model_inference':time.perf_counter()-start,
             'official_backend':BACKEND_VERSION,'upstream_commit':UPSTREAM_COMMIT,'model_revision':cached['model_revision']}
    lines[5:5]=['', '```json',json.dumps(summary,ensure_ascii=False,indent=2),'```','']
    (args.out/'summary.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2),encoding='utf8')
    (args.out/'candidate_comparison.json').write_text(json.dumps(items,ensure_ascii=False,indent=2),encoding='utf8')
    (args.out/'逐项对照.html').write_text('\n'.join(parts),encoding='utf8')
    (args.out/'比亚迪半年报_后端对照.md').write_text('\n'.join(lines)+'\n',encoding='utf8')
    print(json.dumps(summary,ensure_ascii=False),flush=True)


if __name__=='__main__':main()

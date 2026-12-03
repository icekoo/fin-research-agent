"""Create a review summary and page locations after a completed corpus run."""
import argparse
import json
from collections import Counter
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--out',type=Path,required=True)
    args=ap.parse_args();args.out.mkdir(parents=True,exist_ok=True)
    data=ROOT/'data'
    read=lambda p:json.loads(p.read_text(encoding='utf8'))
    report=read(data/'processing_report.json')
    if report.get('running'):raise RuntimeError('Wait for processing to complete')
    audit=read(data/'corpus_audit.json')
    if audit['unique_chunks']!=report['total_chunks']:raise RuntimeError('Run audit_corpus.py before summarizing')
    reviews=read(data/'review_queue.json');by_doc={r['doc_id']:r for r in reviews}
    old_path=args.out/'before_review_queue.json'
    old={r['doc_id']:r for r in read(old_path)} if old_path.exists() else {}
    rules_only=bool(report['finished']) and all(r.get('parser_mode')=='rules_only' for r in report['finished'])
    title='全库规则解析与复核汇总' if rules_only else '全库混合解析与复核汇总'
    explanation=('本轮仅使用规则解析，未加载视觉模型。' if rules_only else '规则优先，视觉仅处理失败证据；未通过校验的候选继续保留。')
    lines=['# '+title,'',
           f"PDF：{report['discovered']}份；成功：{report['processed']}份；失败：{report['failed']}份；页数：{report['total_pages']}；分块：{report['total_chunks']}。",
           '', explanation+'以下是诊断数量，不是已确认错误或准确率；不同提示可能属于同一处，不能相加。', '']
    if rules_only:
        lines+=['| 文件 | 分块 | 规则表片段 | 过滤候选前→后 | 跨页疑点 | 超长块 | 疑似漏表页 |',
                '| --- | ---: | ---: | --- | ---: | ---: | --- |']
    else:
        lines+=['| 文件 | 分块 | 视觉尝试页 | 视觉恢复表 | 过滤候选前→后 | 视觉待复核 | 跨页疑点 | 超长块 | 疑似漏表页 |',
                '| --- | ---: | ---: | ---: | --- | ---: | ---: | ---: | --- |']
    locations=['# 全库待复核位置','','页码均为PDF文件页序，从1开始。无明确坐标的提示不等于确认漏表；请结合源诊断和原PDF核对。',explanation,'']
    visuals=attempts=0
    for status in sorted(report['finished'],key=lambda r:r['source_file']):
        r=by_doc[status['doc_id']];d=r['diagnostics'];v=status.get('visual_fallback',{})
        previous=old[r['doc_id']].get('diagnostics',{}).get('rejected_degenerate_table',0) if r['doc_id'] in old else '?'
        visuals+=v.get('accepted_tables',0);attempts+=v.get('attempted_pages',0)
        if rules_only:
            lines.append(f"| {status['source_file'].replace('|','／')} | {status['chunks']} | {status['table_fragments']} | {previous} → {d.get('rejected_degenerate_table',0)} | {d.get('cross_page_table_needs_review',0)} | {r['over_embedding_budget']} | {r['numeric_pages_without_table_structure']} |")
        else:
            lines.append(f"| {status['source_file'].replace('|','／')} | {status['chunks']} | {v.get('attempted_pages',0)} | {v.get('accepted_tables',0)} | {previous} → {d.get('rejected_degenerate_table',0)} | {d.get('visual_candidate_needs_review',0)} | {d.get('cross_page_table_needs_review',0)} | {r['over_embedding_budget']} | {r['numeric_pages_without_table_structure']} |")
        parsed=data/'parsed_md'/status['sha256']
        ds=[x for x in read(parsed/'diagnostics.json') if x.get('severity','review')=='review']
        locations+=['## '+status['source_file'],'',f"疑似漏表页：{r['numeric_pages_without_table_structure']}",f"低文本页：{r['low_text_pages']}",f"坐标映射页：{r['coordinate_review_pages']}",'']
        for item in ds:
            locations.append('- '+json.dumps(item,ensure_ascii=False))
        locations.append('')
    lines+=['',('视觉处理已禁用，本轮未采用视觉恢复结果。' if rules_only else f'视觉尝试页数：{attempts}；通过混合校验的表格：{visuals}。'),
            '原PDF哈希检查：'+str(audit['source_hashes_unchanged'])+'；结构完整性检查：'+str(audit['integrity_passed'])+'。',
            '正文与表格来源引用检查不代表逐单元格人工验真。未构建向量/BM25索引。']
    (args.out/(title+'.md')).write_text('\n'.join(lines),encoding='utf8')
    (args.out/'全库待复核位置.md').write_text('\n'.join(locations),encoding='utf8')
    summary={k:report[k] for k in ['discovered','processed','failed','total_pages','total_chunks','parents','over_embedding_budget']}
    summary.update(visual_attempted_pages=attempts,visual_accepted_tables=visuals,
                   integrity_passed=audit['integrity_passed'],source_hashes_unchanged=audit['source_hashes_unchanged'])
    summary.update(parser_mode='rules_only' if rules_only else 'mixed',
                   chunk_types={k:audit['counts'].get(k,0) for k in ['text','table']},
                   diagnostics=audit['diagnostics'])
    (args.out/'summary.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2),encoding='utf8')
    print(json.dumps(summary,ensure_ascii=False))


if __name__=='__main__':main()

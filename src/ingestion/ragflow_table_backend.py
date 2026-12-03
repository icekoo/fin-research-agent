"""Opt-in upstream table postprocessing over native PDF text.

This uses pinned official structure algorithms with a disclosed tokenizer
adaptation. OCR, official full-page parser and cross-page merger are NOT run.
"""
import copy
from collections import Counter
from types import SimpleNamespace

from lxml import etree
from third_party.ragflow_v022.table_core import TableStructureRecognizer, tag_table_boxes
from src.ingestion.pdf_parser import compact, markdown

UPSTREAM_COMMIT='a36a0fe71c58993d629016b3f3eab224e25be306'
BACKEND_VERSION='ragflow-v022-native-jieba-v1'


def aligned_components(detection):
    """Official TSR __call__ row/column extent alignment, native coordinates."""
    import numpy as np
    items=[{'label':c['type'],'score':c['score'],'x0':c['bbox'][0],
            'top':c['bbox'][1],'x1':c['bbox'][2],'bottom':c['bbox'][3],
            'pn':0,'layoutno':0} for c in detection['components']]
    rows=[i for i in items if 'row' in i['label'] or 'header' in i['label']]
    if rows:
        left=np.mean([i['x0'] for i in rows]) if len(rows)>4 else min(i['x0'] for i in rows)
        right=np.mean([i['x1'] for i in rows]) if len(rows)>4 else max(i['x1'] for i in rows)
        for i in rows:i['x0']=min(i['x0'],left);i['x1']=max(i['x1'],right)
    cols=[i for i in items if i['label']=='table column']
    if cols:
        top=np.median([i['top'] for i in cols]) if len(cols)>4 else min(i['top'] for i in cols)
        bottom=np.median([i['bottom'] for i in cols]) if len(cols)>4 else max(i['bottom'] for i in cols)
        for i in cols:i['top']=min(i['top'],top);i['bottom']=max(i['bottom'],bottom)
    return items


def native_boxes(page,bbox):
    """Keep native spans as line fragments, rather than one box per character."""
    result=[]
    for block in page.get_text('dict')['blocks']:
        for line in block.get('lines',[]):
            for span in line['spans']:
                x0,y0,x1,y1=span['bbox']
                if not (bbox[0]<=(x0+x1)/2<=bbox[2] and bbox[1]<=(y0+y1)/2<=bbox[3]):continue
                if compact(span['text']):
                    result.append({'text':span['text'],'x0':x0,'top':y0,'x1':x1,'bottom':y1,
                                   'page_number':1,'layout_type':'table','layoutno':0})
    return result


def html_grid(markup):
    """Decode spans without filling covered cells or treating blanks as zero."""
    tree=etree.fromstring(markup.encode('utf8'),etree.HTMLParser(encoding='utf-8'))
    grid=[];owners={};spans=[];header_depth=0
    for ri,tr in enumerate(tree.xpath('//table/tr')):
        row=[];ci=0
        if tr.xpath('./th') and header_depth==ri:header_depth+=1
        for cell in tr.xpath('./th|./td'):
            while (ri,ci) in owners:ci+=1
            rs=int(cell.get('rowspan','1'));cs=int(cell.get('colspan','1'))
            if rs<1 or cs<1 or rs>1000 or cs>1000:raise ValueError('invalid span')
            text=''.join(cell.itertext())
            while len(row)<=ci:row.append(None)
            row[ci]=text
            spans.append({'row':ri,'column':ci,'rowspan':rs,'colspan':cs,'text':text})
            for r in range(ri,ri+rs):
                for c in range(ci,ci+cs):
                    if (r,c) in owners:raise ValueError('overlapping HTML spans')
                    owners[(r,c)]=(ri,ci)
            ci+=cs
        grid.append(row)
    width=max([len(r) for r in grid]+[c+1 for r,c in owners] or [0])
    return [r+[None]*(width-len(r)) for r in grid],spans,header_depth


def assemble_official_table(page,detection):
    boxes=native_boxes(page,detection['bbox']);original=copy.deepcopy(boxes)
    if not boxes:raise ValueError('no native text; requires OCR backend')
    state=SimpleNamespace(boxes=boxes,tb_cpns=aligned_components(detection))
    tag_table_boxes(state)
    markup=TableStructureRecognizer.construct_table(boxes,html=True,is_english=False)
    if not isinstance(markup,str):raise ValueError('upstream produced no HTML table')
    # Classification uses raw text; the vendored HTML writer escapes output.
    rows,spans,depth=html_grid(markup)
    source=Counter(compact(''.join(b['text'] for b in original)))
    output=Counter(compact(''.join(s['text'] for s in spans)))
    issues=[]
    if source!=output:issues.append('native_text_coverage_failed')
    if len(rows)<2 or max(map(len,rows),default=0)<2:issues.append('insufficient_grid')
    if any('R' not in b or 'C' not in b for b in boxes):issues.append('unassigned_row_or_column')
    if not depth:issues.append('header_not_confirmed')
    return {'backend':BACKEND_VERSION,'upstream_commit':UPSTREAM_COMMIT,
            'bbox':detection['bbox'],'rows':rows,'header_row_count':depth,
            'html':markup,'spans':spans,'native_boxes':original,'tagged_boxes':boxes,
            'issues':issues,'text_coverage_passed':source==output,
            'scope':'native-text adapter; jieba tokenizer; not full official OCR pipeline'}


def official_record(result,page_no,doc_name,index):
    """Convert accepted HTML to existing row/cell topology, preserving spans."""
    rows=result['rows'];bbox=result['bbox'];nr=len(rows);nc=max(map(len,rows))
    # Structure indexes come from official reconstruction; coordinate grid is
    # derived. Raw native coordinates remain available as provenance evidence.
    xs=[bbox[0]+(bbox[2]-bbox[0])*i/nc for i in range(nc+1)]
    ys=[bbox[1]+(bbox[3]-bbox[1])*i/nr for i in range(nr+1)]
    cells=[[None]*nc for _ in rows]
    for s in result['spans']:
        r,c=s['row'],s['column'];er=r+s['rowspan'];ec=c+s['colspan']
        if er>nr or ec>nc:raise ValueError('span exceeds grid')
        cells[r][c]=[xs[c],ys[r],xs[ec],ys[er]]
    return {'block_id':f'p{page_no:03}_ragflow_{index:02}', 'page':page_no,
            'doc_name':doc_name,'chunk_type':'table','bbox':bbox,'rows':rows,
            'row_bboxes':[[bbox[0],ys[i],bbox[2],ys[i+1]] for i in range(nr)],
            'row_cell_bboxes':cells,'cell_bboxes':[c for row in cells for c in row],
            'column_boundaries':xs,'header_row_count':result['header_row_count'],
            'has_header':bool(result['header_row_count']),'header_fragment':False,
            'single_row_continuation':False,'table_strategy':'ragflow_v022_native_adapter',
            'content':markdown(rows,True),'official_html':result['html'],
            'cell_geometry_status':'derived_grid; consult native_boxes for original coordinates',
            'visual_validation':{'backend':BACKEND_VERSION,'upstream_commit':UPSTREAM_COMMIT,
                                 'issues':result['issues'],'native_boxes':result['native_boxes']}}

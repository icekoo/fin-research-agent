"""Shared visual-grid recovery for text, numeric and mixed tables.

Uses the same DeepDoc predictions as the numeric adapter. Content type is a
per-column validation signal, never a requirement for locating a table.
Original words, model spans and uncertain boundaries remain auditable.
"""
from collections import Counter
from statistics import median
import re
from src.ingestion.borderless_table import (NUMBER,DASH,compact,text,lines_from_words,tokens,
                                            assign_column,build_headers)

VERSION='visual-grid-native-v1'


def visual_cuts(components,bbox,inherited=None):
    cols=sorted([c['bbox'] for c in components if c['type']=='table column'],key=lambda b:(b[0]+b[2])/2)
    unique=[]
    for box in cols:
        if unique and abs(box[0]-unique[-1][0])<3 and abs(box[2]-unique[-1][2])<3:continue
        unique.append(box)
    if len(unique)<2:
        if inherited and len(inherited.get('column_boundaries',[]))>=3:
            return list(inherited['column_boundaries']),True
        raise ValueError('Insufficient visual column evidence; no validated context')
    cuts=[bbox[0]]+[(a[2]+b[0])/2 for a,b in zip(unique,unique[1:])]+[bbox[2]]
    if not all(b>a+1 for a,b in zip(cuts,cuts[1:])):raise ValueError('Conflicting visual column boundaries')
    if any(max(0,min(a[2],b[2])-max(a[0],b[0]))>min(a[2]-a[0],b[2]-b[0])*.35 for a,b in zip(unique,unique[1:])):
        raise ValueError('Overlapping visual columns need review')
    return cuts,False


def recover_visual_grid(page,detection):
    bbox=list(detection['bbox']);components=detection['components']
    excluded=detection.get('excluded_text_regions',[])
    words=[list(w[:5]) for w in page.get_text('words',sort=True)
           if bbox[0]-3<=(w[0]+w[2])/2<=bbox[2]+3 and bbox[1]-3<=(w[1]+w[3])/2<=bbox[3]+3
           and not any(b[0]<=(w[0]+w[2])/2<=b[2] and b[1]<=(w[1]+w[3])/2<=b[3] for b in excluded)]
    if not words:raise ValueError('No native text; OCR is not part of this adapter')
    cuts,inherited=visual_cuts(components,bbox,detection.get('continuation_context'))
    if inherited:bbox[0],bbox[2]=cuts[0],cuts[-1]
    lines=lines_from_words(words);height=median(w[3]-w[1] for w in words)
    heads=[c['bbox'] for c in components if c['type']=='table column header'
           and c['bbox'][1]<=bbox[1]+height*5 and c['bbox'][2]-c['bbox'][0]>=(bbox[2]-bbox[0])*.5]
    end=max((b[3] for b in heads),default=None)
    hlines=[l for l in lines if end is not None and l['y']<=end]
    body=[l for l in lines if end is None or l['y']>end]
    if not body:raise ValueError('Visual region contains headers but no data')
    hs=build_headers(hlines,cuts,components,merge_wrapped=True) if hlines else {
        'rows':[],'cells':[],'depth':0,'row_bands':[],
        'header_paths':[[] for _ in cuts[1:]],'headers':['']*len(cuts[1:]),'adjustments':[],'warnings':[]}
    warnings=list(hs['warnings'])
    hints=sorted([c['bbox'] for c in components if c['type']=='table row'
                  and (end is None or c['bbox'][3]>end+1)],key=lambda b:b[1])
    # Remove duplicate row predictions. A broad row containing several smaller
    # rows is not allowed to swallow their independent records.
    rows_hint=[]
    for b in hints:
        if any(abs(b[1]-a[1])<2 and abs(b[3]-a[3])<2 for a in rows_hint):continue
        inside=[a for a in hints if a is not b and b[1]<=a[1] and a[3]<=b[3] and a[3]-a[1]<(b[3]-b[1])*.8]
        if len(inside)>=2:continue
        rows_hint.append(b)
    buckets=[[] for _ in rows_hint]
    unplaced=[]
    for line in body:
        matches=[(max(0,min(max(w[3] for w in line['words']),b[3])-max(min(w[1] for w in line['words']),b[1])),i)
                 for i,b in enumerate(rows_hint) if b[1]-1<=line['y']<=b[3]+1]
        if matches:
            _,i=max(matches);buckets[i].extend(line['words'])
        else:unplaced.append(line)
    record_words=[ws for ws in buckets if ws]
    # Without row predictions, only synchronised starts in two or more columns
    # establish a record. A lone wrapped paragraph line stays uncertain.
    for line in unplaced:
        occupied={assign_column(w,cuts) for w in line['words']}
        record_words.append(line['words'])
        if len(occupied)<2:warnings.append({'kind':'ambiguous_text_record_boundary','y':line['y']})
    record_words.sort(key=lambda ws:min(w[1] for w in ws))
    if not record_words:raise ValueError('No visual/native records')
    if len(record_words)==1 and not (heads or rows_hint or inherited):
        raise ValueError('A lone text line is insufficient table evidence')
    nr,nc=len(record_words),len(cuts)-1
    native_boxes=[[bbox[0],min(w[1] for w in ws),bbox[2],max(w[3] for w in ws)] for ws in record_words]
    ys=[b[1] for b in native_boxes]+[max(b[3] for b in native_boxes)]
    if any(b<=a for a,b in zip(ys,ys[1:])):raise ValueError('Ambiguous overlapping visual records')
    sources=[[[] for _ in range(nc)] for _ in range(nr)]
    for ri,ws in enumerate(record_words):
        for w in ws:
            ci=assign_column(w,cuts);sources[ri][ci].append(w)
            # Mild overhang is allowed; a word straddling two column interiors
            # is not silently split or assigned by its centre alone.
            overlap=[max(0,min(w[2],b)-max(w[0],a)) for a,b in zip(cuts,cuts[1:])]
            if sum(v>max(height*.65,(w[2]-w[0])*.3) for v in overlap)>1:
                warnings.append({'kind':'ambiguous_word_column','word':w})
    spans=[];owner={};roles=['data']*nr
    for c in components:
        if c['type'] not in {'table spanning cell','table projected row header'}:continue
        b=c['bbox']
        if end is not None and b[1]<end-1:continue
        rr=[r for r,ws in enumerate(record_words) if b[1]<=median((w[1]+w[3])/2 for w in ws)<=b[3]]
        cc=[i for i,(a,z) in enumerate(zip(cuts,cuts[1:])) if b[0]<=(a+z)/2<=b[2]]
        if c['type']=='table projected row header':
            if len(rr)!=1 or len(cc)!=nc:continue
        if not rr or not cc or len(rr)*len(cc)<2:continue
        if rr!=list(range(min(rr),max(rr)+1)) or cc!=list(range(min(cc),max(cc)+1)):continue
        if any((r,i) in owner for r in rr for i in cc):
            warnings.append({'kind':'ambiguous_body_span','bbox':b});continue
        root=(min(rr),min(cc));joined=[]
        for r in rr:
            for i in cc:
                joined.extend(sources[r][i]);sources[r][i]=[];owner[(r,i)]=root
        sources[root[0]][root[1]]=joined
        spans.append({'row':root[0],'column':root[1],'rowspan':len(rr),'colspan':len(cc),'source_bbox':list(b)})
        if len(cc)==nc and len(rr)==1:roles[root[0]]='group_heading'
    # Preserve physical lines within one logical cell. They are not separate
    # records, but losing their boundaries can conflate text and amounts.
    rows=[['\n'.join(text(line['words']) for line in lines_from_words(ws)) if ws else ''
           for ws in row] for row in sources]
    for (r,c),root in owner.items():
        if (r,c)!=root:rows[r][c]=None
    # Exact internal repeats of the physical header band are structural rows,
    # not records. Keep them and their word sources in the raw fragment.
    raw_heads=[[compact(v) for v in row] for row in hs['rows']]
    if raw_heads:
        for start in range(nr-len(raw_heads)+1):
            if [[compact(v) for v in row] for row in rows[start:start+len(raw_heads)]]==raw_heads:
                roles[start:start+len(raw_heads)]=['repeated_header']*len(raw_heads)
    for r,row in enumerate(rows):
        if roles[r]=='data' and sum(bool(compact(v)) for v in row)<2 and not any((r,c) in owner for c in range(nc)):
            warnings.append({'kind':'ambiguous_single_cell_record','row':r})
    assigned=[w for row in sources for cell in row for w in cell]
    header_words=[w for l in hlines for w in l['words']]
    coverage=Counter(tuple(w) for w in words)==Counter(tuple(w) for w in assigned+header_words)
    kinds=[];conflicts=[]
    for c in range(nc):
        values=[compact(r[c]) for r in rows if compact(r[c]) and compact(r[c]) not in DASH]
        nums=sum(bool(NUMBER.fullmatch(v)) for v in values)
        kinds.append('empty' if not values else 'numeric' if nums==len(values) else 'text' if not nums else 'mixed')
        for r,row in enumerate(rows):
            parts=[t for t in tokens({'words':sources[r][c]}) if NUMBER.fullmatch(t['text'])]
            meaningful_text=any(re.search(r'[A-Za-z\u3400-\u9fff]',w[4]) for w in sources[r][c])
            if len(parts)>1 and not meaningful_text:
                conflicts.append({'row':r,'column':c,'text':row[c]})
    return {'header':hs['headers'],'rows':rows,'cell_word_sources':sources,'header_structure':hs,
            'header_status':'present' if hlines else 'absent','column_kinds':kinds,
            'row_roles':roles,'column_boundaries':cuts,'body_spans':spans,'body_row_boundaries':ys,
            'parent_headers':[],'raw_visual_columns':[c for c in components if c['type']=='table column'],
            'normalized_columns':[{'bbox':[a,bbox[1],b,bbox[3]]} for a,b in zip(cuts,cuts[1:])],
            'column_merge_events':[],'column_refinement_events':[{'reason':'visual_columns_and_native_record_layout','inherited_columns':inherited}],
            'record_relationships':None,'header_word_sources':[[] for _ in range(nc)],'shared_header_words':header_words,
            'header_display_adjustments':hs['adjustments'],'bbox':bbox,'original_detection_bbox':detection['bbox'],
            'visual_row_count':len(hints),'row_refinement':'visual records; per-cell wrapped text; model spans',
            'unassigned_words':[] if coverage else words,'native_numeric_token_count':sum(bool(NUMBER.fullmatch(compact(w[4]))) for w in assigned),
            'numeric_coverage_passed':coverage and not conflicts,'native_text_coverage_passed':coverage,
            'data_cell_number_conflicts':conflicts,'structural_warnings':warnings,
            'reconstruction_backend':VERSION,'automatic_ingestion_ready':False,'review_required':True}


def text_table_evidence(page,tables):
    """Triggers visual inspection, never directly declares a text table valid."""
    words=[list(w[:5]) for w in page.get_text('words',sort=True)
           if page.rect.height*.07<(w[1]+w[3])/2<page.rect.height*.94
           and not any(t['bbox'][0]<=(w[0]+w[2])/2<=t['bbox'][2] and t['bbox'][1]<=(w[1]+w[3])/2<=t['bbox'][3] for t in tables)]
    candidates=[]
    for line in lines_from_words(words):
        runs=[]
        for w in line['words']:
            if not runs or w[0]-runs[-1][-1][2]>max(18,(w[3]-w[1])*2):runs.append([])
            runs[-1].append(w)
        if len(runs)>=2 and len(compact(text(runs[0])))<=32:
            candidates.append((line,runs))
    groups=[]
    for line,runs in candidates:
        starts=[ws[0][0] for ws in runs]
        def compatible(g):
            if len(starts)!=len(g[0][1]) or line['y']-g[-1][0]['y']>=90:return False
            if all(abs(a-b[0][0])<=4 for a,b in zip(starts,g[0][1])):return True
            # Centred text may have varying starts but must preserve a shared
            # whitespace gutter and a stable first-column start across records.
            return (len(starts)==2 and abs(starts[0]-g[0][1][0][0][0])<=4
                    and max([g1[0][-1][2] for _,g1 in g]+[runs[0][-1][2]])+10
                    <min([g1[1][0][0] for _,g1 in g]+[runs[1][0][0]]))
        found=next((g for g in groups if compatible(g)),None)
        if found is None:groups.append([(line,runs)])
        else:found.append((line,runs))
    evidence=[]
    for group in groups:
        if len(group)<3:continue
        ws=[w for l,_ in group for w in l['words']]
        evidence.append({'bbox':[min(w[0] for w in ws),min(w[1] for w in ws),max(w[2] for w in ws),max(w[3] for w in ws)],
                         'reason':'repeated_text_column_starts','supporting_lines':len(group)})
    return evidence

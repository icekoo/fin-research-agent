"""Validated opt-in visual fallback over rule parsing; never uploads PDF content."""
import copy
import time
from collections import Counter
import pymupdf
from src.ingestion.deepdoc_visual import DeepDocVisual, REVISION, assemble_native_table
from src.ingestion.pdf_parser import page_lines, markdown, compact, inside
from src.ingestion.review_rules import missing_table_evidence

HYBRID_VERSION='validated-visual-fallback-v8-caption-context'


def overlap_fraction(a,b):
    intersection=max(0,min(a[2],b[2])-max(a[0],b[0]))*max(0,min(a[3],b[3])-max(a[1],b[1]))
    return intersection/max((a[2]-a[0])*(a[3]-a[1]),1e-8)


def rule_table_complete(source, table):
    """Protect rule grids whose native characters agree in every cell.

    Text-only tables need no numeric-row evidence. Per-cell comparison catches
    misplaced values as well as missing content, without filling blank cells.
    """
    rows=table.get('rows',[]);cells=table.get('row_cell_bboxes',[])
    if table.get('table_strategy')=='deepdoc_visual_native_text':return False
    if not rows or max(map(len,rows),default=0)<2 or len(cells)!=len(rows):return False
    chars=[c for line in page_lines(source) for c in line['chars']
           if compact(c['c']) and inside(table['bbox'],
               (c['bbox'][0]+c['bbox'][2])/2,(c['bbox'][1]+c['bbox'][3])/2)]
    assigned=set()
    for row, boxes in zip(rows,cells):
        if len(row)!=len(boxes):return False
        for value,box in zip(row,boxes):
            expected=Counter(compact(value or ''))
            if box is None:
                if expected:return False
                continue
            indices=[i for i,c in enumerate(chars) if inside(box,
                (c['bbox'][0]+c['bbox'][2])/2,(c['bbox'][1]+c['bbox'][3])/2)]
            if Counter(compact(''.join(chars[i]['c'] for i in indices)))!=expected:return False
            assigned.update(indices)
    return bool(chars) and len(assigned)==len(chars)


def acceptance_issues(table):
    if table.get('reconstruction_backend'):
        from src.ingestion.borderless_table import reconstruction_issues
        return reconstruction_issues(table)
    issues=[]
    if not table['numeric_coverage_passed']:issues.append('numeric_coverage_failed')
    if not table['native_text_coverage_passed']:issues.append('text_coverage_failed')
    if any(w['kind']=='all_data_cells_empty_in_visual_column' for w in table['structural_warnings']):
        issues.append('column_structure_warning')
    if table.get('record_relationships') and table['record_relationships']['relationship_warnings']:
        issues.append('record_relationships_uncertain')
    if sum(bool(h.strip()) for h in table['header'][1:])<min(2,len(table['header'])-1):issues.append('missing_column_headers')
    if not any(row[0].strip() for row in table['rows']):issues.append('missing_metric_labels')
    for row in table['cell_word_sources']:
        for cell in row[1:]:
            import re
            if sum(bool(re.fullmatch(r'\(?[+\-]?[\d,]+(?:\.\d+)?[%％]?\)?',w[4])) for w in cell)>1:
                issues.append('multiple_numbers_in_one_data_cell');break
    return sorted(set(issues))


def union_box(words,fallback):
    if not words:return list(fallback)
    return [min(w[0] for w in words),min(w[1] for w in words),
            max(w[2] for w in words),max(w[3] for w in words)]


def native_record(table,page_no,doc_name,index):
    columns=table['normalized_columns'];bbox=table['bbox']
    centers=[(c['bbox'][0]+c['bbox'][2])/2 for c in columns]
    xs=table.get('column_boundaries') or [bbox[0]]+[(a+b)/2 for a,b in zip(centers,centers[1:])]+[bbox[2]]
    header_words=table['shared_header_words']+[w for c in table['header_word_sources'] for w in c]
    header_words += [p['source_word'] for p in table['parent_headers']]
    data_boxes=[union_box([w for cell in row for w in cell],bbox) for row in table['cell_word_sources']]
    relationships=table.get('record_relationships')
    if relationships:
        anchor_boxes=[union_box([w for cell in row for w in cell],bbox)
                      for row in relationships['native_anchor_cell_sources']]
        data_boxes=[[bbox[0],b[1],bbox[2],anchor_boxes[i+1][1] if i+1<len(anchor_boxes) else bbox[3]]
                    for i,b in enumerate(anchor_boxes)]
    header_bottom=min(b[1] for b in data_boxes)
    row_boxes=[[bbox[0],bbox[1],bbox[2],header_bottom]]+[[bbox[0],b[1],bbox[2],b[3]] for b in data_boxes]
    # Native word coordinates remain in visual evidence; grid rectangles describe
    # display cells, and do not pretend to be original ruled cell boundaries.
    cells=[[[xs[i],r[1],xs[i+1],r[3]] for i in range(len(columns))] for r in row_boxes]
    record_groups=[];group_refs=[None]*(len(table['rows'])+1)
    block_id=f'p{page_no:03}_visual_{index:02}'
    if relationships:
        for group in relationships['record_groups']:
            node=copy.deepcopy(group);node['group_id']=block_id+':'+group['group_id']
            record_groups.append(node)
            for ri in group['record_indices']:group_refs[ri+1]=node['group_id']
            if len(group['record_indices'])>1:
                first,last=group['record_indices'][0]+1,group['record_indices'][-1]+1
                if group['record_indices']==list(range(first-1,last)):
                    cells[first][0][3]=row_boxes[last][3]
                    for ri in range(first+1,last+1):cells[ri][0]=None
    rows=[table['header']]+table['rows']
    header_depth=1
    if table.get('header_structure'):
        structure=table['header_structure'];header_depth=structure['depth']
        header_bands=structure['row_bands'];header_ys=([b[0] for b in header_bands]+[max(max(b[1] for b in header_bands),min(b[1] for b in data_boxes))]) if header_bands else []
        row_boxes=[[bbox[0],a,bbox[2],b] for a,b in zip(header_ys,header_ys[1:])]+[[bbox[0],b[1],bbox[2],b[3]] for b in data_boxes]
        cells=[[[xs[i],r[1],xs[i+1],r[3]] for i in range(len(columns))] for r in row_boxes]
        for c in structure['cells']:
            r,i=c['row'],c['column'];end=r+c['rowspan'];right=i+c['colspan']
            cells[r][i]=[xs[i],header_ys[r],xs[right],header_ys[end]]
            for rr in range(r,end):
                for cc in range(i,right):
                    if (rr,cc)!=(r,i):cells[rr][cc]=None
        rows=structure['rows']+table['rows']
        group_refs=[None]*len(rows)
    if table.get('body_row_boundaries'):
        ys=table['body_row_boundaries']
        for r,(a,b) in enumerate(zip(ys,ys[1:])):
            row_boxes[header_depth+r]=[bbox[0],a,bbox[2],b]
            cells[header_depth+r]=[[xs[c],a,xs[c+1],b] for c in range(len(columns))]
        for span in table.get('body_spans',[]):
            r,c=span['row'],span['column'];er=r+span['rowspan'];ec=c+span['colspan']
            cells[header_depth+r][c]=[xs[c],ys[r],xs[ec],ys[er]]
            for rr in range(r,er):
                for cc in range(c,ec):
                    if (rr,cc)!=(r,c):cells[header_depth+rr][cc]=None
    return {'block_id':block_id, 'page':page_no,'doc_name':doc_name,
            'chunk_type':'table','bbox':bbox,'rows':rows,'row_bboxes':row_boxes,
            'row_cell_bboxes':cells,'cell_bboxes':[c for row in cells for c in row],
            'column_boundaries':xs,'has_header':bool(header_depth),'header_row_count':header_depth,
            'header_fragment':False,'single_row_continuation':False,
            'record_groups':record_groups,'record_group_refs':group_refs,
            'row_roles':['header']*header_depth+table.get('row_roles',['data']*len(table['rows'])),
            'requires_header_context':table.get('header_status')=='absent',
            'table_context':copy.deepcopy(table.get('table_context',[])),
            'table_strategy':'deepdoc_visual_native_text','content':markdown(rows,True),
            'border_style':'borderless' if table.get('reconstruction_backend') else 'unknown',
            'cell_geometry_status':'derived_grid_native_word_sources_in_visual_evidence',
            'visual_validation':{'hybrid_version':HYBRID_VERSION,'model_revision':REVISION,
                'numeric_coverage_passed':True,'text_coverage_passed':True,
                'column_merge_events':table['column_merge_events'],
                'column_refinement_events':table.get('column_refinement_events',[]),
                'record_relationships_applied':bool(relationships),
                'reconstruction_backend':table.get('reconstruction_backend','numeric-baselines'),
                'header_paths':table.get('header_structure',{}).get('header_paths'),
                'column_kinds':table.get('column_kinds'),
                'shared_header_text':' '.join(w[4] for w in table['shared_header_words']),
                'acceptance':'mechanical checks; not manual verification of every cell'}}


def apply_visual_fallback(path,pages,diagnostics,model_dir,progress=None,table_backend='native'):
    if table_backend not in {'native','ragflow'}:raise ValueError('Unknown table backend')
    engine=None;events=[];accepted=0;attempted=0
    with pymupdf.open(path) as doc:
        for page in pages:
            n=page['pdf_page'];source=doc[n-1]
            rejected=[d for d in diagnostics if d.get('page')==n and d['kind']=='rejected_degenerate_table']
            protected=[t for t in page['tables'] if rule_table_complete(source,t)]
            missing=missing_table_evidence(source,page['tables'])
            collapsed=[t for t in page['tables'] if len(t['rows'])<=3
                       and sum((c or '').count('\n') for row in t['rows'] for c in row)>=12]
            targets=[d['bbox'] for d in rejected if d.get('bbox')]+[e['bbox'] for e in missing]+[t['bbox'] for t in collapsed]
            from src.ingestion.visual_text_table import text_table_evidence
            text_targets=text_table_evidence(source,page['tables'])
            targets.extend(e['bbox'] for e in text_targets)
            previous=next((p for p in pages if p['pdf_page']==n-1),None)
            prior=previous['tables'][-1] if previous and previous['tables'] else None
            if prior and prior['bbox'][3]>previous['height']*.8:
                # Inspection only: a page-top text fragment may continue a table
                # even when it has no numbers or complete header of its own.
                top=[l for l in page_lines(source) if l['bbox'][1]<source.rect.height*.2
                     and l['bbox'][3]>source.rect.height*.03
                     and not any(compact(l['text'])==compact(m['text']) for m in page['removed_margins'])]
                if top:targets.append([prior['bbox'][0],min(l['bbox'][1] for l in top),prior['bbox'][2],max(l['bbox'][3] for l in top)])
            targets=[b for b in targets if not any(overlap_fraction(b,t['bbox'])>.95 for t in protected)]
            if not targets or not page.get('coordinate_mapping_verified',False):continue
            attempted+=1;start=time.perf_counter()
            if engine is None:engine=DeepDocVisual(model_dir)
            if progress:progress({'stage':'visual_fallback','page':n,'target_count':len(targets)})
            try:detections=engine.detect_page(source)
            except Exception as exc:
                diagnostics.append({'page':n,'kind':'visual_fallback_failed','severity':'review','detail':str(exc)})
                events.append({'page':n,'status':'failed','detail':str(exc)});continue
            for proposal in text_targets:
                if any(overlap_fraction(proposal['bbox'],d['bbox'])>.8 for d in detections):continue
                try:
                    proposed=engine.detect_region(source,proposal['bbox'])
                    if isinstance(proposed,dict):detections.append(proposed)
                except Exception as exc:
                    events.append({'page':n,'status':'region_proposal_failed','bbox':proposal['bbox'],'detail':str(exc)})
            changed=False;seen=[]
            for detection in detections:
                bbox=detection['bbox']
                if not any(overlap_fraction(b,bbox)>.6 or (prior and overlap_fraction(bbox,b)>.6) for b in targets):continue
                if any(overlap_fraction(t['bbox'],bbox)>.05 for t in protected):
                    events.append({'page':n,'bbox':bbox,'status':'kept_complete_rule_table'})
                    continue
                if any(overlap_fraction(bbox,b)>.8 for b in seen):continue
                seen.append(bbox)
                event={'page':n,'bbox':bbox,'detection':detection,'status':'needs_review'}
                try:
                    if table_backend=='ragflow':
                        from src.ingestion.ragflow_table_backend import assemble_official_table,official_record
                        assembled=assemble_official_table(source,detection)
                        issues=list(assembled['issues'])
                    else:
                        native_detection={**detection,'excluded_text_regions':[m['bbox'] for m in page['removed_margins']]}
                        if prior and bbox[1]<source.rect.height*.2 and prior['bbox'][3]>previous['height']*.8:
                            scale=page['width']/previous['width']
                            native_detection['continuation_context']={'column_boundaries':[x*scale for x in prior['column_boundaries']],
                                'previous_fragment_id':prior['block_id']}
                        assembled=assemble_native_table(source,native_detection)
                        issues=acceptance_issues(assembled)
                    bbox=assembled['bbox']
                    overlaps=[t for t in page['tables'] if overlap_fraction(t['bbox'],bbox)>.05]
                    contained=[t for t in overlaps if overlap_fraction(t['bbox'],bbox)>.95]
                    if len(contained)!=len(overlaps):issues.append('partial_overlap_with_rule_table')
                    if len(contained)>1:issues.append('would_merge_separate_rule_tables')
                    event['assembly']=assembled;event['issues']=issues
                    if issues:
                        diagnostics.append({'page':n,'kind':'visual_candidate_needs_review','severity':'review',
                                            'bbox':bbox,'reasons':issues})
                    else:
                        replacement=(official_record(assembled,n,path.name,accepted+1) if table_backend=='ragflow'
                                     else native_record(assembled,n,path.name,accepted+1))
                        page['tables']=[t for t in page['tables'] if t not in contained]
                        accepted+=1
                        page['tables'].append(replacement)
                        changed=True;event['status']='accepted'
                        event['replaced_rule_block_ids']=[t['block_id'] for t in contained]
                        for d in rejected:
                            if d.get('bbox') and overlap_fraction(d['bbox'],bbox)>.95:
                                d['original_kind']=d['kind'];d['kind']='rejected_candidate_resolved_by_visual';d['severity']='info'
                        diagnostics.append({'page':n,'kind':'visual_table_recovered','severity':'info','bbox':bbox,
                                            'rows':len(assembled['rows']),'columns':max(map(len,assembled['rows']),default=0)})
                except Exception as exc:
                    event['issues']=[str(exc)]
                    diagnostics.append({'page':n,'kind':'visual_candidate_needs_review','severity':'review',
                                        'bbox':bbox,'reasons':[str(exc)]})
                events.append(event)
            if changed:
                page['tables'].sort(key=lambda t:(t['bbox'][1],t['bbox'][0]))
                body=[];excluded=0
                for line in page_lines(source):
                    if any(compact(line['text'])==compact(m['text']) and
                           abs(line['bbox'][1]-m['bbox'][1])<1 for m in page['removed_margins']):continue
                    chars=[]
                    for char in line['chars']:
                        a,b,c,d=char['bbox']
                        if any(inside(t['bbox'],(a+c)/2,(b+d)/2) for t in page['tables']):excluded+=1
                        else:chars.append(char['c'])
                    text=''.join(chars).strip()
                    if text:body.append({'doc_name':path.name,'page':n,'chunk_type':'text','bbox':line['bbox'],'content':text})
                page['body']=body;page['excluded_table_characters']=excluded
            events.append({'page':n,'status':'page_finished','elapsed_seconds':time.perf_counter()-start})
    return {'hybrid_version':HYBRID_VERSION,'table_backend':table_backend,'model_revision':REVISION,'attempted_pages':attempted,
            'accepted_tables':accepted,'events':events}

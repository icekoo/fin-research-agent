"""Native-text reconstruction for failed visual tables, independent of grid lines.

Visual predictions are hints. Repeated numeric alignment defines data columns;
header bands define a tree. Every original word is accounted for once. Ambiguous
continuations/columns stay reviewable rather than being filled or concatenated.
"""
from collections import Counter
from statistics import median
import re

NUMBER=re.compile(r'^[（(]?[+\-−]?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?[%％]?[）)]?$')
DASH={'-','—','–','－'}


def text(words):
    return ' '.join(w[4] for w in sorted(words,key=lambda w:(round((w[1]+w[3])/2,1),w[0])))


def compact(s):
    return re.sub(r'\s+','',s or '')


def lines_from_words(words):
    lines=[]
    for w in sorted(words,key=lambda w:((w[1]+w[3])/2,w[0])):
        y=(w[1]+w[3])/2
        if lines and abs(y-lines[-1]['y'])<=2.5:
            lines[-1]['words'].append(w)
        else:lines.append({'y':y,'words':[w]})
    for line in lines:line['words'].sort(key=lambda w:w[0])
    return lines


def tokens(line):
    """Only join detached numeric punctuation, never two ordinary amounts."""
    result=[]
    for w in line['words']:
        if result:
            prev=result[-1];joined=compact(prev['text']+w[4])
            punctuation=(compact(w[4]) in {')','）','%','％'} or prev['text'] in {'(','（','-','−'})
            if punctuation and w[0]-prev['bbox'][2]<=max(3,(w[3]-w[1])*.7) and (NUMBER.fullmatch(joined) or joined in {'(-','（-'}):
                prev['text']=joined;prev['words'].append(w)
                prev['bbox']=[prev['bbox'][0],min(prev['bbox'][1],w[1]),w[2],max(prev['bbox'][3],w[3])]
                continue
        result.append({'text':compact(w[4]),'words':[w],'bbox':list(w[:4])})
    return result


def infer_columns(data_lines,visual_columns,bbox,header_words,min_support=2):
    samples=[]
    for ri,line in enumerate(data_lines):
        for t in tokens(line):
            if NUMBER.fullmatch(t['text']):samples.append((t,ri))
    clusters=[]
    tolerance=max(3,median(w[3]-w[1] for l in data_lines for w in l['words'])*.65)
    for t,ri in sorted(samples,key=lambda p:p[0]['bbox'][2]):
        edge=t['bbox'][2]
        if clusters and abs(edge-median(p[0]['bbox'][2] for p in clusters[-1]))<=tolerance:
            clusters[-1].append((t,ri))
        else:clusters.append([(t,ri)])
    clusters=[c for c in clusters if len({ri for _,ri in c})>=min_support]
    # Enumeration numbers to the left of a following metric label are not a
    # financial data column. An actual note-number column has no metric after it.
    kept=[]
    for c in clusters:
        marker=0
        for t,ri in c:
            right=[u for u in tokens(data_lines[ri]) if u['bbox'][0]>t['bbox'][2]+2]
            if right and not NUMBER.fullmatch(right[0]['text']) and right[0]['text'] not in DASH:marker+=1
        if marker/len(c)<.6:kept.append(c)
    clusters=kept
    if len(clusters)<2:raise ValueError('Insufficient repeated native column evidence')
    cuts=[bbox[0]]
    first_left=min(t['bbox'][0] for t,_ in clusters[0])
    labels=[w for line in data_lines for w in line['words'] if w[2]<=first_left-2 and not NUMBER.fullmatch(compact(w[4])) and compact(w[4]) not in DASH]
    if not labels:raise ValueError('No independently located metric column')
    label_right=max(w[2] for w in labels)
    if first_left-label_right<2:raise ValueError('Metric/data columns overlap')
    cuts.append((label_right+first_left)/2)
    for a,b in zip(clusters,clusters[1:]):
        right=max(t['bbox'][2] for t,_ in a);left=min(t['bbox'][0] for t,_ in b)
        if left-right<1:raise ValueError('Native numeric column boundaries are ambiguous')
        cuts.append((right+left)/2)
    cuts.append(bbox[2])
    edges=[median(t['bbox'][2] for t,_ in c) for c in clusters]
    # A model column with a distinct header but no values may be truly empty.
    # Preserve its physical interval rather than deleting it to match numbers.
    empty_intervals=[]
    for c in visual_columns:
        x0,_,x1,_=c['bbox']
        if x0<cuts[1] or any(x0-2<=e<=x1+2 for e in edges):continue
        ws=[w for w in header_words if x0<=(w[0]+w[2])/2<=x1]
        if ws and x1>x0:
            empty_intervals.append((x0,x1))
    for x0,x1 in empty_intervals:
        # Insert only an interval fully between actual occupied columns.
        overlaps=[i for i,(a,b) in enumerate(zip(cuts,cuts[1:])) if a<x1 and b>x0]
        if len(overlaps)!=1:raise ValueError('Labelled empty column needs geometry review')
        i=overlaps[0]
        if any(x0<=e<=x1 for e in edges):continue
        if any(x0<=(w[0]+w[2])/2<=x1 for l in data_lines for w in l['words']):
            raise ValueError('Text-only data column needs geometry review')
        # The wider inferred bucket contains the blank and its right neighbour.
        if i==0 or not (cuts[i]<=x0<x1<cuts[i+1]):
            raise ValueError('Empty-column interval conflicts with inferred grid')
        cuts[i:i+1]=[x0,x1]
    return cuts,{'reason':'repeated_numeric_right_edges_and_metric_labels',
                 'supporting_rows':len(data_lines),'numeric_right_edges':edges,
                 'preserved_empty_intervals':empty_intervals,'boundaries':cuts}


def assign_column(word,cuts):
    cx=(word[0]+word[2])/2
    for i,(a,b) in enumerate(zip(cuts,cuts[1:])):
        if a<=cx<b:return i
    return 0 if cx<cuts[0] else len(cuts)-2


def build_headers(header_lines,cuts,components,merge_wrapped=False):
    """Bottom-up parent/leaf association; retain raw bands and real word boxes."""
    if not header_lines:raise ValueError('No native header band')
    depth=len(header_lines);width=len(cuts)-1;nodes=[];warnings=[]
    # Adjacent pieces of a date or label remain together within a visual band.
    for ri,line in enumerate(header_lines):
        groups=[]
        for w in line['words']:
            same_column=bool(groups) and assign_column(w,cuts)==assign_column(groups[-1][-1],cuts)
            date_piece=bool(groups) and bool(re.fullmatch(r'[\d年月日./（()）未经审计經審計]+',compact(text(groups[-1])+w[4])))
            if groups and (same_column or date_piece) and w[0]-groups[-1][-1][2]<=max(4,(w[3]-w[1])*.9):groups[-1].append(w)
            else:groups.append([w])
        natural=[assign_column([min(w[0] for w in ws),0,max(w[2] for w in ws),0,''],cuts) for ws in groups]
        assignments=natural
        if len(groups) in {width,width-1} and len(set(natural))<len(natural):
            # Dense leaf bands are assigned jointly in reading order. This
            # prevents a mildly shifted label from stealing its neighbour's slot.
            states={-1:(0,[])}
            for ws in groups:
                left,right=min(w[0] for w in ws),max(w[2] for w in ws);cx=(left+right)/2;next_states={}
                for last,(cost,path) in states.items():
                    for ci,(a,b) in enumerate(zip(cuts,cuts[1:])):
                        if ci<=last:continue
                        overlap=max(0,min(right,b)-max(left,a))/max(1,right-left)
                        distance=min(abs(left-a),abs(right-b),abs(cx-(a+b)/2))/max(1,b-a)
                        candidate=(cost+distance-overlap,path+[ci])
                        if ci not in next_states or candidate[0]<next_states[ci][0]:next_states[ci]=candidate
                states=next_states
            if states:assignments=min(states.values(),key=lambda p:p[0])[1]
        for gi,ws in enumerate(groups):
            box=[min(w[0] for w in ws),min(w[1] for w in ws),max(w[2] for w in ws),max(w[3] for w in ws)]
            node={'id':len(nodes),'row':ri,'text':text(ws),'words':ws,'bbox':box,
                  'columns':[assignments[gi]],'children':[]}
            ci=assignments[gi];overlap=max(0,min(box[2],cuts[ci+1])-max(box[0],cuts[ci]))
            if overlap<.15*(box[2]-box[0]) and min(abs(box[0]-cuts[ci+1]),abs(box[2]-cuts[ci]))>(box[3]-box[1])*.75:
                warnings.append({'kind':'ambiguous_header_alignment','text':node['text'],'column':ci})
            spans=[c['bbox'] for c in components if c['type']=='table spanning cell'
                   and c['bbox'][0]<=(box[0]+box[2])/2<=c['bbox'][2]
                   and c['bbox'][1]<=(box[1]+box[3])/2<=c['bbox'][3]
                   and c['bbox'][3]<=max(w[3] for l in header_lines for w in l['words'])+3]
            for span in sorted(spans,key=lambda b:(b[2]-b[0])*(b[3]-b[1])):
                cs=[i for i,(a,b) in enumerate(zip(cuts,cuts[1:])) if span[0]<=(a+b)/2<=span[2]]
                if len(cs)>1:node['column_hint']=cs;break
            nodes.append(node)
    frontier=[]
    for ri in range(depth-1,-1,-1):
        parents=[n for n in nodes if n['row']==ri]
        owners={n['id']:[] for n in parents}
        fixed=set();claimed=set()
        for parent in parents:
            if parent.get('column_hint'):continue
            own=parent['columns'][0];a,b=cuts[own:own+2]
            pcx=(parent['bbox'][0]+parent['bbox'][2])/2
            tolerance=max(3,(parent['bbox'][3]-parent['bbox'][1])*.7)
            fits=(a-tolerance<=parent['bbox'][0] and parent['bbox'][2]<=b+tolerance
                  and parent['bbox'][2]-parent['bbox'][0]<=(b-a)*1.4)
            aligned=[n for n in frontier if n['columns']==[own] and
                     (abs((n['bbox'][0]+n['bbox'][2])/2-pcx)<=max(2,min(n['bbox'][2]-n['bbox'][0],parent['bbox'][2]-parent['bbox'][0])*.25)
                      or abs(n['bbox'][2]-parent['bbox'][2])<=2
                      or abs(n['bbox'][0]-parent['bbox'][0])<=2)]
            if fits and aligned:
                owners[parent['id']]=aligned;fixed.add(parent['id']);claimed.update(n['id'] for n in aligned)
            elif fits and frontier:
                centers=sorted((n['bbox'][0]+n['bbox'][2])/2 for n in frontier)
                if not (centers[0]+3<pcx<centers[-1]-3):fixed.add(parent['id'])
        eligible=[n for n in parents if n['id'] not in fixed]
        for child in [n for n in frontier if n['id'] not in claimed]:
            eligible_for_child=[n for n in eligible if not n.get('column_hint') or set(child['columns'])<=set(n['column_hint'])]
            if not eligible_for_child:continue
            cx=(child['bbox'][0]+child['bbox'][2])/2
            nearest=min(eligible_for_child,key=lambda n:abs((n['bbox'][0]+n['bbox'][2])/2-cx))
            owners[nearest['id']].append(child)
        consumed=set()
        for parent in parents:
            children=owners[parent['id']];pcx=(parent['bbox'][0]+parent['bbox'][2])/2
            if children:
                centers=[(n['bbox'][0]+n['bbox'][2])/2 for n in children]
                cols=sorted({c for n in children for c in n['columns']})
                own=parent['columns'][0]
                if (cols==list(range(min(cols),max(cols)+1)) and own in cols
                    and ((len(children)>=2 and min(centers)-3<=pcx<=max(centers)+3)
                         or (len(children)==1 and children[0]['columns']==[own]))):
                    parent['columns']=cols;parent['children']=[n['id'] for n in children]
                    consumed.update(parent['children'])
            if parent.get('column_hint'):
                parent['columns']=parent['column_hint']
                parent['children']=[n['id'] for n in children]
                consumed.update(parent['children'])
            elif len(parent['columns'])>1 and 0 in parent['columns']:
                warnings.append({'kind':'ambiguous_header_parent_scope','text':parent['text']})
        frontier=[n for n in frontier if n['id'] not in consumed]+parents
    if merge_wrapped:
        by_id={n['id']:n for n in nodes};removed=set()
        for parent in sorted(nodes,key=lambda n:n['row'],reverse=True):
            if len(parent['columns'])!=1 or len(parent['children'])!=1:continue
            child=by_id[parent['children'][0]]
            if child['columns']!=parent['columns']:continue
            height=max(w[3]-w[1] for w in parent['words'])
            if child['bbox'][1]-parent['bbox'][3]>height*1.8:continue
            parent['text']+='\n'+child['text'];parent['label']=compact(parent['text'])
            parent['words']+=child['words'];parent['children']=child['children']
            parent['bbox']=[min(parent['bbox'][0],child['bbox'][0]),parent['bbox'][1],max(parent['bbox'][2],child['bbox'][2]),child['bbox'][3]]
            parent['wrapped_header']=True;removed.add(child['id'])
        nodes=[n for n in nodes if n['id'] not in removed]
    raw=[[None]*width for _ in range(depth)];cells=[];occupied={}
    by_id={n['id']:n for n in nodes}
    for node in sorted(nodes,key=lambda n:(n['row'],min(n['columns']))):
        r=node['row'];cs=node['columns'];col=min(cs)
        end=min((by_id[i]['row'] for i in node['children']),default=depth)
        rowspan=max(1,end-r)
        for rr in range(r,r+rowspan):
            for cc in cs:
                if (rr,cc) in occupied:warnings.append({'kind':'ambiguous_header_overlap','row':rr,'column':cc})
                occupied[(rr,cc)]=node['id']
        raw[r][col]=node['text']
        cells.append({**node,'column':col,'colspan':len(cs),'rowspan':rowspan})
    paths=[]
    for c in range(width):
        path=[]
        for node in sorted(nodes,key=lambda n:n['row']):
            label=node.get('label',node['text'])
            if c in node['columns'] and compact(label) and label not in path:path.append(label)
        paths.append(path)
    flat=[' / '.join(p) for p in paths];adjustments=[]
    if not flat[0]:
        flat[0]='项目';adjustments.append({'column':0,'original':'','display':'项目'})
    return {'rows':raw,'depth':depth,'cells':cells,'header_paths':paths,
            'headers':flat,'adjustments':adjustments,'warnings':warnings,
            'row_bands':[[min(w[1] for w in l['words']),max(w[3] for w in l['words'])] for l in header_lines]}


def reconstruct_borderless(page,detection):
    original_bbox=list(detection['bbox']);bbox=list(original_bbox)
    excluded=detection.get('excluded_text_regions',[])
    words=[list(w[:5]) for w in page.get_text('words',sort=True)
           if bbox[0]-3<=(w[0]+w[2])/2<=bbox[2]+3 and bbox[1]-3<=(w[1]+w[3])/2<=bbox[3]+3
           and not any(b[0]<=(w[0]+w[2])/2<=b[2] and b[1]<=(w[1]+w[3])/2<=b[3] for b in excluded)]
    lines=lines_from_words(words)
    heights=[w[3]-w[1] for w in words]
    if not heights:raise ValueError('No native words in visual region')
    # Only leading, wide header predictions constrain the first data row.
    # Isolated subtotal/header predictions at the bottom are not header bands.
    header_hints=[c['bbox'] for c in detection['components'] if c['type']=='table column header'
                  and c['bbox'][2]-c['bbox'][0]>(bbox[2]-bbox[0])*.5
                  and c['bbox'][1]<bbox[1]+median(heights)*5]
    hint_end=detection.get('joint_header_end',max((b[3] for b in header_hints),default=None))
    numeric=[]
    for line in lines:
        if hint_end is not None and line['y']<=hint_end:continue
        ts=tokens(line);values=[t for t in ts if NUMBER.fullmatch(t['text'])]
        date_header=(all(re.fullmatch(r'(?:19|20)\d{2}',t['text']) for t in values)
                     or (re.search(r'(?:19|20)\d{2}年',compact(text(line['words'])))
                         and all(t['text'].isdigit() and (int(t['text'])<=31 or 1900<=int(t['text'])<=2100) for t in values)))
        if len(values)>=2 and not date_header:numeric.append(line)
    if len(numeric)<2:raise ValueError('Insufficient native data rows for borderless reconstruction')
    start=numeric[0]['y']
    header_lines=[l for l in lines if l['y']<start-3 and (hint_end is None or l['y']<=hint_end)]
    if not header_lines:raise ValueError('No native header evidence')
    # A large blank gap separates a title/margin from the actual header band.
    # Trim the table bbox too, so those context words remain in the body.
    context=[]
    for i in ([] if 'joint_header_end' in detection else range(len(header_lines)-1,0,-1)):
        height=median(w[3]-w[1] for w in header_lines[i]['words'])
        if header_lines[i]['y']-header_lines[i-1]['y']>max(18,height*2.5):
            context=[w for l in header_lines[:i] for w in l['words']];header_lines=header_lines[i:];break
    if context:
        bbox[1]=min(w[1] for l in header_lines for w in l['words'])-1
        words=[w for w in words if w not in context]
        lines=[l for l in lines if l['y']>=bbox[1]]
    header_words=[w for l in header_lines for w in l['words']]
    body_start=max(l['y'] for l in header_lines)+3
    trailing=next((l['y'] for l in lines if l['y']>=start and re.match(r'^(?:后附.*(?:报表|附注)|注[:：]|资料来源[:：]|数据来源[:：])',compact(text(l['words'])))),None)
    if trailing is not None:
        tail=[w for l in lines if l['y']>=trailing for w in l['words']]
        context.extend(tail);words=[w for w in words if w not in tail]
        lines=[l for l in lines if l['y']<trailing];numeric=[l for l in numeric if l['y']<trailing]
        bbox[3]=max(w[3] for w in words)+1
    visual_cols=[c for c in detection['components'] if c['type']=='table column']
    if detection.get('joint_column_boundaries'):
        cuts=detection['joint_column_boundaries'];event={'reason':'joint_candidate','boundaries':cuts}
    else:cuts,event=infer_columns(numeric,visual_cols,bbox,header_words)
    if hint_end is None:
        while len(header_lines)>1 and all(assign_column(w,cuts)==0 for w in header_lines[-1]['words']):header_lines.pop()
        header_words=[w for l in header_lines for w in l['words']]
        body_start=header_lines[-1]['y']+3
    structure=build_headers(header_lines,cuts,detection['components'],merge_wrapped=detection.get('joint_merge_wrapped',False))
    rows=[];sources=[];roles=[];warnings=list(structure['warnings'])
    height=median(w[3]-w[1] for w in words)
    visual_rows=[c['bbox'] for c in detection['components'] if c['type']=='table row']
    body_lines=[l for l in lines if l['y']>=body_start];pending=[]
    for li,line in enumerate(body_lines):
        buckets=[[] for _ in range(len(cuts)-1)]
        for w in line['words']:buckets[assign_column(w,cuts)].append(w)
        values=[text(ws) for ws in buckets]
        is_data=any(NUMBER.fullmatch(compact(v)) or compact(v) in DASH for v in values[1:])
        if is_data:
            for w in pending:buckets[assign_column(w,cuts)].insert(0,w)
            pending=[];values=[text(ws) for ws in buckets]
            rows.append(values);sources.append(buckets);roles.append('data')
        else:
            # Only attach a continuation when a predicted row encloses exactly
            # this line and the preceding data row, and no other numeric row.
            prev_y=(min(w[1] for cell in sources[-1] for w in cell)+max(w[3] for cell in sources[-1] for w in cell))/2 if sources else None
            bands=[b for b in visual_rows if prev_y is not None and b[1]<=prev_y<=line['y']<=b[3]
                   and sum(b[1]<=l['y']<=b[3] for l in numeric)==1]
            explicit_group=bool(re.match(r'^(?:[一二三四五六七八九十]+[、．.]|[（(][一二三四五六七八九十]+[）)])',compact(values[0])))
            following=body_lines[li+1] if li+1<len(body_lines) else None
            next_metric=[w for w in following['words'] if assign_column(w,cuts)==0] if following else []
            next_data=bool(following) and any(assign_column(w,cuts)>0 and (NUMBER.fullmatch(compact(w[4])) or compact(w[4]) in DASH) for w in following['words'])
            label=compact(values[0]);next_label=compact(text(next_metric))
            open_paren=label.count('(')+label.count('（')>label.count(')')+label.count('）')
            same_next_row=bool(following) and any(b[1]<=line['y']<=following['y']<=b[3]
                         and sum(b[1]<=l['y']<=b[3] for l in numeric)==1 for b in visual_rows)
            prefix=(next_data and not explicit_group and not any(values[1:]) and following['y']-line['y']<=height*1.8
                    and (open_paren or (len(label)>=8 and 0<len(next_label)<=2) or (not next_label and same_next_row)))
            if prefix:
                pending.extend(line['words'])
            elif sources and roles[-1]=='data' and bands and not explicit_group and line['y']-prev_y<=height*2.2:
                for c,ws in enumerate(buckets):
                    sources[-1][c].extend(ws);rows[-1][c]=text(sources[-1][c])
            else:
                rows.append(values);sources.append(buckets)
                indented=(next_metric and buckets[0] and min(w[0] for w in next_metric)-min(w[0] for w in buckets[0])>=height*.5)
                role='group_heading' if values[0] and not any(values[1:]) and (explicit_group or indented or compact(values[0]).endswith(('：',':'))) else 'text_row'
                roles.append(role)
                if role=='text_row':warnings.append({'kind':'ambiguous_text_continuation','y':line['y']})
    assigned=[w for row in sources for cell in row for w in cell]
    covered=header_words+assigned
    coverage=Counter(tuple(w) for w in words)==Counter(tuple(w) for w in covered)
    conflicts=[]
    for ri,row in enumerate(rows):
        for ci,value in enumerate(row[1:],1):
            ts=tokens({'words':sources[ri][ci]})
            if sum(bool(NUMBER.fullmatch(t['text'])) for t in ts)>1 and not any(re.search(r'[A-Za-z\u3400-\u9fff]',t['text']) for t in ts):
                conflicts.append({'row':ri,'column':ci,'text':value})
    data_cells=[rows[i] for i,role in enumerate(roles) if role=='data']
    for ci in range(len(cuts)-1):
        if data_cells and all(not r[ci].strip() for r in data_cells) and not structure['header_paths'][ci]:
            warnings.append({'kind':'all_data_cells_empty_in_visual_column','column_index':ci})
    return {'header':structure['headers'],'rows':rows,'cell_word_sources':sources,
            'header_structure':structure,'row_roles':roles,'column_boundaries':cuts,
            'parent_headers':[{'text':n['text'],'source_word':w,'column_indices':n['columns'],
                               'reason':'native_header_tree'} for n in structure['cells'] if len(n['columns'])>1 for w in n['words']],
            'raw_visual_columns':visual_cols,'normalized_columns':[{'type':'table column','bbox':[a,bbox[1],b,bbox[3]]} for a,b in zip(cuts,cuts[1:])],
            'column_merge_events':[],'column_refinement_events':[event],
            'record_relationships':None,'header_word_sources':[[] for _ in range(len(cuts)-1)],
            'shared_header_words':header_words,'header_display_adjustments':structure['adjustments'],
            'bbox':bbox,'original_detection_bbox':original_bbox,'context_word_sources':context,
            'visual_row_count':len(visual_rows),'row_refinement':'native lines, explicit group rows and constrained continuations',
            'unassigned_words':[] if coverage else words,'native_numeric_token_count':sum(bool(NUMBER.fullmatch(t['text'])) for l in lines if l['y']>=start-3 for t in tokens(l)),
            'numeric_coverage_passed':coverage and not conflicts,'native_text_coverage_passed':coverage,
            'data_cell_number_conflicts':conflicts,'structural_warnings':warnings,
            'reconstruction_backend':'borderless-native-v1','automatic_ingestion_ready':False,'review_required':True}


def reconstruction_issues(table):
    issues=[]
    if not table['numeric_coverage_passed']:issues.append('numeric_coverage_failed')
    if not table['native_text_coverage_passed']:issues.append('text_coverage_failed')
    issues.extend(w['kind'] for w in table['structural_warnings'])
    if table['data_cell_number_conflicts']:issues.append('multiple_numbers_in_one_data_cell')
    required=min(2,len(table['header'])-1)
    if table.get('header_status')!='absent' and sum(bool(h.strip()) for h in table['header'][1:])<required:issues.append('missing_column_headers')
    if not any(compact(r[0]) for r in table['rows']) and not table.get('body_spans'):issues.append('missing_metric_labels')
    return sorted(set(issues))

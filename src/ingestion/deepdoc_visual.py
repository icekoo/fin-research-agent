"""Optional local DeepDoc ONNX adapter; native PDF text, visual structure only.

Inference preprocessing/postprocessing follows RAGFlow v0.20.5 Recognizer and
LayoutRecognizer4YOLOv10. Cell assembly here is project code, not a claim to run
the complete RAGFlow PDF pipeline. Models are downloaded separately, never here.
"""
# ONNX preprocessing/NMS adapted from RAGFlow v0.20.5, Apache-2.0.
# Copyright 2025 The InfiniFlow Authors. Local assembly is project-specific.
from pathlib import Path
import re
from collections import Counter
import numpy as np

REVISION='9c7aa2c730d7a242d7f04cf6109a6a239aefc717'
TSR_LABELS=['table','table column','table row','table column header',
            'table projected row header','table spanning cell']
LAYOUT_LABELS=['title','text','reference','figure','figure caption','table',
               'table caption','table caption','equation','figure caption']


def nms(boxes, threshold):
    kept=[]
    for item in sorted(boxes,key=lambda b:b['score'],reverse=True):
        a=item['bbox']
        def iou(other):
            b=other['bbox']; overlap=max(0,min(a[2],b[2])-max(a[0],b[0]))*max(0,min(a[3],b[3])-max(a[1],b[1]))
            total=(a[2]-a[0])*(a[3]-a[1])+(b[2]-b[0])*(b[3]-b[1])-overlap
            return overlap/max(total,1e-8)
        if not any(b['type']==item['type'] and iou(b)>=threshold for b in kept):kept.append(item)
    return kept


class DeepDocVisual:
    def __init__(self, model_dir):
        import cv2
        import onnxruntime as ort
        self.cv2=cv2
        opts=ort.SessionOptions();opts.intra_op_num_threads=4
        self.sessions={name:ort.InferenceSession(str(Path(model_dir)/(name+'.onnx')),
            sess_options=opts,providers=['CPUExecutionProvider']) for name in ['layout','tsr']}

    def infer(self,image,task,threshold=.2):
        session=self.sessions[task];node=session.get_inputs()[0];hh,ww=node.shape[2:4]
        h,w=image.shape[:2];cv=self.cv2
        image=cv.cvtColor(image,cv.COLOR_BGR2RGB).astype('float32')
        if task=='layout':
            ratio=min(hh/h,ww/w);rw,rh=round(w*ratio),round(h*ratio)
            dx,dy=(ww-rw)/2,(hh-rh)/2
            image=cv.resize(image,(rw,rh),interpolation=cv.INTER_LINEAR)
            image=cv.copyMakeBorder(image,round(dy-.1),round(dy+.1),round(dx-.1),round(dx+.1),cv.BORDER_CONSTANT,value=(114,114,114))
            scale=np.array([w/rw,h/rh,w/rw,h/rh]);offset=np.array([dx,dy,dx,dy])
        else:
            image=cv.resize(image,(ww,hh));scale=np.array([w/ww,h/hh,w/ww,h/hh]);offset=0
        raw=session.run(None,{node.name:(image/255).transpose(2,0,1)[None].astype('float32')})[0]
        boxes=[]
        if task=='layout':
            for row in raw[0]:
                if row[4]<threshold:continue
                box=(row[:4]-offset)*scale
                boxes.append({'type':LAYOUT_LABELS[int(row[5])],'score':float(row[4]),'bbox':box.tolist()})
        else:
            for row in np.squeeze(raw).T:
                score=float(row[4:].max());label=int(row[4:].argmax())
                if score<threshold:continue
                cx,cy,bw,bh=row[:4]
                box=np.array([cx-bw/2,cy-bh/2,cx+bw/2,cy+bh/2])*scale
                boxes.append({'type':TSR_LABELS[label],'score':score,'bbox':box.tolist()})
        return nms(boxes,.45 if task=='layout' else .2)

    def detect_region(self,page,bbox,zoom=3):
        """TSR on a native alignment proposal when page layout missed a table."""
        import pymupdf
        clip=(pymupdf.Rect(bbox)+(-6,-6,6,6)) & page.rect
        pix=page.get_pixmap(matrix=pymupdf.Matrix(zoom,zoom),clip=clip,alpha=False)
        image=np.frombuffer(pix.samples,dtype=np.uint8).reshape(pix.height,pix.width,3)
        items=self.infer(image,'tsr')
        for item in items:
            a,b,c,d=item['bbox'];item['bbox']=[a/zoom+clip.x0,b/zoom+clip.y0,c/zoom+clip.x0,d/zoom+clip.y0]
        return {'bbox':list(clip),'components':items,'layout_score':None,
                'region_source':'native_alignment_proposal_with_visual_tsr'}

    def detect_page(self,page,zoom=3):
        import pymupdf
        pix=page.get_pixmap(matrix=pymupdf.Matrix(zoom,zoom),alpha=False)
        image=np.frombuffer(pix.samples,dtype=np.uint8).reshape(pix.height,pix.width,3)
        layouts=self.infer(image,'layout')
        results=[]
        for layout in layouts:
            if layout['type']!='table':continue
            x0,y0,x1,y1=layout['bbox']
            crop=[max(0,int(x0-10*zoom)),max(0,int(y0-10*zoom)),min(pix.width,int(x1+10*zoom)),min(pix.height,int(y1+10*zoom))]
            items=self.infer(image[crop[1]:crop[3],crop[0]:crop[2]],'tsr')
            for item in items:
                a,b,c,d=item['bbox'];item['bbox']=[(a+crop[0])/zoom,(b+crop[1])/zoom,(c+crop[0])/zoom,(d+crop[1])/zoom]
            results.append({'layout_score':layout['score'],'bbox':[v/zoom for v in layout['bbox']],
                            'components':items})
        return results


def normalize_column_segments(columns, words, data_start, table_bbox, number):
    """Join complementary header/data predictions; never remove a true empty column."""
    groups=[];events=[]
    def support(box):
        return sum(bool(number.fullmatch(w[4])) and (w[1]+w[3])/2>=data_start-3
                   and box[0]<= (w[0]+w[2])/2 <= box[2]
                   and box[1]<= (w[1]+w[3])/2 <= box[3] for w in words)
    for index,item in enumerate(columns):
        box=item['bbox'];joined=False
        for group in groups:
            a=group['bbox'];intersection=max(0,min(a[2],box[2])-max(a[0],box[0]))
            minimum=min(a[2]-a[0],box[2]-box[0])
            vertical=max(0,min(a[3],box[3])-max(a[1],box[1]))
            one_data=(support(a)>=2 and support(box)==0 and box[3]<=data_start+5)
            other_data=(support(box)>=2 and support(a)==0 and a[3]<=data_start+5)
            if (minimum>0 and intersection/minimum>=.8
                and abs((a[0]+a[2]-box[0]-box[2])/2)<=minimum*.25
                and vertical/max(1,min(a[3]-a[1],box[3]-box[1]))<.15
                and (one_data or other_data)):
                group['bbox']=[min(a[0],box[0]),min(a[1],box[1]),max(a[2],box[2]),max(a[3],box[3])]
                group['source_column_indices'].append(index)
                events.append({'reason':'overlapping_x_complementary_header_and_data_segments',
                               'source_column_indices':list(group['source_column_indices'])})
                joined=True;break
        if not joined:groups.append({**item,'bbox':list(box),'source_column_indices':[index]})
    for group in groups:
        a=group['bbox']
        group['normalized_bbox']=[a[0],table_bbox[1],a[2],table_bbox[3]]
    return groups,events


def refine_numeric_columns(columns, data_lines, words, start, bbox, number):
    """Repair missing label columns/unsupported gap columns using native evidence.

    A labelled empty column is not removable. Preserve original predictions and
    record every refinement, rather than treating column count as ground truth.
    """
    counts=Counter(sum(bool(number.fullmatch(w[4])) for w in line['words']) for line in data_lines)
    count,support=counts.most_common(1)[0]
    if count<2 or support<2 or support/len(data_lines)<.6 or len(columns)==count+1:
        return columns,[]
    samples=[];labels=[]
    for line in data_lines:
        nums=sorted([w for w in line['words'] if number.fullmatch(w[4])],key=lambda w:w[0])
        if len(nums)!=count:continue
        left=[w for w in line['words'] if not number.fullmatch(w[4]) and w[2]+3<=nums[0][0]]
        if not left:continue
        samples.append(nums);labels.extend(left)
    if len(samples)<2 or len(samples)/len(data_lines)<.6:
        return columns,[]
    if any(max(row[i][2] for row in samples)-min(row[i][2] for row in samples)>4 for i in range(count)):
        return columns,[]
    centers=[(c['bbox'][0]+c['bbox'][2])/2 for c in columns]
    assign=lambda w:min(range(len(centers)),key=lambda i:abs((w[0]+w[2])/2-centers[i]))
    if len(columns)<count+1:
        mixed=sum(any(assign(label)==assign(nums[0]) for label in labels
                      if abs((label[1]+label[3]-nums[0][1]-nums[0][3])/2)<=3) for nums in samples)
        if mixed<2:return columns,[]
    else:
        data_occupied={assign(w) for line in data_lines for w in line['words']}
        header_occupied={assign(w) for w in words if (w[1]+w[3])/2<start-3}
        unsupported=[i for i in range(len(columns)) if i not in data_occupied|header_occupied]
        if len(unsupported)<len(columns)-(count+1):return columns,[]
    label_right=max(w[2] for w in labels)
    first_left=min(row[0][0] for row in samples)
    if first_left-label_right<6:return columns,[]
    cuts=[bbox[0],(label_right+first_left)/2]
    for i in range(count-1):
        right=max(row[i][2] for row in samples);left=min(row[i+1][0] for row in samples)
        if left-right<4:return columns,[]
        cuts.append((right+left)/2)
    cuts.append(bbox[2])
    refined=[{'type':'table column','bbox':[a,bbox[1],b,bbox[3]],
              'normalized_bbox':[a,bbox[1],b,bbox[3]],'source':'native_label_and_numeric_alignment'}
             for a,b in zip(cuts,cuts[1:])]
    event={'reason':'native_labels_and_repeated_right_aligned_numeric_columns',
           'original_columns':len(columns),'refined_columns':len(refined),'supporting_rows':len(samples),
           'numeric_right_edges':[float(np.median([r[i][2] for r in samples])) for i in range(count)],
           'label_right':label_right,'boundaries':cuts}
    return refined,[event]


def _assemble_numeric_table(page, detection):
    """Use visual columns and native PDF baselines; preserve word provenance.

    Visual rows are retained as evidence, but native numeric baselines refine
    cases where the model groups two metric rows into one. No values are inferred.
    This conservative numeric-table assembler is an experimental fallback.
    """
    columns=sorted((x for x in detection['components'] if x['type']=='table column'),
                   key=lambda x:(x['bbox'][0]+x['bbox'][2])/2)
    if len(columns)<2:
        raise ValueError('Insufficient visual column evidence')
    centers=[(c['bbox'][0]+c['bbox'][2])/2 for c in columns]
    bbox=detection['bbox']
    words=[list(w[:5]) for w in page.get_text('words',sort=True)
           if bbox[0]-3 <= (w[0]+w[2])/2 <= bbox[2]+3
           and bbox[1]-3 <= (w[1]+w[3])/2 <= bbox[3]+3]
    number=re.compile(r'^\(?[+\-]?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?[%％]?\)?$')
    lines=[]
    for word in sorted(words,key=lambda w:((w[1]+w[3])/2,w[0])):
        y=(word[1]+word[3])/2
        if lines and abs(y-lines[-1]['y'])<=3:
            lines[-1]['words'].append(word)
        else:
            lines.append({'y':y,'words':[word]})
    data_lines=[line for line in lines if sum(bool(number.fullmatch(w[4])) for w in line['words'])>=2]
    if len(data_lines)<2:
        raise ValueError('Insufficient native numeric row evidence')
    start=data_lines[0]['y']
    raw_columns=columns
    columns,column_merges=normalize_column_segments(columns,words,start,bbox,number)
    columns,column_refinements=refine_numeric_columns(columns,data_lines,words,start,bbox,number)
    centers=[(c['bbox'][0]+c['bbox'][2])/2 for c in columns]
    header_words=[w for line in lines if line['y']<start-3 for w in line['words']]
    spans=[c['bbox'] for c in detection['components'] if c['type']=='table spanning cell']
    shared=[];header_cells=[[] for _ in columns]
    def column(word):
        return min(range(len(centers)),key=lambda i:abs((word[0]+word[2])/2-centers[i]))
    for word in header_words:
        center=((word[0]+word[2])/2,(word[1]+word[3])/2)
        if any(s[0]<=center[0]<=s[2] and s[1]<=center[1]<=s[3] for s in spans):
            shared.append(word)
        else:
            header_cells[column(word)].append(word)
    # Recover parents above adjacent leaf labels. Preserve the original word
    # once in provenance while rendering its path for each covered leaf column.
    parents=[];parent_words=[]
    leaf_pattern=re.compile(r'^(?:最高|最低|金額|金额|比例|數量|数量|賬面餘額|账面余额|壞賬準備|坏账准备)$')
    leaves=[w for w in header_words if leaf_pattern.fullmatch(w[4])]
    for word in header_words:
        if word in shared or word in leaves:continue
        cx=(word[0]+word[2])/2
        children=[w for w in leaves if word[3]<=w[1]+2 and w[1]-word[3]<=35]
        children.sort(key=lambda w:(w[0]+w[2])/2)
        for left,right in zip(children,children[1:]):
            a,b=column(left),column(right)
            if (b==a+1 and abs(left[1]-right[1])<=3
                and (left[0]+left[2])/2<=cx<=(right[0]+right[2])/2):
                parents.append({'text':word[4],'source_word':word,'column_indices':[a,b],
                                'reason':'native_parent_above_adjacent_leaf_headers'})
                parent_words.append(word)
                for cell in header_cells:
                    if word in cell:cell.remove(word)
                break
    headers=[]
    for i,ws in enumerate(header_cells):
        path=[p['text'] for p in parents if i in p['column_indices']]
        path.extend(w[4] for w in sorted(ws,key=lambda w:(w[1],w[0])))
        headers.append(' / '.join(dict.fromkeys(path)))
    adjustments=[]
    if not headers[0]:
        headers[0]='项目';adjustments.append({'column':0,'original':'','display':'项目'})
    rows=[];cell_sources=[];assigned=[]
    for line in data_lines:
        buckets=[[] for _ in columns]
        for w in line['words']:buckets[column(w)].append(w)
        rows.append([' '.join(w[4] for w in sorted(ws,key=lambda w:w[0])) for ws in buckets])
        cell_sources.append(buckets)
        assigned.extend(line['words'])
    unassigned=[w for line in lines if line['y']>=start-3 and line not in data_lines for w in line['words']]
    from src.ingestion.table_relationships import assemble_shareholder_records
    relationships=assemble_shareholder_records(data_lines,lines,columns,headers,detection['components'],number)
    if relationships is not None:
        rows=relationships['rows'];cell_sources=relationships['cell_word_sources']
        assigned=relationships['assigned_words'];unassigned=relationships['unassigned_words']
    source_numbers=Counter(w[4] for w in words if number.fullmatch(w[4]) and (w[1]+w[3])/2>=start-3)
    output_numbers=Counter(w[4] for w in assigned if number.fullmatch(w[4]))
    coverage=not unassigned and source_numbers==output_numbers
    covered_words=shared+parent_words+[w for ws in header_cells for w in ws]+assigned
    text_coverage=Counter(w[4] for w in words)==Counter(w[4] for w in covered_words)
    empty_columns=[i for i in range(len(columns)) if all(not row[i].strip() for row in rows)]
    return {'header':headers,'rows':rows,'cell_word_sources':cell_sources,
            'parent_headers':parents,'raw_visual_columns':raw_columns,
            'normalized_columns':columns,'column_merge_events':column_merges,
            'column_refinement_events':column_refinements,
            'record_relationships':relationships,
            'header_word_sources':header_cells,'shared_header_words':shared,
            'header_display_adjustments':adjustments,'bbox':bbox,
            'visual_row_count':sum(c['type']=='table row' for c in detection['components']),
            'row_refinement':'native numeric baselines within visual table',
            'unassigned_words':unassigned,'native_numeric_token_count':sum(source_numbers.values()),
            'numeric_coverage_passed':coverage,
            'native_text_coverage_passed':text_coverage,
            'structural_warnings':[{'kind':'all_data_cells_empty_in_visual_column','column_index':i}
                                   for i in empty_columns]+(relationships['relationship_warnings'] if relationships else []),
            'automatic_ingestion_ready':False,
            'review_required':True}


def assemble_native_table(page,detection):
    """Keep successful legacy results; try structure reconstruction on failures.

    An already-complete numeric table changes only when its data mapping is
    identical and the new representation adds an explicit multi-column header.
    """
    from src.ingestion.borderless_table import reconstruct_borderless,reconstruction_issues
    from src.ingestion.joint_table_candidates import NativeTextView,recover_joint_candidates
    page=NativeTextView(page,detection.get('excluded_text_regions',[]))
    old=None;old_error=None
    try:old=_assemble_numeric_table(page,detection)
    except ValueError as exc:old_error=exc
    complete=bool(old and old['numeric_coverage_passed'] and old['native_text_coverage_passed'] and not old['structural_warnings'])
    try:
        new=reconstruct_borderless(page,detection)
        issues=reconstruction_issues(new)
        if not issues:
            if not complete:return new
            clean=lambda rows:[[re.sub(r'\s+','',v or '') for v in r] for r in rows]
            new_data=[r for role,r in zip(new['row_roles'],new['rows']) if role=='data']
            if (clean(old['rows'])==clean(new_data)
                and any(c['colspan']>1 for c in new['header_structure']['cells'])):return new
        if old is not None:old['borderless_attempt']={'issues':issues}
    except ValueError as exc:
        if old is not None:old['borderless_attempt']={'issues':[str(exc)]}
    if not complete:
        try:return recover_joint_candidates(page,detection)
        except ValueError as exc:
            if old is not None:old['joint_candidate_attempt']={'issues':[str(exc)]}
        from src.ingestion.visual_text_table import recover_visual_grid
        try:
            structured=recover_visual_grid(page,detection)
            issues=reconstruction_issues(structured)
            if not issues:return structured
            if old is not None:old['visual_grid_attempt']={'issues':issues}
            else:old_error=ValueError('Visual structure: '+', '.join(issues))
        except ValueError as exc:
            if old is not None:old['visual_grid_attempt']={'issues':[str(exc)]}
            else:old_error=exc
    if old is not None:return old
    raise old_error

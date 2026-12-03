"""Bounded column/header hypotheses for failed native financial tables.

No page-specific geometry or values. Candidates retain model spans and raw text;
hard completeness/topology checks precede ranking. Different valid cell maps
remain ambiguous instead of selecting the candidate with most columns.
"""
from statistics import median
import copy
import re
from src.ingestion.borderless_table import (NUMBER,compact,text,lines_from_words,tokens,
    infer_columns,reconstruct_borderless,reconstruction_issues,assign_column)


class NativeTextView:
    """Apply confirmed margin exclusions consistently in every native adapter."""
    def __init__(self,page,excluded):self.page,self.excluded=page,excluded
    def __getattr__(self,name):return getattr(self.page,name)
    def get_text(self,*args,**kwargs):
        result=self.page.get_text(*args,**kwargs)
        if (args and args[0]=='words') or kwargs.get('option')=='words':
            return [w for w in result if not any(b[0]<=(w[0]+w[2])/2<=b[2] and b[1]<=(w[1]+w[3])/2<=b[3] for b in self.excluded)]
        return result


def recover_joint_candidates(page,detection):
    box=detection['bbox']
    words=[list(w[:5]) for w in page.get_text('words',sort=True)
           if box[0]-3<=(w[0]+w[2])/2<=box[2]+3 and box[1]-3<=(w[1]+w[3])/2<=box[3]+3]
    lines=lines_from_words(words)
    if not words:raise ValueError('No native words for joint candidates')
    height=median(w[3]-w[1] for w in words)
    def data_line(line):
        vals=[t['text'] for t in tokens(line) if NUMBER.fullmatch(t['text'])]
        return len(vals)>=2 and not all(re.fullmatch(r'(?:19|20)\d{2}',v) for v in vals) and not re.search(r'(?:19|20)\d{2}年',compact(text(line['words'])))
    data=[l for l in lines if data_line(l)]
    if len(data)<2:raise ValueError('No repeated data evidence for joint candidates')
    leading=[l for l in lines if l['y']<data[0]['y']-3]
    # This branch is deliberately scoped to supported period/note headers.
    # Arbitrary multi-level/text tables keep using the general visual adapter.
    period=[l for l in leading if len(re.findall(r'(?:19|20)\d{2}',compact(text(l['words']))))>=2]
    if not period:raise ValueError('No supported period header hypothesis')
    top=period[-1]['y'];heads=[l for l in leading if top-height*5<=l['y']<=top]
    # Earlier parent bands require actual model spanning evidence, not proximity.
    spans=[c['bbox'] for c in detection['components'] if c['type']=='table spanning cell' and c['bbox'][3]<=top+height]
    heads=[l for l in heads if l['y']==top or any(b[1]<=l['y']<=b[3] for b in spans)]
    for l in leading:
        value=compact(text(l['words']))
        if top<l['y']<=top+height*2 and re.fullmatch(r'[（(].+[）)]',value):heads.append(l)
    end=max(w[3] for l in heads for w in l['words']);start=min(w[1] for l in heads for w in l['words'])
    context=[]
    for line in lines:
        preceding=[w for w in line['words'] if w[3]<start-1]
        if not preceding:continue
        label=compact(text(preceding))
        # Explicit numbered table captions describe the whole table rather
        # than allocating a subset of columns. Keep source words as context;
        # unknown parent labels still block this candidate.
        caption=bool(re.fullmatch(r'(?:[\d一二三四五六七八九十]+[、．.]|表[\d一二三四五六七八九十]+[:：]?).{1,60}(?:表|清单|明细)(?:[（(]续[）)])?',label))
        if not caption:
            raise ValueError('Unresolved text above period header; do not discard a possible parent band')
        context.extend(preceding)
    header_words=[w for l in heads for w in l['words']]
    hypotheses=[]
    # Original visual columns plus two independent native alignment hypotheses.
    cols=sorted([c['bbox'] for c in detection['components'] if c['type']=='table column'],key=lambda b:b[0])
    if len(cols)>=2 and all(a[2]<=b[0]+2 for a,b in zip(cols,cols[1:])):
        hypotheses.append(('model_columns',[box[0]]+[(a[2]+b[0])/2 for a,b in zip(cols,cols[1:])]+[box[2]]))
    for support in (2,1):
        try:
            cuts,_=infer_columns(data,[],box,header_words,min_support=support)
            hypotheses.append((f'native_support_{support}',cuts))
        except ValueError:pass
    attempts=[];valid=[];seen=set()
    for name,cuts in hypotheses:
        key=tuple(round(v,2) for v in cuts)
        if key in seen:continue
        seen.add(key);item={'name':name,'column_boundaries':cuts}
        try:
            d=copy.deepcopy(detection);d.update(joint_header_end=end,joint_column_boundaries=cuts,joint_merge_wrapped=True)
            d['bbox']=[box[0],start-1,box[2],box[3]]
            result=reconstruct_borderless(page,d);issues=reconstruction_issues(result)
            # A newly proposed sparse column needs a native header in that slot.
            for col in range(1,len(cuts)-1):
                occupied=sum(any(NUMBER.fullmatch(t['text']) and assign_column(t['bbox']+[''],cuts)==col for t in tokens(l)) for l in data)
                if occupied<2 and not result['header_structure']['header_paths'][col]:issues.append('unsupported_sparse_column')
            item.update(issues=sorted(set(issues)),header_paths=result['header_structure']['header_paths'])
            if not issues:
                result['joint_candidate_name']=name
                valid.append(result)
        except ValueError as exc:item['issues']=[str(exc)]
        attempts.append(item)
    if not valid:raise ValueError('Joint candidates rejected: '+str(attempts))
    def signature(t):
        return ([[compact(v) for v in row] for row in t['rows']],t['header_structure']['header_paths'])
    if any(signature(t)!=signature(valid[0]) for t in valid[1:]):
        raise ValueError('Conflicting valid joint candidates: '+str(attempts))
    result=valid[0];result['joint_candidate_validation']={'attempts':attempts,'decision':'unique_valid_cell_mapping',
        'scope':'period-header hypotheses; model spans retained; no financial values inferred'}
    result.setdefault('context_word_sources',[]).extend(context)
    result['table_context']=[{'role':'whole_table_caption','text':text(line['words']),
                            'source_words':line['words']} for line in lines_from_words(context)]
    result['column_refinement_events'].append(result['joint_candidate_validation'])
    return result

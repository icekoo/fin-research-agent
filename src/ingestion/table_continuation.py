"""Context-aware continuation policy only for explicitly borderless fragments.

Grid/unknown tables retain the existing prose-break rule. This module never
rewrites source text or guesses cell contents from page-top paragraphs.
"""
import re


def clean(value):
    return re.sub(r'\s+','',value or '')


def title_key(value):
    text=clean(value)
    text=re.sub(r'(?:[（(](?:续|续表|接上页|续上页)[）)]|续表)$','',text)
    return re.sub(r'^(?:第[一二三四五六七八九十\d]+[章节]|[一二三四五六七八九十\d]+[、．.])','',text)


def is_borderless(table):
    # An explicit grid marker wins. A model-produced table is not automatically
    # assumed borderless: the reconstruction backend must identify that path.
    style=table.get('border_style')
    if style is not None:return style=='borderless'
    # A horizontal-rule recovery strategy alone does not establish border type;
    # historical rule tables keep their original policy until explicitly tagged.
    return table.get('visual_validation',{}).get('reconstruction_backend') in {'borderless-native-v1','visual-grid-native-v1'}


def borderless_pair(a,b):
    return is_borderless(a) and is_borderless(b)


def borderless_aligned(a,b,page_a,page_b):
    if not borderless_pair(a,b) or page_b['pdf_page']!=page_a['pdf_page']+1:return False
    if a['bbox'][3]<page_a['height']*.8 or b['bbox'][1]>page_b['height']*.2:return False
    xs,ys=a.get('column_boundaries',[]),b.get('column_boundaries',[])
    if len(xs)<3 or len(xs)!=len(ys) or len(a['rows'][0])!=len(b['rows'][0]):return False
    aw,bw=xs[-1]-xs[0],ys[-1]-ys[0]
    if min(aw,bw)<=0:return False
    if abs(aw/page_a['width']-bw/page_b['width'])>.08:return False
    if abs(xs[0]/page_a['width']-ys[0]/page_b['width'])>.03:return False
    x=[(v-xs[0])/aw for v in xs];y=[(v-ys[0])/bw for v in ys]
    smallest=min(v-u for cuts in (x,y) for u,v in zip(cuts,cuts[1:]))
    tolerance=min(.03,max(.008,smallest*.25))
    return all(abs(u-v)<=tolerance for u,v in zip(x,y))


def header_rows(table):
    from src.ingestion.table_structure import analyze_table
    depth=table.get('header_row_count')
    if depth is None:depth=analyze_table(table)['header_depth']
    return [[clean(c) for c in row] for row in table['rows'][:depth]]


def known_headers(candidate):
    return [[clean(c) for c in r['cells']] for r in candidate['rows'] if r['is_header']]


def context_blocks(a,b,page_a,page_b):
    return [dict(block,context_side=side,context_page=page['pdf_page'])
            for side,page,blocks in [
                ('previous_tail',page_a,[v for v in page_a['body'] if v['bbox'][1]>=a['bbox'][3]]),
                ('next_prefix',page_b,[v for v in page_b['body'] if v['bbox'][3]<=b['bbox'][1]])]
            for block in sorted(blocks,key=lambda v:(v['bbox'][1],v['bbox'][0])) if clean(block['content'])]


def classify_context(block,a,b,candidate):
    value=clean(block['content']);key=title_key(value)
    old_title=title_key(candidate.get('table_title'))
    headers=known_headers(candidate)
    header_labels={c for row in headers for c in row if c}
    header_labels.update(''.join(row) for row in headers)
    header_labels.update(clean(part) for row in candidate['rows'] if row['is_header']
                         for value in row['cells'] for part in (value or '').splitlines() if clean(part))
    groups={clean(r['cells'][0]) for r in candidate['rows'] if r.get('row_role')=='group_heading'}
    role='unknown';evidence=[];col=None
    if re.match(r'^单位[:：]',value):role='unit';evidence=['explicit_unit_label']
    elif value in {'续表','（续）','(续)','续上表','接上表','接上页'}:
        role='continuation_marker';evidence=['explicit_continuation_marker']
    elif value in header_labels:
        role='repeated_header';evidence=['matches_known_header_text']
    elif value in groups:
        role='group_heading';evidence=['matches_existing_table_group']
    elif old_title and key==old_title:
        role='continuation_marker' if key!=value else 'repeated_title'
        evidence=['same_normalized_table_title']
    else:
        # Only an explicit distinct table caption is a hard boundary. A generic
        # numbered heading may instead be a group inside the same table.
        numbered=bool(re.match(r'^(?:[一二三四五六七八九十\d]+[、．.]|第.+[章节])',value))
        explicit_caption=bool(re.match(r'^表[\d一二三四五六七八九十]+',value)
                              or (numbered and re.search(r'(?:表|清单|明细)[（(续表）)]*$',value)))
        if explicit_caption and (not old_title or key!=old_title):
            role='new_table_title';evidence=['distinct_explicit_table_caption']
        elif numbered:role='possible_group_or_title';evidence=['numbered_text_without_confirmed_role']
        else:
            # Strong punctuation/position evidence still only proposes a cell
            # relationship. Record-level joining needs a separate decision.
            last=candidate['rows'][-1]['cells']
            xs=b.get('column_boundaries',[]);cx=(block['bbox'][0]+block['bbox'][2])/2
            col=next((i for i,(x,y) in enumerate(zip(xs,xs[1:])) if x<=cx<=y),None)
            if col is not None and col<len(last):
                prior=clean(last[col]);opened=prior.count('(')+prior.count('（')>prior.count(')')+prior.count('）')
                if opened and re.search(r'[）)]',value):
                    role='possible_cell_continuation';evidence=['same_column_and_unclosed_parenthesis']
    return {'role':role,'content':block['content'],'page':block['context_page'],
            'side':block['context_side'],'bbox':list(block['bbox']),
            'block_id':block.get('block_id'),'evidence':evidence,'column':col}


def header_signature(table):
    from src.ingestion.table_structure import analyze_table
    if not header_rows(table):return []
    return [clean(''.join(p)).translate(str.maketrans({'（':'(', '）':')'})) for p in analyze_table(table)['header_paths']]


def prior_signature(candidate):
    for f in reversed(candidate.get('structure_fragments',[])):
        if f.get('header_depth'):
            return [clean(''.join(p)).translate(str.maketrans({'（':'(', '）':')'})) for p in f['header_paths']]
    rows=known_headers(candidate)
    return [''.join(r[c] for r in rows) for c in range(len(rows[0]))] if rows else []


def closes_previous(prior,incoming):
    pairs=[('(',')'),('（','）'),('[',']'),('【','】')]
    return any(prior.count(a)>prior.count(b) and b in incoming
               and (prior+incoming).count(a)==(prior+incoming).count(b) for a,b in pairs)


def record_continuation(candidate,b,header_count):
    if not candidate['rows'] or header_count>=len(b['rows']):return []
    old=candidate['rows'][-1]
    if old['is_header'] or old.get('row_role')=='group_heading':return []
    before=old['cells'];after=b['rows'][header_count]
    if len(before)!=len(after):return []
    certain={i for i,(a,z) in enumerate(zip(before,after)) if clean(a) and clean(z) and closes_previous(a,z)}
    if not certain:return []
    identity=bool(clean(before[0]) and clean(before[0])==clean(after[0]))
    actions=[]
    for i,(a,z) in enumerate(zip(before,after)):
        if not clean(z):continue
        if i in certain:action='append_text'
        elif identity and clean(a)==clean(z):action='repeat_value'
        elif identity and not clean(a):action='fill_from_continuation'
        else:return []
        actions.append({'column':i,'action':action})
    return actions


def assess_continuation(a,b,page_a,page_b,candidate):
    roles=[classify_context(v,a,b,candidate) for v in context_blocks(a,b,page_a,page_b)]
    base={'text_roles':roles,'policy':'borderless-context-v2','header_count':0,'record_actions':[],'context_cell_actions':[]}
    def result(verdict,reason,**extra):return {**base,'verdict':verdict,'reason':reason,**extra}
    if any(v['role']=='new_table_title' for v in roles):return result('new_table','distinct_table_title')
    if candidate.get('unit') and b.get('unit') and clean(candidate['unit'])!=clean(b['unit']):
        return result('new_table','conflicting_units')
    if not borderless_aligned(a,b,page_a,page_b):return result('uncertain','incompatible_borderless_geometry')
    old=prior_signature(candidate);new=header_signature(b);hc=len(header_rows(b))
    matching=False
    if old and new:
        comparable=[(x,z) for x,z in zip(old,new) if x and z]
        matching=(len(old)==len(new) and len(comparable)>=2 and all(x==z or x.endswith(z) for x,z in comparable))
        if not matching:return result('new_table','different_header_structure')
    context_actions=[]
    unresolved=[]
    for v in roles:
        if v['role']=='possible_cell_continuation':
            col=v['column'];xs=b['column_boundaries'];prior=candidate['rows'][-1]['cells'][col]
            inside=xs[col]-3<=v['bbox'][0] and v['bbox'][2]<=xs[col+1]+3
            if v['block_id'] and inside and v['side']=='next_prefix' and closes_previous(prior,v['content']):
                context_actions.append({'column':col,'block_id':v['block_id'],'content':v['content'],
                                        'page':v['page'],'bbox':v['bbox']})
            else:unresolved.append(v)
        elif v['role'] in {'unknown','possible_group_or_title'}:unresolved.append(v)
    if unresolved:return result('uncertain','unresolved_intervening_text_role')
    actions=record_continuation(candidate,b,hc)
    extra={'header_count':hc,'context_cell_actions':context_actions,'record_actions':actions}
    if actions and old:return result('continue','confirmed_record_cell_continuation',mode='split_record',**extra)
    if matching:return result('continue','matching_header_structure',mode='repeated_header',**extra)
    positive=bool(context_actions) or any(v['role'] in {'continuation_marker','repeated_title'} for v in roles)
    if positive and old and not new:
        # Check per-column types; absence of digits is valid evidence for text
        # tables, but a switch from numeric to text in several columns is not.
        def kind(v):
            s=clean(v)
            return None if not s or s in {'-','—','--'} else 'number' if re.fullmatch(r'[()（）+\-\d,.%％]+',s) else 'text'
        previous=[r['cells'] for r in candidate['rows'] if not r['is_header']][-3:]
        incoming=b['rows'][:3]
        if previous:
            for c in range(len(incoming[0])):
                left={kind(r[c]) for r in previous}-{None};right={kind(r[c]) for r in incoming}-{None}
                if left and right and left.isdisjoint(right):return result('uncertain','incompatible_column_content')
            return result('continue','explicit_continuation_with_compatible_columns',mode='continuous_rows',**extra)
    return result('uncertain','insufficient_continuation_evidence')

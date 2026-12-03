"""Conservative record/cell/group relations for unruled shareholder tables.

Never fill blank identity cells just because a previous name exists. Numeric
anchors remain distinct records; ambiguous groups block automatic acceptance.
"""
import copy
import re


def identity_balance(words):
    text=''.join(w[4] for w in words)
    return sum(text.count(c) for c in '(（')-sum(text.count(c) for c in ')）')


def assemble_shareholder_records(data_lines, lines, columns, headers, components, number):
    share_class=any(re.search(r'股份類別|股份类别',h) for h in headers)
    named_profile=(any(re.search(r'權益性質|权益性质',h) for h in headers)
                   and any(re.search(r'姓名|名稱|名称',h) for h in headers))
    # Continued tables may repeat only the right-hand headings. The combination
    # of share class, quantity/nature and two percentage columns is still a
    # specific profile; it does not import an identity from the previous page.
    continued_profile=(sum(bool(re.search(r'百分比',h)) for h in headers)>=2
                       and any(re.search(r'股份數量|股份数量',h) for h in headers))
    eligible=share_class and (named_profile or continued_profile)
    if not eligible:return None
    centers=[(c['bbox'][0]+c['bbox'][2])/2 for c in columns]
    def col(word):
        x=(word[0]+word[2])/2
        inside=[i for i,c in enumerate(columns) if c['bbox'][0]-.5<=x<=c['bbox'][2]+.5]
        return min(inside or range(len(centers)),key=lambda i:abs(x-centers[i]))
    ys=[line['y'] for line in data_lines]
    cells=[[[] for _ in columns] for _ in data_lines]
    for ri,line in enumerate(data_lines):
        for word in line['words']:cells[ri][col(word)].append(word)
    anchor_cells=copy.deepcopy(cells)
    spans=[c['bbox'] for c in components if c['type']=='table spanning cell']
    def span_proof(a,b):
        return any(s[0]-2<=centers[0]<=s[2]+2 and s[1]-2<=ys[a]<=s[3]+2
                   and s[1]-2<=ys[b]<=s[3]+2 for s in spans)
    links=[];unassigned=[];warnings=[]
    if continued_profile and not named_profile:
        warnings.append({'kind':'continued_header_context_required',
                         'column_indices':[i for i,h in enumerate(headers) if not h or (i==0 and h=='项目')]})
    for line in lines:
        if line['y']<ys[0]-3 or line in data_lines:continue
        for word in sorted(line['words'],key=lambda w:w[0]):
            ci=col(word);y=(word[1]+word[3])/2
            previous=[i for i,anchor in enumerate(ys) if anchor<y-3]
            if not previous:
                unassigned.append(word);continue
            ri=previous[-1]
            # A new numeric anchor is a hard boundary. Unanchored numbers are
            # not silently attached; they may indicate a missed data record.
            if number.fullmatch(word[4]) or y-ys[ri]>30:
                unassigned.append(word);continue
            existing=cells[ri][ci]
            if re.match(r'^(?:註|注|Note)[:：]?',word[4],re.I):
                unassigned.append(word);continue
            if ci==0:
                text=word[4]
                reason=('open_parenthesis_name_continuation' if identity_balance(existing)>0 else
                        'parenthesized_name_continuation' if text.startswith(('(','（')) else
                        'visual_spanning_identity_cell' if span_proof(ri,ri) and existing else None)
                # A separate Chinese company/person name must not be pulled
                # backward simply because it lies between numeric baselines.
                if re.search(r'[\u4e00-\u9fff]',text) and not text.startswith(('(','（')):
                    reason=None
            else:
                annotation=bool(re.fullmatch(r'[（(](?:好倉|淡倉|好仓|淡仓)[）)]',word[4]))
                numeric_header=bool(re.search(r'百分比|比例|比率',headers[ci]))
                reason=('position_annotation_below_quantity' if annotation and existing else
                        'text_cell_continuation_in_record_band' if existing and not numeric_header
                        and not any(number.fullmatch(w[4]) for w in existing) else None)
            if reason:
                cells[ri][ci].append(word)
                links.append({'record_index':ri,'column_index':ci,'source_word':word,
                              'anchor_y':ys[ri],'reason':reason,'next_anchor_is_boundary':True})
            else:
                unassigned.append(word)
                warnings.append({'kind':'ambiguous_cell_continuation','bbox':word[:4],
                                 'text':word[4],'candidate_record_index':ri,'column_index':ci})
    groups=[];refs=[None]*len(cells);pending=[]
    for ri,row in enumerate(cells):
        name=sorted(row[0],key=lambda w:(w[1],w[0]))
        previous_group=groups[-1] if groups else None
        if name and previous_group and identity_balance(previous_group['identity_words'])>0:
            latin_continuation=not re.search(r'[\u4e00-\u9fff]',''.join(w[4] for w in name))
            closes_name=(identity_balance(previous_group['identity_words']+name)==0)
            adjacent_record=(previous_group['record_indices'][-1]==ri-1)
            if latin_continuation and closes_name and adjacent_record:
                previous_group['record_indices'].append(ri);previous_group['identity_words'].extend(name)
                previous_group['evidence'].append({'record_index':ri,'reason':'balanced_name_continues_across_numeric_record'})
                refs[ri]=previous_group['group_id'];continue
        if name:
            group={'group_id':f'g{len(groups)+1:03}','identity_words':list(name),'record_indices':[ri],
                   'status':'confirmed_from_native_identity','evidence':[{'record_index':ri,'reason':'explicit_native_identity'}]}
            groups.append(group);refs[ri]=group['group_id']
        elif previous_group and span_proof(previous_group['record_indices'][0],ri):
            previous_group['record_indices'].append(ri);refs[ri]=previous_group['group_id']
            previous_group['evidence'].append({'record_index':ri,'reason':'visual_span_covers_identity_and_records'})
        else:
            # Proposal only: never manufacture an inherited identity in data.
            item={'record_index':ri,'candidate_group_id':previous_group['group_id'] if previous_group else None,
                  'reason':'blank_identity_without_span_or_name_continuation_proof'}
            pending.append(item);warnings.append({'kind':'ambiguous_record_group',**item})
    for group in groups:
        indices=group['record_indices'];first=indices[0]
        group['identity_text']='\n'.join(' '.join(w[4] for w in line) for line in _word_lines(group['identity_words']))
        if identity_balance(group['identity_words'])!=0:
            warnings.append({'kind':'unbalanced_multiline_identity','group_id':group['group_id']})
        cells[first][0]=list(group['identity_words'])
        for ri in indices[1:]:cells[ri][0]=[]
    rows=[['\n'.join(' '.join(w[4] for w in line) for line in _word_lines(cell)) for cell in row] for row in cells]
    return {'rows':rows,'cell_word_sources':cells,'assigned_words':[w for row in cells for cell in row for w in cell],
            'unassigned_words':unassigned,'continuation_links':links,'record_groups':groups,
            'record_group_refs':refs,'pending_group_links':pending,'relationship_warnings':warnings,
            'native_anchor_cell_sources':anchor_cells,
            'cross_page_group_policy':'not inherited; requires a separate explicit link'}


def _word_lines(words):
    result=[]
    for word in sorted(words,key=lambda w:((w[1]+w[3])/2,w[0])):
        if result and abs((word[1]+word[3])/2-(result[-1][0][1]+result[-1][0][3])/2)<=3:
            result[-1].append(word)
        else:result.append([word])
    return [sorted(line,key=lambda w:w[0]) for line in result]

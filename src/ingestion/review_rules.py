"""Evidence-based missing-table hints, separate from parser success statistics."""
import re

REVIEW_RULE_VERSION = 'structure-evidence-v1'
NUMBER = re.compile(r'^[+\-（(]?(?:\d{1,3}(?:,\d{3})+|\d+)\.\d+[%％)）]?$')


def missing_table_evidence(page, parsed_tables):
    """Require repeated numeric column alignment outside known tables.

    A numeric prose paragraph alone is not evidence of a missing table. The
    hints are for manual review, never automatic proof of extraction failure.
    """
    words = page.get_text('words', sort=True)
    numbers = []
    for word in words:
        x0,y0,x1,y1,text = word[:5]
        if not NUMBER.fullmatch(text) or y0<page.rect.height*.08 or y1>page.rect.height*.93:
            continue
        if any(t['bbox'][0]-1 <= (x0+x1)/2 <= t['bbox'][2]+1
               and t['bbox'][1]-1 <= (y0+y1)/2 <= t['bbox'][3]+1 for t in parsed_tables):
            continue
        numbers.append(word)
    rows=[]
    for word in sorted(numbers,key=lambda w:(w[1],w[0])):
        if rows and abs((word[1]+word[3])/2-rows[-1][0])<=3:
            rows[-1][1].append(word)
        else:
            rows.append(((word[1]+word[3])/2,[word]))
    eligible=[(y,ws) for y,ws in rows if len(ws)>=2]
    # Numeric amounts must repeatedly end at the same column coordinates.
    columns=[]
    for ri,(_,ws) in enumerate(eligible):
        for word in ws:
            col=next((c for c in columns if abs(c['x']-word[2])<=3),None)
            if col is None:
                col={'x':word[2],'rows':set()};columns.append(col)
            col['rows'].add(ri)
    matched=set()
    for i,a in enumerate(columns):
        for b in columns[i+1:]:
            common=sorted(a['rows'] & b['rows'])
            if abs(a['x']-b['x'])<20 or len(common)<3:
                continue
            # Do not combine isolated numbers scattered through a prose page.
            run=[]
            for ri in common:
                if run and eligible[ri][0]-eligible[run[-1]][0]>45:
                    if len(run)>=3:matched.update(run)
                    run=[]
                run.append(ri)
            if len(run)>=3:matched.update(run)
    if not matched:
        return []
    selected=[w for ri in sorted(matched) for w in eligible[ri][1]]
    return [{'reason':'at_least_two_aligned_numeric_columns_across_three_nearby_rows',
             'bbox':[min(w[0] for w in selected),min(w[1] for w in selected),
                     max(w[2] for w in selected),max(w[3] for w in selected)],
             'matched_row_count':len(matched),'numeric_examples':[w[4] for w in selected[:8]],
             'rule_version':REVIEW_RULE_VERSION}]

"""Rule-based cell topology and header paths, inspired by DeepDoc's outputs.

This does not load DeepDoc's visual model. Unknown geometry stays unknown;
empty data cells are never forward-filled or converted to zero.
"""
import html
import re


def clean(value):
    return re.sub(r'\s+', '', value or '')


def header_depth(rows, header_fragment=False):
    if header_fragment:
        return len(rows)
    count = 0
    labels = r'项目|指标|科目|类别|账龄|名称|序号|余额|金额|比例|损失率|准备|价值|本期|上期|年度|季度|期初|期末|说明|进展|目标|影响|研发'
    first = [clean(c) for c in rows[0] if clean(c)] if rows else []
    # A key/value information table is not a header band merely because its
    # left-hand labels contain 名称/年度. Require multiple label cells.
    if (sum(bool(re.search(labels,c)) for c in first)<2
            and not (len(first)==1 and len(first[0])<=16 and re.search(labels,first[0]))):
        return 0
    for row in rows[:6]:
        cells = [clean(c) for c in row if clean(c)]
        # Actual amounts/ratios terminate the header band. Years remain labels.
        if not cells or any(re.fullmatch(r'[()（）+\-\d,.%％]+', c)
                            and not re.fullmatch(r'(?:19|20)\d{2}', c) for c in cells):
            break
        if any(len(c) > 60 for c in cells) or not any(re.search(labels, c) for c in cells):
            break
        count += 1
    return count


def analyze_table(table):
    rows = table['rows']
    width = max((len(r) for r in rows), default=0)
    xs = table.get('column_boundaries', [])
    rb = table.get('row_bboxes', [])
    boxes = table.get('row_cell_bboxes', [])
    depth = table.get('header_row_count',header_depth(rows, table.get('header_fragment', False)))
    cells, owners = [], {}
    geometry_ok = len(xs) == width+1 and len(rb) == len(rows)
    # pdfplumber's row bbox can include a cell spanning several rows, so its
    # midpoint is not the midpoint of the actual grid row.
    row_tops = [min((b[1] for b in line if b), default=rb[i][1] if i<len(rb) else table['bbox'][1])
                for i,line in enumerate(boxes)]
    row_bands = [(top,row_tops[i+1] if i+1<len(row_tops) else table['bbox'][3])
                 for i,top in enumerate(row_tops)]
    geometry_ok &= len(row_bands)==len(rows) and all(b>a for a,b in row_bands)
    for ri,row in enumerate(rows):
        line = []
        for ci in range(width):
            raw = row[ci] if ci < len(row) else None
            box = boxes[ri][ci] if ri<len(boxes) and ci<len(boxes[ri]) else None
            item = {'row_index':ri, 'column_index':ci, 'raw_text':raw,
                    'bbox':list(box) if box else None, 'rowspan':1, 'colspan':1,
                    'state':'value' if clean(raw) else 'empty' if box else 'unresolved',
                    'owner':None, 'is_header':ri<depth}
            if box and geometry_ok:
                cols = [i for i in range(width) if box[0]-.5 <= (xs[i]+xs[i+1])/2 <= box[2]+.5]
                rns = [i for i,(a,b) in enumerate(row_bands) if box[1]-.5 <= (a+b)/2 <= box[3]+.5]
                item['colspan'],item['rowspan'] = max(1,len(cols)),max(1,len(rns))
                for r in rns:
                    for c in cols:
                        owners[(r,c)] = (ri,ci)
            line.append(item)
        cells.append(line)
    for ri,row in enumerate(cells):
        for ci,item in enumerate(row):
            owner = owners.get((ri,ci))
            if owner and owner!=(ri,ci) and not item['bbox'] and not clean(item['raw_text']):
                item['state'],item['owner']='merged_covered',list(owner)
    paths = []
    for ci in range(width):
        path = []
        for ri in range(depth):
            item=cells[ri][ci]
            if item['owner']:
                r,c=item['owner']; item=cells[r][c]
            label=clean(item['raw_text'])
            if label and label not in path:
                path.append(label)
        paths.append(path)
    parts=['<table>']
    for row in cells:
        parts.append('<tr>')
        for item in row:
            if item['state']=='merged_covered':
                continue
            tag='th' if item['is_header'] else 'td'
            spans=''.join(f' {key}="{item[key]}"' for key in ('rowspan','colspan') if item[key]>1)
            text=html.escape(item['raw_text'] or '').replace('\n','<br>')
            parts.append(f'<{tag}{spans} data-state="{item["state"]}">{text}</{tag}>')
        parts.append('</tr>')
    parts.append('</table>')
    return {'header_depth':depth, 'header_paths':paths, 'cells':cells,
            'html':'\n'.join(parts), 'geometry_status':'available' if geometry_ok else 'incomplete',
            'empty_policy':'preserve; merged_covered is not missing data; unresolved is not assumed empty'}

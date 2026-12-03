"""Page parser shared by full-corpus ingestion; preserves read-only source PDFs."""
import math
import re
from collections import Counter

import pdfplumber
import pymupdf


def build_bookmark_section_map(doc):
    """Map each 1-based page to its bookmark (outline/TOC) section path.

    A bookmark entry spans [start_page, next_entry_start - 1]. Levels are
    stacked into a "一级 > 二级 > 三级" path. Entries with an out-of-range or
    non-positive page number are skipped rather than crashing. Returns
    (section_map, bookmark_available): bookmark_available is False when the
    outline is empty or unusable so callers can fall back to another rule.
    """
    try:
        toc = doc.get_toc()
    except Exception:
        return {}, False
    if not toc:
        return {}, False
    page_count = len(doc)
    entries = []
    stack = {}
    for level, title, start_page in toc:
        if not isinstance(start_page, int) or start_page < 1 or start_page > page_count:
            continue
        clean_title = re.sub(r"\s+", " ", str(title or "")).strip()
        if not clean_title:
            continue
        stack[level] = clean_title
        for key in list(stack.keys()):
            if key > level:
                del stack[key]
        full_path = " > ".join(stack[key] for key in sorted(stack.keys()))
        entries.append((start_page, full_path))
    if not entries:
        return {}, False
    entries.sort(key=lambda item: item[0])
    # Multiple bookmarks can point at the same page; the last one on a page
    # (deepest/most specific) wins, but earlier pages keep the earlier path.
    section_map = {}
    for page in range(1, page_count + 1):
        current = None
        for start_page, path in entries:
            if start_page <= page:
                current = path
            else:
                break
        section_map[page] = current
    return section_map, True


def compact(text):
    return re.sub(r"\s+", "", text or "")


def markdown(rows, has_header=False):
    if not rows:
        return ""
    width = max(map(len, rows))
    data = [list(row)+[None]*(width-len(row)) for row in rows]
    if not has_header:
        data.insert(0, [f"列{i+1}" for i in range(width)])
    def line(row):
        return "| " + " | ".join(("" if c is None else str(c)).replace("|", r"\|").replace("\n", "<br>") for c in row) + " |"
    return "\n".join([line(data[0]), line(["---"]*width)] + [line(r) for r in data[1:]])


def inside(box, x, y):
    return box[0]-.5 <= x <= box[2]+.5 and box[1]-.5 <= y <= box[3]+.5


def page_lines(page):
    result = []
    for block in page.get_text("rawdict", sort=True)["blocks"]:
        if block["type"] != 0:
            continue
        for line in block["lines"]:
            chars = [c for span in line["spans"] for c in span["chars"]]
            result.append({"bbox": list(line["bbox"]), "chars": chars,
                           "text": "".join(c["c"] for c in chars)})
    return result


def margin_signature(line):
    return re.sub(r"\d+", "#", compact(line["text"]))


def recover_horizontal_tables(page):
    """Recover ruled tables missing vertical borders, only with validated cells.

    Use repeated full-width horizontal rules and separated textual header labels.
    A header-only fragment is never accepted as a complete financial table.
    """
    edges = sorted((e for e in page.edges if e.get('orientation') == 'h'
                    and e['x1']-e['x0'] >= page.width*.35), key=lambda e:e['top'])
    groups = []
    for edge in edges:
        if (groups and abs(edge['x0']-groups[-1][-1]['x0']) < 3
                and abs(edge['x1']-groups[-1][-1]['x1']) < 3
                and edge['top']-groups[-1][-1]['top'] <= 45):
            if edge['top']-groups[-1][-1]['top'] > 2:
                groups[-1].append(edge)
        else:
            groups.append([edge])
    recovered = []
    for group in groups:
        if len(group) < 4:
            continue
        left, right = group[0]['x0'], group[0]['x1']
        ys = [e['top'] for e in group]
        region = page.crop((left, ys[0], right, ys[-1]))
        words = region.crop((left, ys[0], right, ys[1])).extract_words()
        if not 2 <= len(words) <= 12:
            continue
        words.sort(key=lambda w:w['x0'])
        if any(re.search(r'\d', w['text']) for w in words):
            continue
        centers = [(w['x0']+w['x1'])/2 for w in words]
        xs = [left]+[(a+b)/2 for a,b in zip(centers,centers[1:])]+[right]
        if any(w['x0'] < xs[i]-1 or w['x1'] > xs[i+1]+1 for i,w in enumerate(words)):
            continue
        settings = {'vertical_strategy':'explicit', 'horizontal_strategy':'explicit',
                    'explicit_vertical_lines':xs, 'explicit_horizontal_lines':ys}
        for table in region.find_tables(settings):
            rows = table.extract()
            numeric = sum(sum(bool(re.fullmatch(r'[()（）+\-\d,.%％]+', compact(c))) for c in row) >= 1
                          for row in rows[1:])
            source = compact(region.extract_text())
            extracted = compact(''.join(c or '' for row in rows for c in row))
            # No discarded or duplicated non-whitespace characters, and several
            # actual data rows: prevent prose and partial headers being promoted.
            if numeric >= 2 and Counter(source) == Counter(extracted):
                recovered.append(table)
    return recovered


def recover_outer_borders(page, candidates):
    """Expand a detected fragment to its nearest enclosing full-width rules."""
    horizontal = [e for e in page.edges if e.get('orientation') == 'h'
                  and e['x1']-e['x0'] >= page.width*.5 and e['top'] > page.height*.08]
    groups = []
    seen = set()
    for seed in candidates:
        x0, top, x1, bottom = seed.bbox
        above = [e for e in horizontal if e['x0'] <= x0+2 and e['x1'] >= x1-2
                 and 0 <= top-e['top']+2 <= 47]
        below = [e for e in horizontal if e['x0'] <= x0+2 and e['x1'] >= x1-2
                 and 0 <= e['top']-bottom+2 <= 47]
        if not above or not below:
            continue
        upper = max(above,key=lambda e:(round(e['x1']-e['x0']),e['top']))
        below = [e for e in below if abs(e['x0']-upper['x0'])<2 and abs(e['x1']-upper['x1'])<2]
        if not below:
            continue
        lower = min(below,key=lambda e:e['top'])
        if abs(upper['x0']-lower['x0'])>2 or abs(upper['x1']-lower['x1'])>2:
            continue
        key = tuple(round(v,1) for v in (upper['x0'],upper['top'],lower['x1'],lower['top']))
        if key in seen:
            continue
        seen.add(key)
        groups.append([upper,lower])
    result = []
    for group in groups:
        if len(group)<2:
            continue
        left,right,top,bottom = group[0]['x0'],group[0]['x1'],group[0]['top'],group[-1]['top']
        if bottom-top<15:
            continue
        region = page.crop((left,top,right,bottom))
        vertical = [e for e in region.edges if e.get('orientation')=='v' and e['bottom']-e['top']>8
                    and left+3<e['x0']<right-3]
        if not vertical:
            continue
        for table in region.find_tables({'vertical_strategy':'lines', 'horizontal_strategy':'lines',
                                        'explicit_vertical_lines':[left,right]}):
            rows=table.extract()
            if not rows or len(rows[0])<2:
                continue
            source=compact(region.extract_text())
            extracted=compact(''.join(c or '' for row in rows for c in row))
            if Counter(source)!=Counter(extracted):
                continue
            numeric=sum(bool(re.fullmatch(r'[()（）+\-\d,.%％]+',compact(c))) for row in rows for c in row)
            filled=[compact(c) for row in rows for c in row if compact(c)]
            # Geometry and short labels, rather than a financial keyword list,
            # identify a page-bottom header awaiting data on the next page.
            header_only=(numeric==0 and len(rows)<=3 and top>page.height*.8
                         and len(filled)>=3 and all(len(c)<=24 for c in filled))
            text_grid=(len(rows)>=2 and all(sum(bool(compact(c)) for c in row)>=2 for row in rows)
                       and all(len(compact(c))<=120 for row in rows for c in row))
            if numeric>=2 or header_only or text_grid:
                result.append((table,header_only))
    return result


def recover_page_top_from_previous(page, candidates, previous_page, lines, repeated):
    """Before rejection, try the prior table's columns on a page-top fragment."""
    if not previous_page or not previous_page['tables']:
        return []
    previous=previous_page['tables'][-1]
    if previous['bbox'][3]<=previous_page['height']*.85 or any(
            b['bbox'][1]>=previous['bbox'][3] for b in previous_page['body']):
        return []
    xs=previous.get('column_boundaries',[])
    if len(xs)<3:
        return []
    result=[]
    for seed in candidates:
        if seed.bbox[1]>=page.height*.12:
            continue
        if any(compact(line['text']) and line['bbox'][3]<=seed.bbox[1] and not (
            line['bbox'][3]<page.height*.08 and margin_signature(line) in repeated) for line in lines):
            continue
        rules=[e for e in page.edges if e.get('orientation')=='h'
               and abs(e['x0']-xs[0])<2 and abs(e['x1']-xs[-1])<2]
        top=[e['top'] for e in rules if abs(e['top']-seed.bbox[1])<2]
        bottom=[e['top'] for e in rules if abs(e['top']-seed.bbox[3])<2]
        if not top or not bottom:
            continue
        region=page.crop((xs[0],min(top),xs[-1],max(bottom)))
        for table in region.find_tables({'vertical_strategy':'explicit','explicit_vertical_lines':xs,
                                        'horizontal_strategy':'lines'}):
            rows=table.extract()
            if not rows or len(rows[0])!=len(xs)-1:
                continue
            if Counter(compact(region.extract_text()))==Counter(compact(''.join(c or '' for r in rows for c in r))):
                result.append(table)
    return result


def parse_pdf(path, page_numbers=None):
    diagnostics, pages = [], []
    with pymupdf.open(path) as doc, pdfplumber.open(path) as pdf:
        selected = list(page_numbers) if page_numbers is not None else list(range(1, len(doc)+1))
        if not selected or min(selected) < 1 or max(selected) > len(doc):
            raise ValueError("Invalid physical PDF page range")
        counts = Counter()
        for n in selected:
            p = doc[n-1]
            signatures = set()
            for block in p.get_text("dict")["blocks"]:
                if block["type"] != 0:
                    continue
                for line in block["lines"]:
                    text = "".join(s["text"] for s in line["spans"])
                    if compact(text) and (line["bbox"][3] < p.rect.height*.08 or line["bbox"][1] > p.rect.height*.90):
                        signatures.add(margin_signature({"text": text}))
            counts.update(signatures)
        repeated = {s for s, c in counts.items() if c >= max(2, math.ceil(len(selected)*.6))}
        first_text = "\n".join(doc[n-1].get_text() for n in selected[:3])
        section_map, bookmark_available = build_bookmark_section_map(doc)
        for n in selected:
            p, pp = doc[n-1], pdf.pages[n-1]
            lines = page_lines(p)
            records, shapes, removed, body = [], [], [], []
            coordinate_ok = (p.rotation == 0 and all(abs(a-b) <= .1 for a, b in zip(p.cropbox, p.mediabox))
                             and max(abs(p.rect.width-pp.width), abs(p.rect.height-pp.height)) <= .1)
            if not coordinate_ok:
                diagnostics.append({"page": n, "kind": "coordinate_mapping_required", "severity": "review",
                                    "detail": "Kept PyMuPDF text, skipped unverified table coordinate mapping"})
            tables = []
            if coordinate_ok:
                try:
                    filtered = pp.filter(lambda o: o.get("object_type") != "rect" or min(o["width"], o["height"]) <= 1)
                    tables = filtered.find_tables()
                    strategy = "thin_border_rectangles"
                    if not tables:
                        tables = pp.find_tables()
                        strategy = "default_lines_fallback"
                    strategies = {id(t): strategy for t in tables}
                    weak = any(not (r := t.extract()) or len(r)<2 or len(r[0])<2 for t in tables)
                    fragments = set()
                    # Also inspect valid-but-partial candidates: finding two
                    # columns alone does not establish full table coverage.
                    recoveries = recover_outer_borders(filtered, tables)
                    previous_page=pages[-1] if pages and pages[-1]['pdf_page']==n-1 else None
                    recoveries.extend((t,False) for t in recover_page_top_from_previous(
                        filtered,tables,previous_page,lines,repeated))
                    if weak or not tables:
                        recoveries.extend((t,False) for t in recover_horizontal_tables(filtered))
                    for recovered, header_only in recoveries:
                            def contained(old):
                                return (old.bbox[0] >= recovered.bbox[0]-2 and old.bbox[2] <= recovered.bbox[2]+2
                                        and old.bbox[1] >= recovered.bbox[1]-2 and old.bbox[3] <= recovered.bbox[3]+2)
                            # Do not replace an already valid independent table.
                            if any(contained(t) and abs(t.bbox[0]-recovered.bbox[0])<2
                                   and abs(t.bbox[2]-recovered.bbox[2])<2
                                   and len(t.extract())>=2 and len(t.extract()[0])>=2 for t in tables):
                                continue
                            tables = [t for t in tables if not contained(t)]
                            tables.append(recovered)
                            if header_only:
                                fragments.add(id(recovered))
                            strategies[id(recovered)] = 'validated_horizontal_rules'
                            diagnostics.append({'page':n,'kind':'recovered_horizontal_table','severity':'info',
                                                'bbox':list(recovered.bbox),'rows':len(recovered.extract()),
                                                'columns':len(recovered.extract()[0]),
                                                'header_fragment':header_only,
                                                'validation':'ruled_region_exact_character_coverage'})
                    tables.sort(key=lambda t:(t.bbox[1], t.bbox[0]))
                    for i, table in enumerate(tables, 1):
                        strategy = strategies[id(table)]
                        rows = table.extract()
                        # A single row may be the tail of the preceding page's
                        # table. Mere presence of numbers is not sufficient.
                        prior_page = pages[-1] if pages and pages[-1]['pdf_page']==n-1 else None
                        prior_table = prior_page['tables'][-1] if prior_page and prior_page['tables'] else None
                        above_text = [line for line in lines if line['bbox'][3] <= table.bbox[1]
                                      and compact(line['text']) and not (
                                          (line['bbox'][3]<p.rect.height*.08 or line['bbox'][1]>p.rect.height*.90)
                                          and margin_signature(line) in repeated)]
                        single_continuation = bool(rows and len(rows)==1 and len(rows[0])>=2
                            and prior_table and not above_text
                            and table.bbox[1]<p.rect.height*.12
                            and prior_table['bbox'][3]>prior_page['height']*.85
                            and len(prior_table['rows'][0])==len(rows[0])
                            and abs(prior_table['bbox'][0]-table.bbox[0])<2
                            and abs(prior_table['bbox'][2]-table.bbox[2])<2
                            and len(prior_table.get('column_boundaries',[]))==len(table.columns)+1
                            and all(abs(a-b)<2 for a,b in zip(prior_table['column_boundaries'],
                                [c.bbox[0] for c in table.columns]+[table.columns[-1].bbox[2]]))
                            and not any(b['bbox'][1]>=prior_table['bbox'][3] for b in prior_page['body']))
                        if not rows or (len(rows) < 2 and not single_continuation and id(table) not in fragments) or len(rows[0]) < 2 or not any(compact(c) for r in rows for c in r):
                            reasons = []
                            if not rows:
                                reasons.append('no_rows')
                            else:
                                if len(rows) < 2:
                                    reasons.append('fewer_than_two_rows')
                                if len(rows[0]) < 2:
                                    reasons.append('fewer_than_two_columns')
                                if not any(compact(c) for r in rows for c in r):
                                    reasons.append('empty_content')
                            diagnostics.append({"page": n, "kind": "rejected_degenerate_table", "severity": "review",
                                                "candidate_id": f"p{n:03}_candidate_{i:02}",
                                                "bbox": list(table.bbox), "row_count": len(rows or []),
                                                "column_count": max(map(len, rows), default=0) if rows else 0,
                                                "rejection_reasons": reasons, "rows": rows,
                                                "table_strategy": strategy})
                            continue
                        shapes.append([len(rows), len(rows[0])])
                        records.append({"block_id": f"p{n:03}_table_{i:02}", "doc_name": path.name,
                            "page": n, "chunk_type": "table", "bbox": list(table.bbox), "rows": rows,
                            "cell_bboxes": [list(c) if c else None for c in table.cells],
                            "row_bboxes": [list(r.bbox) for r in table.rows],
                            "row_cell_bboxes": [[list(c) if c else None for c in r.cells] for r in table.rows],
                            "column_boundaries": [c.bbox[0] for c in table.columns]+[table.columns[-1].bbox[2]],
                            "has_header": strategy == 'validated_horizontal_rules' or any(re.search(r"20\d{2}年|第[一二三四]季度|董事会秘书", c or "") for c in rows[0]),
                            "table_strategy": strategy})
                        records[-1]['header_fragment'] = id(table) in fragments
                        records[-1]['single_row_continuation'] = single_continuation
                    records.sort(key=lambda t: (t["bbox"][1], t["bbox"][0]))
                except Exception as exc:
                    records = []
                    diagnostics.append({"page": n, "kind": "table_extraction_failed", "severity": "review", "detail": str(exc)})
            table_chars = 0
            for line in lines:
                if ((line["bbox"][3] < p.rect.height*.08 or line["bbox"][1] > p.rect.height*.90)
                        and margin_signature(line) in repeated):
                    removed.append({"text": line["text"], "bbox": line["bbox"], "reason": "repeated_margin_text"})
                    continue
                kept = []
                for c in line["chars"]:
                    x0, y0, x1, y1 = c["bbox"]
                    if any(inside(t["bbox"], (x0+x1)/2, (y0+y1)/2) for t in records):
                        table_chars += 1
                    else:
                        kept.append(c["c"])
                text = "".join(kept).strip()
                if text:
                    body.append({"doc_name": path.name, "page": n, "chunk_type": "text", "bbox": line["bbox"], "content": text})
            for table in records:
                table["nearby_text_above"] = [b["content"] for b in body if table["bbox"][1]-65 <= b["bbox"][3] <= table["bbox"][1]]
                table["content"] = markdown(table["rows"], table["has_header"])
            full_text = p.get_text(sort=True)
            if len(compact(full_text)) < 20:
                diagnostics.append({"page": n, "kind": "low_text_page", "severity": "review", "detail": "May be a cover, figure or scan; OCR not run"})
            if records and any(len(t["rows"][0]) > 15 for t in records):
                diagnostics.append({"page": n, "kind": "wide_table_check", "severity": "review"})
            pages.append({"pdf_page": n, "width": float(p.rect.width), "height": float(p.rect.height),
                          "body": body, "tables": records, "removed_margins": removed,
                          "excluded_table_characters": table_chars, "filtered_table_shapes": shapes,
                          "full_text": full_text, "coordinate_mapping_verified": coordinate_ok,
                          "bookmark_section": section_map.get(n) if bookmark_available else None})
            pp.close()
        return pages, diagnostics, {"total_pages": len(doc), "pdf_metadata": doc.metadata, "first_pages_text": first_text,
                                    "bookmark_available": bookmark_available, "section_map": section_map}

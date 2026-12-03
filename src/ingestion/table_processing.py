"""Table metadata, conservative continuation joins and whole-row chunks.

No PDF-specific page numbers or financial values are hard-coded. All original
fragments remain in parsed_pages.json; joined rows carry their own provenance.
Character budgets are explicitly NOT tokenizer token counts.
"""
import copy
import re
from src.ingestion.table_structure import analyze_table
from src.ingestion.table_continuation import borderless_pair,borderless_aligned,assess_continuation

TABLE_PROCESSING_VERSION='table-processing-v4-section-bound-units'


def compact(value):
    return re.sub(r"\s+", "", value or "")


def heading(text):
    return bool(re.match(r"^(?:第[一二三四五六七八九十]+节|[一二三四五六七八九十]+[、．.]|\d+[、．.])", compact(text)))


def header_row(cells):
    cells = [compact(c) for c in cells]
    return bool(len(cells) > 1 and (
        (cells[0] in {"序号", "主要研发项目名称"} and all(cells))
        or
        (not cells[0] and sum(bool(c) for c in cells[1:]) >= 2 and
         all(not c or re.search(r"年|季度|秘书|代表|本年|期末|期初", c) for c in cells[1:]))
        or (cells[0] in {"项目", "指标", "科目"} and any(cells[1:]))))


def source_ref(table, row_index=None, column=None):
    ref = {"fragment_id": table["block_id"], "page": table["page"], "bbox": table["bbox"]}
    if "doc_id" in table:
        ref["doc_id"] = table["doc_id"]
    if row_index is not None:
        ref["row_index"] = row_index
        boxes = table.get("row_bboxes", [])
        if row_index < len(boxes):
            ref["bbox"] = boxes[row_index]
        if column is not None:
            ref["column_index"] = column
            cells = table.get("row_cell_bboxes", [])
            if row_index < len(cells) and cells[row_index][column] is not None:
                ref["bbox"] = cells[row_index][column]
    return ref


def _unit_value(block):
    """Extract the amount-unit label from a body line like '单位：千元'.

    Accepts the traditional form '單位：千元' too: Hong Kong / traditional
    reports keep traditional glyphs in the raw text layer until export, so a
    simplified-only pattern silently drops every unit in those documents.
    """
    content = block["content"]
    match = re.search(r"[单單]位\s*[:：]\s*(.+)", content)
    if not match:
        return None
    value = match.group(1).strip()
    return value or None


def _page_section(page):
    """Resolved section label for a page, or None when it is unknown.

    Prefer the section_path that ingestion resolved for the page (bookmark path
    when available, otherwise the nearest-heading fallback) so bookmark-less
    PDFs can still inherit units across pages of the same section. Blank or
    missing labels normalize to None: an unknown section must never match
    another unknown section, otherwise ``None == None`` would leak units across
    unrelated chapters.
    """
    for key in ("section_path", "bookmark_section"):
        value = page.get(key)
        if isinstance(value, str):
            value = value.strip()
            if value:
                return value
    return None


def bind_metadata(pages):
    """Use cleaned body only; don't mistake arbitrary nearby prose for a title.

    Amount units are inherited at three levels, in order:
      1. explicit: a '单位：xxx' declaration within 80pt above the table;
      2. same_page_inherited: the nearest earlier declaration on the same page;
      3. same_section_inherited: the previous page's last declaration, but only
         when both pages resolve to the same non-empty section_path (cross-page
         continuation tables). A section change resets the carried unit, and an
         unknown section never inherits so nothing leaks across chapters.
    """
    # Carried across pages for same-section continuations: (section_path, unit, source_block).
    carry_section = None
    carry_unit = None
    carry_source = None
    for page in pages:
        tables = page["tables"]
        page_section = _page_section(page)
        page_declarations = [b for b in page["body"] if _unit_value(b)]
        # Reset the cross-page carry when the section is unknown or changes.
        # Explicitly require a non-empty section: None == None is not a match.
        if not page_section or page_section != carry_section:
            carry_section, carry_unit, carry_source = None, None, None
        for index, table in enumerate(tables):
            top, bottom = table["bbox"][1], table["bbox"][3]
            prior_bottom = tables[index-1]["bbox"][3] if index else 0
            following_top = tables[index+1]["bbox"][1] if index+1 < len(tables) else page["height"]
            above = [b for b in page["body"] if prior_bottom <= b["bbox"][1] and b["bbox"][3] <= top]
            below = [b for b in page["body"] if bottom <= b["bbox"][1] < following_top]
            titles = [b for b in above if heading(b["content"])]
            units = [b for b in above if _unit_value(b)]
            title = titles[-1] if titles else None
            # 1) explicit: nearest declaration within 80pt above the table.
            unit_block = units[-1] if units and top-units[-1]["bbox"][3] <= 80 else None
            unit_kind = "explicit" if unit_block else None
            # 2) same-page: nearest earlier declaration anywhere above on this page.
            if unit_block is None:
                prior_decls = [b for b in page_declarations if b["bbox"][3] <= top]
                if prior_decls:
                    unit_block = prior_decls[-1]
                    unit_kind = "same_page_inherited"
            # 3) same-section: carry from the previous page.
            if unit_block is None and carry_unit is not None:
                unit_block, unit_kind = carry_source, "same_section_inherited"
            unit_value = _unit_value(unit_block) if unit_block else None
            # A note starts explicitly and ends at another heading or separated
            # paragraph. Retain its exact source, including continuation lines.
            notes, active, last_bottom = [], False, None
            for b in below:
                text = b["content"]
                if heading(text):
                    break
                starts = bool(re.match(r"^(?:注\s*[:：]|附注\s*[:：]|说明\s*[:：])", text.strip()))
                if starts:
                    active = True
                elif active and last_bottom is not None and b["bbox"][1]-last_bottom > 8:
                    active = False
                if active:
                    notes.append(copy.deepcopy(b))
                    last_bottom = b["bbox"][3]
            table["table_title"] = title["content"].strip() if title else None
            table["title_source"] = copy.deepcopy(title)
            table["unit"] = unit_value
            table["unit_source"] = copy.deepcopy(unit_block)
            table["unit_inheritance"] = unit_kind
            table["footnotes"] = notes
            table["headers"] = [{"cells": list(row), "source": source_ref(table, ri)}
                                for ri, row in enumerate(table["rows"]) if header_row(row)]
            table["metadata_status"] = "bound_by_rules"
        # Persist this page's final declaration for cross-page same-section
        # carry, but only when the page's section is known.
        if page_declarations and page_section:
            last_decl = page_declarations[-1]
            carry_section = page_section
            carry_unit = _unit_value(last_decl)
            carry_source = last_decl
    return pages


def initial_logical(table):
    structure = analyze_table(table)
    rows = [{"cells": list(cells), "sources": [source_ref(table, i)],
             "row_role":table.get('row_roles',['header' if j<structure['header_depth'] else 'data' for j in range(len(table['rows']))])[i],
             "record_group_ref":table.get('record_group_refs',[None]*len(table['rows']))[i],
             "cell_sources": [[source_ref(table, i, col)] if compact(c) else [] for col, c in enumerate(cells)],
             "cell_structure": copy.deepcopy(structure['cells'][i]),
             "header_labels": [compact(structure['cells'][i][col]['raw_text'])
                 if not structure['cells'][i][col]['owner'] else
                 compact(structure['cells'][structure['cells'][i][col]['owner'][0]][structure['cells'][i][col]['owner'][1]]['raw_text'])
                 for col in range(len(cells))] if i < structure['header_depth'] else None,
             "is_header": i < structure['header_depth'] or table.get('row_roles',['data']*len(table['rows']))[i]=='repeated_header' or (not table.get('requires_header_context') and header_row(cells)) or table.get('header_fragment', False) or (i == 0 and table.get('table_strategy') == 'validated_horizontal_rules')}
            for i, cells in enumerate(table["rows"])]
    return {"table_id": table.get("local_block_id", table["block_id"]), "doc_name": table["doc_name"],
            "doc_id": table.get("doc_id"),
            "fragment_ids": [table["block_id"]], "source_pages": [table["page"]],
            "table_title": table["table_title"], "title_source": table["title_source"],
            "unit": table["unit"], "unit_source": table["unit_source"],
            "unit_inheritance": table.get("unit_inheritance"),
            "footnotes": copy.deepcopy(table["footnotes"]), "rows": rows,
            "structure_fragments": [{"fragment_id":table['block_id'], "page":table['page'], **structure}],
            "record_groups":copy.deepcopy(table.get('record_groups',[])),
            "parsing_provenance": [{'fragment_id':table['block_id'], 'page':table['page'],
                'strategy':table.get('table_strategy'), 'visual_validation':table.get('visual_validation')}],
            "header_context_pending":bool(table.get('requires_header_context')),
            "merge_events": [], "review_required": bool(table.get('requires_header_context'))}


def aligned(a, b, page_a, page_b):
    return (page_b["pdf_page"] == page_a["pdf_page"]+1
            and a["bbox"][3] > page_a["height"]*.85
            and b["bbox"][1] < page_b["height"]*.12
            and len(a["rows"][0]) == len(b["rows"][0])
            and abs(a["bbox"][0]-b["bbox"][0]) < 2
            and abs(a["bbox"][2]-b["bbox"][2]) < 2
            and len(a.get("column_boundaries", [])) == len(a["rows"][0])+1
            and len(a.get("column_boundaries", [])) == len(b.get("column_boundaries", []))
            and all(abs(x-y) < 2 for x, y in zip(a.get("column_boundaries", []), b.get("column_boundaries", []))))


def has_content_break(a, b, page_a, page_b):
    """Cleaned prose between page-edge fragments starts a separate table.

    Units and explicit continuation markers alone do not start a new table.
    Headers/footers have already been removed by the parser.
    """
    def substantive(block):
        text = compact(block['content'])
        return bool(text and not re.match(r'^单位[:：]', text)
                    and text not in {'续表', '（续）', '(续)', '续上表', '接上表'})
    return any(substantive(x) and x['bbox'][1] >= a['bbox'][3] for x in page_a['body']) or any(
        substantive(x) and x['bbox'][3] <= b['bbox'][1] for x in page_b['body'])


def continuous_rows(a, b, page_a, page_b):
    """Aligned page-edge fragments also need compatible cells and no prose break.

    This appends full rows: geometry must never cause arbitrary cell concatenation.
    """
    if has_content_break(a, b, page_a, page_b):
        return False
    left = [r for r in a["rows"] if not header_row(r)][-3:]
    right = [r for r in b["rows"] if not header_row(r)][:3]
    if not left or not right or header_row(b["rows"][0]):
        return False
    def kind(c):
        c = compact(c)
        if not c or c in {"--", "—", "-"}:
            return None
        return "number" if re.fullmatch(r"[()（）+\-\d,.%％]+", c) else "text"
    matches = 0
    for col in range(len(left[0])):
        old = {kind(r[col]) for r in left} - {None}
        new = {kind(r[col]) for r in right} - {None}
        if old and new:
            if old.isdisjoint(new):
                return False
            matches += 1
    return matches >= 2


def repeated_header_count(rows, incoming):
    """Match up to three leading label rows without treating numeric data as headers."""
    count = 0
    for old, new in zip(rows[:3], incoming[:3]):
        a, b = [compact(c) for c in old['cells']], [compact(c) for c in new]
        filled = [c for c in a if c]
        if a != b or not filled or any(
                re.fullmatch(r'[()（）+\-\d,.%％]+', c) for c in filled):
            break
        count += 1
    # A single generic label is too little evidence on its own.
    if count and sum(bool(compact(c)) for r in incoming[:count] for c in r) >= 2:
        return count
    return 0


def contradictory_columns(previous, incoming):
    """Blank cells provide no evidence against continuation."""
    numeric=lambda c:bool(re.fullmatch(r'[()（）+\-\d,.%％]+',compact(c)))
    contradictions=0
    for col in range(1,len(incoming['rows'][0])):
        old=[r[col] for r in previous['rows'][-5:] if not header_row(r) and compact(r[col])]
        new=[r[col] for r in incoming['rows'][:3] if compact(r[col])]
        if old and new and all(numeric(c) for c in old) and all(not numeric(c) for c in new):
            contradictions+=1
    return contradictions>=2


def join_tables(pages):
    logical, lookup, decisions = [], {}, []
    for pi, page in enumerate(pages):
        for ti, table in enumerate(page["tables"]):
            previous_page = pages[pi-1] if pi else None
            previous = previous_page["tables"][-1] if previous_page and previous_page["tables"] else None
            target = None
            reason = None
            mode = None
            pending = False
            context_policy = None
            header_bridge = bool(previous and previous.get('header_fragment')
                and page['pdf_page'] == previous_page['pdf_page']+1
                and previous['bbox'][3] > previous_page['height']*.85
                and table['bbox'][1] < page['height']*.12
                and abs(previous['bbox'][0]-table['bbox'][0])<2
                and abs(previous['bbox'][2]-table['bbox'][2])<2
                and all(any(abs(x-y)<2 for y in table['column_boundaries']) for x in previous['column_boundaries']))
            if ti == 0 and previous and (aligned(previous, table, previous_page, page) or header_bridge
                                        or borderless_aligned(previous,table,previous_page,page)):
                candidate = lookup[previous["block_id"]]
                last = candidate["rows"][-1]["cells"]
                first = table["rows"][0]
                old_headers = [r["cells"] for r in candidate["rows"] if r["is_header"]]
                same_header = bool(old_headers and [compact(c) for c in first] == [compact(c) for c in old_headers[-1]])
                header_count = repeated_header_count(candidate['rows'], table['rows'])
                same_header = same_header or bool(header_count)
                if same_header:
                    header_count = header_count or 1
                # Explicit split-label or split-text-cell evidence required when
                # no repeated header exists. Geometry alone is not sufficient.
                label_tail = bool(compact(first[0]).startswith("的") and not any(compact(c) for c in first[1:])
                                  and compact(last[0]) and any(compact(c) for c in last[1:]))
                value_tail = bool(len(first) == 2 and not compact(first[0]) and compact(first[1])
                                  and len(compact(last[1])) >= 20)
                conflict = bool(table["table_title"] and compact(table["table_title"]) != compact(candidate["table_title"]))
                conflict |= bool(table["unit"] and candidate["unit"] and compact(table["unit"]) != compact(candidate["unit"]))
                continuation = continuous_rows(previous, table, previous_page, page) or table.get('single_row_continuation', False)
                content_break = has_content_break(previous, table, previous_page, page)
                # Independent geometry path: empty numeric columns must not
                # prevent a continuation. New/different headers still block it.
                incoming_header = initial_logical(table)['rows'][0]['is_header']
                geometry_continuation = (aligned(previous,table,previous_page,page)
                    and not incoming_header and not contradictory_columns(previous,table))
                continuation |= geometry_continuation
                if borderless_pair(previous,table):
                    context_policy=assess_continuation(previous,table,previous_page,page,candidate)
                    content_break=context_policy['verdict']=='new_table'
                    if context_policy['verdict']=='continue':
                        same_header=context_policy.get('mode')=='repeated_header'
                        header_count=context_policy['header_count']
                allow_merge=(context_policy['verdict']=='continue' if context_policy else
                             not conflict and (same_header or label_tail or value_tail or continuation or header_bridge))
                if content_break:
                    decisions.append({"previous_id": previous["block_id"], "next_id": table["block_id"],
                                      "status": "separated_by_rule", "reason": context_policy['reason'] if context_policy else "intervening_body_or_new_title",
                                      **({'context_policy':context_policy} if context_policy else {})})
                elif allow_merge:
                    target = candidate
                    if header_bridge:
                        # Expand only header labels into the finer next-page
                        # columns; numerical data is never redistributed.
                        for row in target['rows']:
                            old_cells, old_sources = row['cells'], row['cell_sources']
                            cells, sources = [], []
                            for left,right in zip(table['column_boundaries'],table['column_boundaries'][1:]):
                                center=(left+right)/2
                                col=next(i for i,(a,b) in enumerate(zip(previous['column_boundaries'],previous['column_boundaries'][1:])) if a-2<=center<=b+2)
                                # A merged header cell can span several detected
                                # columns; use its actual source box, not blanks.
                                col = next((i for i,refs in enumerate(old_sources)
                                            if old_cells[i] and any(s['bbox'][0]-1 <= center <= s['bbox'][2]+1 for s in refs)), col)
                                cells.append(old_cells[col]); sources.append(copy.deepcopy(old_sources[col]))
                            row['cells'],row['cell_sources']=cells,sources
                            row['header_labels']=list(cells)
                    if same_header and not context_policy:
                        for row in target['rows'][:header_count]:
                            row['is_header'] = True
                    mode = context_policy['mode'] if context_policy else "header_fragment" if header_bridge else "repeated_header" if same_header else "split_label" if label_tail else "split_text_cell" if value_tail else "continuous_rows"
                    reason = 'borderless_'+context_policy['reason'] if context_policy else "aligned_columns_and_" + mode
                else:
                    decisions.append({"previous_id": previous["block_id"], "next_id": table["block_id"],
                                      "status": "needs_review", "reason": context_policy['reason'] if context_policy else "metadata_conflict" if conflict else "insufficient_semantic_evidence",
                                      **({'context_policy':context_policy} if context_policy else {})})
                    candidate["review_required"] = True
                    pending = True
            if target is None:
                target = initial_logical(table)
                target["review_required"] |= pending or bool(
                    ti == 0 and table["bbox"][1] < page["height"]*.12
                    and compact(table["rows"][0][0]).startswith("的"))
                logical.append(target)
                if pending and context_policy:
                    target['possible_continuation_of']=candidate['table_id']
                    target['continuation_context']=copy.deepcopy(context_policy)
            else:
                target["fragment_ids"].append(table["block_id"])
                target["source_pages"].append(table["page"])
                target["footnotes"].extend(copy.deepcopy(table["footnotes"]))
                incoming = initial_logical(table)
                target.setdefault('structure_fragments', []).extend(incoming['structure_fragments'])
                target.setdefault('parsing_provenance', []).extend(incoming['parsing_provenance'])
                target.setdefault('record_groups', []).extend(incoming['record_groups'])
                if not target["unit"] and table["unit"]:
                    target["unit"], target["unit_source"] = table["unit"], table["unit_source"]
                    target["unit_inheritance"] = table.get("unit_inheritance")
                start = 0
                if context_policy:
                    for action in context_policy.get('context_cell_actions',[]):
                        last=target['rows'][-1];col=action['column']
                        ref={'fragment_id':action['block_id'],'page':action['page'],'bbox':action['bbox']}
                        last['cells'][col]=(last['cells'][col] or '')+'\n'+action['content']
                        last['cell_structure'][col]['raw_text']=last['cells'][col]
                        last['cell_structure'][col]['state']='value'
                        last['cell_sources'][col].append(ref);last['sources'].append(ref)
                        target['fragment_ids'].append(action['block_id'])
                        for block in page['body']:
                            if block.get('block_id')==action['block_id']:block['consumed_by_table']=target['table_id']
                    start=header_count
                    if header_count:target.setdefault('repeated_header_sources',[]).extend(source_ref(table,i) for i in range(header_count))
                    if mode=='split_record':
                        last=target['rows'][-1];values=table['rows'][start]
                        for action in context_policy['record_actions']:
                            col=action['column'];value=values[col]
                            if action['action']=='append_text':last['cells'][col]=(last['cells'][col] or '')+'\n'+value
                            elif action['action']=='fill_from_continuation':last['cells'][col]=value
                            last['cell_structure'][col]['raw_text']=last['cells'][col]
                            last['cell_structure'][col]['state']='value'
                            last['cell_sources'][col].append(source_ref(table,start,col))
                        last['sources'].append(source_ref(table,start));start+=1
                elif mode == "repeated_header":
                    target.setdefault("repeated_header_sources", []).extend(source_ref(table, i) for i in range(header_count))
                    start = header_count
                elif mode not in {"continuous_rows", "header_fragment"}:
                    last = target["rows"][-1]
                    ref = source_ref(table, 0)
                    for col, cell in enumerate(table["rows"][0]):
                        if compact(cell):
                            last["cells"][col] = (last["cells"][col] or "") + cell
                            last["cell_sources"][col].append(source_ref(table, 0, col))
                    last["sources"].append(ref)
                    start = 1
                for ri in range(start, len(table["rows"])):
                    cells = table["rows"][ri]
                    ref = source_ref(table, ri)
                    row = copy.deepcopy(incoming['rows'][ri])
                    row['is_header'] |= mode == 'header_fragment' and ri == 0
                    target['rows'].append(row)
                event = {"previous_id": previous["block_id"], "next_id": table["block_id"],
                         "status": "merged_by_rule", "reason": reason}
                if context_policy:
                    event['context_policy']=copy.deepcopy(context_policy)
                    target.setdefault('intervening_text_associations',[]).extend(copy.deepcopy(context_policy['text_roles']))
                target["merge_events"].append(event)
                decisions.append(event)
            lookup[table["block_id"]] = target
    for table in logical:
        if table.get('header_context_pending'):
            decisions.append({'previous_id':None,'next_id':table['fragment_ids'][0],'status':'needs_review',
                              'reason':'standalone_headerless_visual_fragment'})
    return logical, decisions


def md(rows):
    def line(row):
        return "| " + " | ".join((c or "").replace("|", r"\|").replace("\n", "<br>") for c in row) + " |"
    return "\n".join([line(rows[0]), line(["---"]*len(rows[0]))] + [line(r) for r in rows[1:]])


def table_chunks(tables, max_rows=0, max_chars=1800):
    if max_rows < 0 or max_chars < 1:
        raise ValueError("max_rows must be nonnegative; max_chars must be positive")
    chunks = []
    for table in tables:
        # Flatten a leading multi-row header for Markdown; retain original cells
        # and every header source separately in the chunk.
        table = copy.deepcopy(table)
        prefix = []
        for row in table['rows']:
            if not row['is_header']:
                break
            prefix.append(row)
        original_header_rows = copy.deepcopy(prefix)
        if len(prefix) > 1:
            combined = copy.deepcopy(prefix[0])
            combined['cells'] = [' / '.join(dict.fromkeys(
                compact((r.get('header_labels') or r['cells'])[i]) for r in prefix
                if compact((r.get('header_labels') or r['cells'])[i])))
                for i in range(len(combined['cells']))]
            combined['sources'] = [s for r in prefix for s in r['sources']]
            combined['cell_sources'] = [[s for r in prefix for s in r['cell_sources'][i]]
                                        for i in range(len(combined['cells']))]
            table['rows'] = [combined] + table['rows'][len(prefix):]
        header = None
        group = []
        def build(group, header, index, display_rows=None):
            cells = display_rows if display_rows is not None else [r["cells"] for r in group]
            raw_header = list(header["cells"]) if header else None
            display_header = list(raw_header) if header else [f"列{i+1}" for i in range(len(cells[0]))]
            header_adjustments = []
            def normalize_header(raw, section_index):
                result = list(raw)
                if not compact(result[0]) and any(compact(r["cells"][0]) for r in group):
                    result[0] = "项目"
                    header_adjustments.append({"section_index": section_index, "column_index": 0,
                                               "original": raw[0], "display": "项目",
                                               "reason": "blank_label_column"})
                return result
            if header:
                display_header = normalize_header(raw_header, 0)
            refs = [s for r in group for s in r["sources"]]
            pages = sorted({s["page"] for s in refs})
            notes = "\n".join(n["content"] for n in table["footnotes"])
            title = table["table_title"] or "未识别表名"
            prefix = f"表名：{title}\n单位：{table['unit'] or '未单独识别，见行名/原文'}\n数据来源页：{pages}"
            shared=list(dict.fromkeys(p['visual_validation']['shared_header_text'] for p in table.get('parsing_provenance',[])
                if p.get('visual_validation') and p['visual_validation'].get('shared_header_text')))
            if shared:prefix+='\n公共表头：'+'；'.join(shared)
            # Markdown supports one header per table. An internal year-end
            # header must start another display table, not masquerade as data
            # beneath the annual-period header. Both stay in the same chunk.
            display_sections = []
            active_header, active_rows = display_header, []
            for row_cells in cells:
                if header_row(row_cells):
                    display_sections.append({"header": active_header, "rows": active_rows})
                    active_header = normalize_header(row_cells, len(display_sections))
                    active_rows = []
                else:
                    active_rows.append(row_cells)
            display_sections.append({"header": active_header, "rows": active_rows})
            content = prefix + "\n\n" + "\n\n".join(
                md([section["header"]] + section["rows"]) for section in display_sections)
            display_tables = []
            for section in display_sections:
                rendered_rows = []
                for values in section['rows']:
                    source = next((r for r in group if r['cells'] == values), None)
                    states = source.get('cell_structure', []) if source else []
                    rendered_rows.append([
                        '〔原文空白〕' if not compact(value) and i < len(states)
                        and states[i]['state'] == 'empty' else value
                        for i,value in enumerate(values)])
                display_tables.append(md([section['header']]+rendered_rows))
            display_content = prefix + '\n\n' + '\n\n'.join(display_tables)
            if notes:
                content += "\n\n附注：\n" + notes
                display_content += "\n\n附注：\n" + notes
            local_chunk_id = f"{table['table_id']}_group_{index:03}"
            chunk_id = f"{table['doc_id']}:{local_chunk_id}" if table.get("doc_id") else local_chunk_id
            return {"chunk_id": chunk_id, "chunk_type": "table", "doc_id": table.get("doc_id"),
                    "source_block_ids": list(table["fragment_ids"]),
                    "doc_name": table["doc_name"], "table_id": table["table_id"],
                    "table_title": table["table_title"], "unit": table["unit"],
                    "header": display_header, "header_is_synthetic": header is None,
                    "raw_header": raw_header, "header_display_adjustments": header_adjustments,
                    "original_header_rows": original_header_rows,
                    # Full HTML/topology stays on the parent logical table;
                    # do not duplicate an entire long table in every chunk.
                    "structure_refs": [{k:f[k] for k in ('fragment_id','page','header_depth','geometry_status')}
                                       for f in table.get('structure_fragments', [])],
                    "parsing_provenance":table.get('parsing_provenance',[]),
                    "display_sections": display_sections,
                    "header_sources": header["sources"] if header else [],
                    "title_source": table["title_source"], "unit_source": table["unit_source"],
                    "unit_inheritance": table.get("unit_inheritance"),
                    "footnotes": table["footnotes"], "rows": copy.deepcopy(group),
                    "source_pages": pages, "logical_table_pages": table["source_pages"],
                    "review_required": table["review_required"], "content": content,
                    "display_content": display_content,
                    "length_chars": len(content), "over_budget": len(content) > max_chars}
        # Default: preserve the entire logical table if its rendered content
        # fits, including internal subheaders in their original positions.
        data = [r for r in table["rows"] if not r["is_header"]]
        if max_rows == 0 and data:
            primary = table["rows"][0] if table["rows"][0]["is_header"] else None
            display = [r["cells"] for r in table["rows"] if r is not primary and r.get('row_role')!='repeated_header']
            whole = build(data, primary, 1, display_rows=display)
            whole["header_sections"] = [copy.deepcopy(r) for r in table["rows"] if r["is_header"]]
            if not whole["over_budget"]:
                whole["split_reason"] = "whole_table_fits"
                chunks.append(whole)
                continue
        def flush():
            if group:
                chunks.append(build(group, header, sum(c["table_id"] == table["table_id"] for c in chunks)+1))
        for row in table["rows"]:
            if row["is_header"]:
                flush()
                group = []
                header = row
                continue
            if group and ((max_rows > 0 and len(group) >= max_rows) or len(build(group+[row], header, 0)["content"]) > max_chars):
                flush()
                group = []
            group.append(row)
        flush()
    return chunks


def process_tables(pages, max_rows=0, max_chars=1800):
    bind_metadata(pages)
    logical, decisions = join_tables(pages)
    return logical, table_chunks(logical, max_rows, max_chars), decisions

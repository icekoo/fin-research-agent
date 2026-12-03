"""Rule-first corpus export with optional local visual table fallback."""
import hashlib
import json
import re
from datetime import datetime, timezone
from pathlib import Path

from opencc import OpenCC
from src.ingestion.pdf_parser import parse_pdf
from src.ingestion.block_links import link_page_blocks
from src.ingestion.table_processing import process_tables, heading, TABLE_PROCESSING_VERSION
from src.ingestion.text_chunking import chunk_body, load_tokenizer, tokenizer_metadata

PARSER_VERSION = "corpus-v6-bookmark-section-unit-inheritance"
COMPANIES = ["比亚迪", "长安汽车", "理想汽车", "美的集团", "格力电器", "北方华创", "中微公司", "腾讯控股", "阿里巴巴", "字节跳动"]


def dump(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8")
    temporary.replace(path)


def jsonl(path, values):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    with temporary.open("w", encoding="utf-8", newline="\n") as f:
        for value in values:
            f.write(json.dumps(value, ensure_ascii=False, separators=(",", ":")) + "\n")
    temporary.replace(path)


def infer_metadata(path, raw_root, details, converter):
    relative = path.relative_to(raw_root)
    kind = "filing" if "filings" in relative.parts else "research" if "research" in relative.parts else "unknown"
    file_title = converter.convert(path.stem)
    first = converter.convert(details["first_pages_text"])
    candidates = [c for c in COMPANIES if c in first or c in file_title]
    if kind == "filing":
        folder = relative.parent.name
        folder = "理想汽车" if folder == "理想" else folder
        candidates = [folder] if folder in COMPANIES else candidates
    match = re.search(r"_(\d{8})_", path.stem)
    publication_date = None
    if match:
        try:
            publication_date = datetime.strptime(match[1], "%Y%m%d").date().isoformat()
        except ValueError:
            pass
    year = re.search(r"20\d{2}", file_title)
    period_type = ("annual" if "年报" in file_title or "年度报告" in file_title else
                   "half_year" if "半年" in file_title or "中期报告" in file_title else
                   "quarter" if "季度" in file_title else None)
    return {"industry": relative.parts[0], "companies": candidates, "company": candidates[0] if len(candidates) == 1 else None,
            "doc_type": kind, "publisher": path.stem.split("_")[1] if kind == "research" and "_" in path.stem else None,
            "publication_date": publication_date, "source_file": relative.as_posix(), "doc_key": path.stem,
            "document_period_hint": {"year": year[0] if year else None, "period_type": period_type,
                                     "basis": "filename_hint_not_chunk_period"},
            "fiscal_period": None, "calendar_period": None, "period_start": None, "period_end": None,
            "period_type": None, "accounting_standard": None, "reporting_basis": "unknown", "audit_status": "unknown",
            "metadata_status": "needs_review", "metadata_evidence": {
                "industry": "directory", "companies": "filing_folder_or_first_three_pages_mentions",
                "publication_date": "renamed_filename_not_independently_verified"},
            "unverified_fields": ["fiscal_period", "calendar_period", "accounting_standard", "reporting_basis", "audit_status"]}


def table_sources(chunk):
    refs = [s for r in chunk["rows"] for s in r["sources"]]
    refs += chunk.get("header_sources", [])
    for name in ("unit_source", "title_source"):
        if chunk.get(name):
            refs.append(chunk[name])
    refs += chunk.get("footnotes", [])
    seen, unique = set(), []
    for ref in refs:
        key = (ref.get("fragment_id", ref.get("block_id")), ref["page"], tuple(ref["bbox"]))
        if key not in seen:
            seen.add(key)
            unique.append({"block_id": key[0], "page": ref["page"], "bbox": ref["bbox"]})
    return unique


def export_record(chunk, metadata, lookup, converter, tokenizer, embedding_max_tokens=512):
    is_table = chunk["chunk_type"] == "table"
    sources = table_sources(chunk) if is_table else chunk["sources"]
    source_ids = chunk.get("source_block_ids", [])
    sections = list(dict.fromkeys(lookup[s].get("section_path") for s in source_ids if s in lookup and lookup[s].get("section_path")))
    if is_table:
        # Keep the table title as the section label when recognised; otherwise
        # fall back to the single resolved chapter path so table chunks still
        # carry the section they belong to instead of a blank value.
        section = chunk.get("table_title") or (sections[0] if len(sections) == 1 else None)
    else:
        section = sections[0] if len(sections) == 1 else None
    companies = metadata["companies"]
    text = chunk["content"]
    prefix = " ".join(companies + ([section] if section else []))
    search = converter.convert((prefix + "\n" + text).strip())
    length = len(tokenizer.encode(search, add_special_tokens=True).ids)
    pages = sorted(set(chunk["source_pages"]))
    return {"schema_version": "1.0", "chunk_id": chunk["chunk_id"], "doc_id": chunk["doc_id"],
            "parent_id": f"{chunk['doc_id']}:parent:{chunk['table_id']}" if is_table else None,
            "chunk_type": chunk["chunk_type"], "text": text,
            "display_text": chunk.get('display_content', text), "search_text": search, "table_summary": None,
            "source_pages": pages, "source_block_ids": source_ids, "sources": sources,
            "metadata": {**metadata, "page_start": min(pages), "page_end": max(pages),
                         "section_path": section, "section_paths": sections,
                         "unit": chunk.get("unit"), "unit_inheritance": chunk.get("unit_inheritance"), "currency": None},
            "token_count": len(tokenizer.encode(text, add_special_tokens=False).ids),
            "search_token_count_with_special_tokens": length,
            "embedding_input_limit": embedding_max_tokens,
            "embedding_ready": length <= embedding_max_tokens and not chunk.get("review_required", False),
            "review_required": chunk.get("review_required", False),
            "over_embedding_budget": length > embedding_max_tokens,
            "structure": {k: chunk[k] for k in ("header", "raw_header", "header_display_adjustments", "display_sections",
                           "rows", "footnotes", "header_sources", "original_header_rows", "structure_refs", "parsing_provenance", "unit_source", "title_source") if k in chunk},
            "window": {k: chunk[k] for k in ("token_start", "token_end", "run_index", "overlap_with_previous") if k in chunk}}


def process_document(job):
    path, data, tokenizer_path = Path(job["path"]), Path(job["data"]), Path(job["tokenizer"])
    raw_root = data / "raw_pdfs"
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    doc_id = "sha256:" + digest
    parsed_dir = data / "parsed_md" / digest
    chunks_path = data / "chunks" / f"{digest}.jsonl"
    parents_path = data / "chunks" / "parents" / f"{digest}.jsonl"
    parser_mode = 'hybrid' if job.get('visual_model_dir') else 'rules_only'
    config = {"parser_version": PARSER_VERSION, "parser_mode": parser_mode, "table_processing_version": TABLE_PROCESSING_VERSION, "text_chunk_size": 512, "text_overlap": 100,
              "table_max_chars": 1800, "embedding_max_tokens": 512,
              "tokenizer_sha256": hashlib.sha256(tokenizer_path.read_bytes()).hexdigest(), "opencc": "t2s"}
    if job.get('visual_model_dir'):
        from src.ingestion.hybrid_pdf import HYBRID_VERSION
        model_dir=Path(job['visual_model_dir'])
        config['visual_fallback']={'version':HYBRID_VERSION,'models':{
            name:hashlib.sha256((model_dir/name).read_bytes()).hexdigest() for name in ['layout.onnx','tsr.onnx']}}
        config['visual_fallback']['table_backend']=job.get('table_backend','native')
        if job.get('table_backend')=='ragflow':
            from src.ingestion.ragflow_table_backend import BACKEND_VERSION,UPSTREAM_COMMIT
            config['visual_fallback'].update(backend_version=BACKEND_VERSION,upstream_commit=UPSTREAM_COMMIT)
    signature = hashlib.sha256(json.dumps(config, sort_keys=True).encode()).hexdigest()
    summary_path = parsed_dir / "processing_status.json"
    if not job.get("force") and summary_path.exists() and chunks_path.exists() and parents_path.exists():
        prior = json.loads(summary_path.read_text(encoding="utf-8"))
        if prior.get("config_signature") == signature and prior.get("status") in {"completed", "completed_with_review"}:
            return {**prior, "cached": True}
    converter, tokenizer = OpenCC("t2s"), load_tokenizer(tokenizer_path)
    pages, diagnostics, details = parse_pdf(path)
    visual_report=None
    if job.get('visual_model_dir'):
        from src.ingestion.hybrid_pdf import apply_visual_fallback
        visual_report=apply_visual_fallback(path,pages,diagnostics,job['visual_model_dir'],
            table_backend=job.get('table_backend','native'),
            progress=lambda message:print(json.dumps({'source_file':path.name,**message},ensure_ascii=False),flush=True))
    blocks = link_page_blocks(pages, doc_id)
    section = None
    page_sections = {p["pdf_page"]: p.get("bookmark_section") for p in pages}
    for b in blocks:
        page_bookmark = page_sections.get(b["page"])
        if page_bookmark:
            b["section_path"] = page_bookmark
            b["section_path_status"] = "bookmark_toc"
        else:
            if b["chunk_type"] == "text" and heading(b["content"]) and len(b["content"]) < 140:
                section = b["content"]
            b["section_path"] = section
            b["section_path_status"] = "nearest_heading_rule" if section else "unknown"
    # Expose the resolved section at page level so table metadata binding can
    # apply same-section unit inheritance even without PDF bookmarks. Uses the
    # page's last block, which reflects the section in effect on that page.
    resolved_sections = {}
    for b in blocks:
        resolved_sections[b["page"]] = b.get("section_path")
    for p in pages:
        p["section_path"] = resolved_sections.get(p["pdf_page"]) or p.get("bookmark_section") or None
    tables, table_parts, decisions = process_tables(pages)
    text_parts = chunk_body(pages, tokenizer)
    metadata = infer_metadata(path, raw_root, details, converter)
    metadata.update(doc_id=doc_id, sha256=digest, page_count=details["total_pages"],
                    parser_config=config, tokenizer=tokenizer_metadata(tokenizer_path))
    lookup = {b["block_id"]: b for b in blocks}
    records = [export_record(c, metadata, lookup, converter, tokenizer) for c in text_parts + table_parts]
    parents = [{"parent_id": f"{doc_id}:parent:{t['table_id']}", "doc_id": doc_id, "parent_type": "logical_table",
                "source_pages": t["source_pages"], "source_block_ids": t["fragment_ids"], "table": t} for t in tables]
    # Never silently truncate an oversize row/table/text input for embedding.
    over = sum(r["over_embedding_budget"] for r in records)
    if over:
        diagnostics.append({"kind": "embedding_budget_exceeded", "severity": "review", "count": over,
                            "detail": "Retained complete evidence; not eligible for embedding until a smaller budget is configured"})
    for d in decisions:
        if d["status"] == "needs_review":
            diagnostics.append({"kind": "cross_page_table_needs_review", "severity": "review", **d})
    for r in records:
        if not all(s in lookup for s in r["source_block_ids"]):
            raise ValueError("Unresolved source block ID")
        if len(r["sources"]) == 0:
            raise ValueError("Missing chunk provenance")
    if len({r["chunk_id"] for r in records}) != len(records):
        raise ValueError("Duplicate chunk IDs")
    document = [f"# {path.stem}", f"doc_id: `{doc_id}`"]
    for page in pages:
        document.append(f"## PDF 第 {page['pdf_page']} 页")
        for b in page["blocks"]:
            document.extend([f"<!-- {b['block_id']} bbox={b['bbox']} -->", b["content"]])
    parsed_dir.mkdir(parents=True, exist_ok=True)
    if visual_report is not None:dump(parsed_dir/'visual_fallback.json',visual_report)
    (parsed_dir / "document.md").write_text("\n\n".join(document), encoding="utf-8")
    for filename, value in [("metadata.json", metadata), ("parsed_pages.json", pages), ("blocks.json", blocks),
                             ("logical_tables.json", tables), ("merge_decisions.json", decisions), ("diagnostics.json", diagnostics)]:
        dump(parsed_dir / filename, value)
    jsonl(chunks_path, records)
    jsonl(parents_path, parents)
    status = {"doc_id": doc_id, "sha256": digest, "source_file": path.relative_to(raw_root).as_posix(),
              "status": "completed_with_review" if diagnostics or metadata["metadata_status"] == "needs_review" else "completed",
              "config_signature": signature, "parser_mode": parser_mode, "page_count": len(pages), "block_count": len(blocks),
              "table_fragments": sum(len(p["tables"]) for p in pages), "logical_tables": len(tables),
              "table_chunks": len(table_parts), "text_chunks": len(text_parts), "chunks": len(records),
              "over_embedding_budget": over, "diagnostic_count": len(diagnostics),
              "low_text_pages": [d["page"] for d in diagnostics if d["kind"] == "low_text_page"],
              "coordinate_review_pages": [d["page"] for d in diagnostics if d["kind"] == "coordinate_mapping_required"],
              "merged_tables": sum(d["status"] == "merged_by_rule" for d in decisions),
              "finished_at": datetime.now(timezone.utc).isoformat(), "cached": False}
    if visual_report is not None:
        status['visual_fallback']={k:visual_report[k] for k in ['hybrid_version','attempted_pages','accepted_tables']}
    dump(summary_path, status)
    return status

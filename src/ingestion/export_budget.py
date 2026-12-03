"""Re-export parsed evidence with measured embedding input budgets; no reparse."""
import json
from pathlib import Path
import shutil

from opencc import OpenCC
from src.ingestion.corpus_ingestion import dump, jsonl, export_record
from src.ingestion.table_processing import table_chunks
from src.ingestion.text_chunking import load_tokenizer, chunk_body

EXPORT_VERSION = "measured-input-v7-empty-display"


def fit_text(pages, metadata, lookup, converter, tokenizer):
    # Keep requested 512-token evidence baseline separately; reserve enough for
    # the largest possible known heading/company prefix, special tokens and a
    # small boundary margin. Record the actual budget rather than calling it 512.
    prefixes = [" ".join(metadata["companies"] + ([b["section_path"]] if b.get("section_path") else []))
                for b in lookup.values()]
    reserve = max((len(tokenizer.encode(p+"\n", add_special_tokens=True).ids) for p in prefixes), default=2)+4
    budget = min(512, 512-reserve)
    if budget <= 100:
        raise ValueError("Metadata prefix too large to preserve 100-token overlap")
    while True:
        raw = chunk_body(pages, tokenizer, budget, 100)
        records = [export_record(c, metadata, lookup, converter, tokenizer) for c in raw]
        if all(not r["over_embedding_budget"] for r in records):
            return raw, records, budget
        budget -= 8
        if budget <= 100:
            raise ValueError("Could not fit normalized body text with required overlap")


def fit_tables(tables, metadata, lookup, converter, tokenizer):
    records = []
    budgets = {}
    for table in tables:
        budget = 1800
        while True:
            candidates = table_chunks([table], max_chars=budget)
            exported = [export_record(c, metadata, lookup, converter, tokenizer) for c in candidates]
            too_long = [r for r in exported if r["over_embedding_budget"]]
            if not too_long or budget <= 80 or all(len(r["structure"]["rows"]) <= 1 for r in too_long):
                records.extend(exported)
                budgets[table["table_id"]] = budget
                break
            budget = max(80, int(budget*.75))
    return records, budgets


def finalize_document(data, status, force=False):
    data = Path(data)
    digest = status["sha256"]
    parsed = data / "parsed_md" / digest
    target = data / "chunks" / f"{digest}.jsonl"
    prior = json.loads((parsed / "processing_status.json").read_text(encoding="utf-8"))
    if not force and prior.get("export_version") == EXPORT_VERSION:
        return prior
    baseline = data / "chunks/baseline_512" / target.name
    baseline.parent.mkdir(parents=True, exist_ok=True)
    # A fresh parse writes new 512-token baseline records to target. Refresh
    # the baseline too, otherwise experiments compare different parse versions.
    if not baseline.exists() or not prior.get('export_version'):
        shutil.copyfile(target, baseline)
    pages = json.loads((parsed / "parsed_pages.json").read_text(encoding="utf-8"))
    metadata = json.loads((parsed / "metadata.json").read_text(encoding="utf-8"))
    from src.ingestion.table_processing import process_tables
    tables, _, decisions = process_tables(pages)
    dump(parsed / "logical_tables.json", tables)
    dump(parsed / "merge_decisions.json", decisions)
    jsonl(data / "chunks/parents" / f"{digest}.jsonl", [
        {"parent_id": f"{status['doc_id']}:parent:{t['table_id']}", "doc_id": status['doc_id'],
         "parent_type": "logical_table", "source_pages": t['source_pages'],
         "source_block_ids": t['fragment_ids'], "table": t} for t in tables])
    lookup = {b["block_id"]: b for p in pages for b in p["blocks"]}
    tokenizer = load_tokenizer(data / "tokenizers/bge-large-zh-v1.5/tokenizer.json")
    converter = OpenCC("t2s")
    raw_text, text_records, actual_budget = fit_text(pages, metadata, lookup, converter, tokenizer)
    table_records, table_budgets = fit_tables(tables, metadata, lookup, converter, tokenizer)
    diagnostics = json.loads((parsed / "diagnostics.json").read_text(encoding="utf-8"))
    diagnostics = [d for d in diagnostics if d['kind'] != 'cross_page_table_needs_review']
    diagnostics.extend({"kind": "cross_page_table_needs_review", "severity": "review", **d}
                       for d in decisions if d['status'] == 'needs_review')
    review_pages = {d["page"] for d in diagnostics if "page" in d and d["kind"] in {
        "coordinate_mapping_required", "table_extraction_failed", "wide_table_check"}}
    records = text_records + table_records
    for record in records:
        page_review = bool(review_pages.intersection(record["source_pages"]))
        record["parser_page_review_required"] = page_review
        record["review_required"] |= page_review
        record["embedding_ready"] &= not page_review
        record["chunking"] = {"requested_body_tokens": 512, "effective_body_tokens": actual_budget,
                              "overlap": 100, "embedding_input_limit": 512, "export_version": EXPORT_VERSION}
    if len({r["chunk_id"] for r in records}) != len(records):
        raise ValueError("Duplicate budgeted chunk IDs")
    jsonl(target, records)
    text_preview = ["# 正文检索块", f"预留前缀与特殊 token 后的正文预算：{actual_budget}；重叠：100。"]
    for r in text_records:
        text_preview.extend([f"## {r['chunk_id']}", f"来源页：{r['source_pages']}；输入 tokens：{r['search_token_count_with_special_tokens']}", r["text"]])
    (parsed / "text_chunks.md").write_text("\n\n".join(text_preview), encoding="utf-8")
    table_preview = ["# 表格检索块", "整行保护；含前缀和特殊 token 的输入超限才进一步拆分。"]
    for r in table_records:
        table_preview.extend([f"## {r['chunk_id']}",
                              f"来源页：{r['source_pages']}；输入 tokens：{r['search_token_count_with_special_tokens']}；超限：{r['over_embedding_budget']}", r.get('display_text', r['text'])])
    (parsed / "table_chunks.md").write_text("\n\n".join(table_preview), encoding="utf-8")
    dump(parsed / "text_chunks.json", raw_text)
    over = sum(r["over_embedding_budget"] for r in records)
    diagnostics = [d for d in diagnostics if d["kind"] != "embedding_budget_exceeded"]
    if over:
        diagnostics.append({"kind": "embedding_budget_exceeded", "severity": "review", "count": over,
                            "detail": "Complete single rows/necessary header or notes cannot fit; retained without truncation"})
    dump(parsed / "diagnostics.json", diagnostics)
    metadata["export_config"] = {"version": EXPORT_VERSION, "effective_body_tokens": actual_budget,
                                  "requested_body_tokens": 512, "overlap": 100,
                                  "table_character_budgets": table_budgets}
    dump(parsed / "metadata.json", metadata)
    status = {**status, "logical_tables": len(tables),
              "merged_tables": sum(d['status'] == 'merged_by_rule' for d in decisions),
              "export_version": EXPORT_VERSION, "baseline_chunks": status.get("baseline_chunks", status["chunks"]),
              "baseline_over_embedding_budget": status["over_embedding_budget"],
              "effective_body_tokens": actual_budget, "text_chunks": len(text_records),
              "table_chunks": len(table_records), "chunks": len(records),
              "over_embedding_budget": over, "diagnostic_count": len(diagnostics)}
    dump(parsed / "processing_status.json", status)
    return status

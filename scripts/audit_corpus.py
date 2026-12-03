"""Read-only corpus integrity audit, emits an auditable summary and review list."""
import hashlib
import json
import re
from collections import Counter
from pathlib import Path
import sys
import pymupdf

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.ingestion.corpus_ingestion import dump
from src.ingestion.review_rules import missing_table_evidence, REVIEW_RULE_VERSION


def main():
    data = ROOT / "data"
    report = json.loads((data / "processing_report.json").read_text(encoding="utf-8"))
    if report.get("running"):
        raise RuntimeError("Wait for batch processing to finish")
    parent_ids = set()
    with (data / "chunks/parents.jsonl").open(encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            assert r["parent_id"] not in parent_ids
            parent_ids.add(r["parent_id"])
    errors, ids, stats, reviews, manifest = [], set(), Counter(), [], []
    by_doc = {}
    with (data / "chunks/all_chunks.jsonl").open(encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            if r["chunk_id"] in ids:
                errors.append({"kind": "duplicate_chunk", "chunk_id": r["chunk_id"]})
            ids.add(r["chunk_id"])
            if r["parent_id"] and r["parent_id"] not in parent_ids:
                errors.append({"kind": "unresolved_parent", "chunk_id": r["chunk_id"]})
            assert r["text"] and r["search_text"]
            assert r["metadata"]["page_start"] == min(r["source_pages"])
            assert r["metadata"]["page_end"] == max(r["source_pages"])
            stats[r["chunk_type"]] += 1
            stats["embedding_ready"] += r["embedding_ready"]
            stats["over_embedding_budget"] += r["over_embedding_budget"]
            by_doc.setdefault(r["doc_id"], []).append(r)
    diagnostics = Counter()
    for status in report["finished"]:
        path = data / "raw_pdfs" / status["source_file"]
        assert hashlib.sha256(path.read_bytes()).hexdigest() == status["sha256"]
        parsed = data / "parsed_md" / status["sha256"]
        blocks = json.loads((parsed / "blocks.json").read_text(encoding="utf-8"))
        lookup = {b["block_id"]: b for b in blocks}
        assert len(lookup) == len(blocks)
        for block in blocks:
            for key, opposite in [("previous_block_id", "next_block_id"), ("next_block_id", "previous_block_id")]:
                if block[key]:
                    assert lookup[block[key]][opposite] == block["block_id"]
                    assert lookup[block[key]]["page"] == block["page"]
        for chunk in by_doc.get(status["doc_id"], []):
            assert all(b in lookup for b in chunk["source_block_ids"])
            assert all(s["block_id"] in lookup for s in chunk["sources"])
            assert all(1 <= p <= status["page_count"] for p in chunk["source_pages"])
        ds = json.loads((parsed / "diagnostics.json").read_text(encoding="utf-8"))
        review_ds = [d for d in ds if d.get('severity','review') == 'review']
        info_ds = [d for d in ds if d.get('severity','review') != 'review']
        diagnostics.update(d["kind"] for d in review_ds)
        # Numeric pages without recovered table structure deserve a visual check;
        # retained text is not proof that financial column alignment is correct.
        per_page = {}
        for b in blocks:
            per_page.setdefault(b["page"], []).append(b)
        numeric_without_tables, suspected, suppressed = [], [], []
        with pymupdf.open(path) as doc:
            for n,page_blocks in per_page.items():
                numeric_lines = sum(len(re.findall(r"\d[\d,]*\.\d+|\d+,\d{3}", b["content"])) >= 2
                                    for b in page_blocks if b['chunk_type']=='text')
                if numeric_lines<3:
                    continue
                tables=[b for b in page_blocks if b['chunk_type']=='table']
                evidence=missing_table_evidence(doc[n-1],tables)
                if evidence:
                    numeric_without_tables.append(n)
                    suspected.extend({'page':n,**e} for e in evidence)
                else:
                    suppressed.append(n)
        diagnostics["numeric_pages_without_table_structure"] += len(numeric_without_tables)
        metadata = json.loads((parsed / "metadata.json").read_text(encoding="utf-8"))
        manifest.append({"doc_id": status["doc_id"], "source_file": status["source_file"],
                         "metadata_file": f"parsed_md/{status['sha256']}/metadata.json",
                         "companies": metadata["companies"], "industry": metadata["industry"],
                         "doc_type": metadata["doc_type"], "metadata_status": metadata["metadata_status"],
                         "status": status["status"]})
        reviews.append({"source_file": status["source_file"], "doc_id": status["doc_id"],
                        "metadata_needs_review": metadata.get('metadata_status') == 'needs_review',
                        "diagnostics": dict(Counter(d["kind"] for d in review_ds)),
                        "processing_statistics": dict(Counter(d['kind'] for d in info_ds)),
                        "visual_fallback":status.get('visual_fallback'),
                        "visual_review_items":[d for d in review_ds if d['kind'] in
                            {'visual_candidate_needs_review','visual_fallback_failed'}],
                        "review_rule_version": REVIEW_RULE_VERSION,
                        "suspected_missing_tables": suspected,
                        "numeric_pages_without_structure_evidence": suppressed,
                        "over_embedding_budget": status["over_embedding_budget"],
                        "over_embedding_budget_items":[{
                            'chunk_id':c['chunk_id'],'source_pages':c['source_pages'],
                            'input_tokens':c['search_token_count_with_special_tokens'],
                            'input_limit':c['embedding_input_limit']}
                            for c in by_doc.get(status['doc_id'],[]) if c.get('over_embedding_budget')],
                        "low_text_pages": status["low_text_pages"],
                        "numeric_pages_without_table_structure": numeric_without_tables,
                        "coordinate_review_pages": status["coordinate_review_pages"]})
    assert len(ids) == report["total_chunks"]
    audit = {"integrity_passed": not errors, "processed_documents": report["processed"],
             "failed_documents": report["failed"], "unique_chunks": len(ids), "parents": len(parent_ids),
             "counts": dict(stats), "diagnostics": dict(diagnostics), "errors": errors,
             "source_hashes_unchanged": True,
             "scope": "Structural integrity only; not manual verification of all cells or financial metadata"}
    dump(data / "corpus_audit.json", audit)
    dump(data / "review_queue.json", reviews)
    dump(data / "document_manifest.json", manifest)
    print(json.dumps(audit, ensure_ascii=False), flush=True)
    if errors:
        raise SystemExit(1)


if __name__ == "__main__":
    main()

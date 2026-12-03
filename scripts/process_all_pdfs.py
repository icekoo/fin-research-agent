"""Batch process all PDFs, then rebuild JSONL aggregates without append duplicates."""
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import hashlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.ingestion.corpus_ingestion import dump, process_document


def merge_jsonl(paths, target, id_key):
    temp = target.with_name(target.name + ".tmp")
    seen = set()
    with temp.open("w", encoding="utf-8", newline="\n") as out:
        for path in paths:
            with path.open(encoding="utf-8") as stream:
                for line in stream:
                    record = json.loads(line)
                    if record[id_key] in seen:
                        raise ValueError("Duplicate ID in corpus export")
                    seen.add(record[id_key])
                    out.write(line.rstrip("\n") + "\n")
    temp.replace(target)
    return len(seen)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data", type=Path, default=ROOT / "data")
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--force", action="store_true")
    mode=ap.add_mutually_exclusive_group()
    mode.add_argument('--hybrid', action='store_true', dest='hybrid', help='Rule-first visual fallback (default)')
    mode.add_argument('--rules-only', action='store_false', dest='hybrid', help='Disable visual fallback')
    ap.set_defaults(hybrid=True)
    ap.add_argument('--table-backend',choices=['native','ragflow'],default='native',help='Visual assembly backend; ragflow is experimental')
    ap.add_argument("--limit", type=int)
    args = ap.parse_args()
    if not args.hybrid and args.table_backend!='native':
        ap.error('--table-backend ragflow cannot be combined with --rules-only')
    data = args.data.resolve()
    files = sorted(p for p in (data / "raw_pdfs").rglob("*") if p.is_file() and p.suffix.lower() == ".pdf")
    if args.limit:
        files = files[:args.limit]
    if not files:
        raise ValueError("No PDFs found")
    tokenizer = data / "tokenizers/bge-large-zh-v1.5/tokenizer.json"
    if not tokenizer.exists():
        raise FileNotFoundError(tokenizer)
    for name in ("parsed_md", "chunks", "index"):
        (data / name).mkdir(parents=True, exist_ok=True)
    model_dir=None
    if args.hybrid:
        from src.ingestion.deepdoc_visual import REVISION
        model_dir=data/'models/deepdoc'/REVISION
        for name in ['layout.onnx','tsr.onnx']:
            if not (model_dir/name).is_file():raise FileNotFoundError(model_dir/name)
    jobs = [{"path": str(p), "data": str(data), "tokenizer": str(tokenizer), "force": args.force,
             'visual_model_dir':str(model_dir) if model_dir else None,'table_backend':args.table_backend} for p in files]
    results, failures = [], []
    print(f"START {len(files)} PDFs; workers={args.workers}", flush=True)
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        futures = {pool.submit(process_document, job): job for job in jobs}
        for future in as_completed(futures):
            job = futures[future]
            try:
                result = future.result()
                results.append(result)
                print(json.dumps({"progress": f"{len(results)+len(failures)}/{len(files)}", **result}, ensure_ascii=False), flush=True)
            except Exception as exc:
                failure = {"source_file": str(Path(job['path']).relative_to(data / 'raw_pdfs')), "status": "failed",
                           "error": f"{type(exc).__name__}: {exc}"}
                failures.append(failure)
                print(json.dumps(failure, ensure_ascii=False), flush=True)
            dump(data / "processing_report.json", {"discovered": len(files), "finished": results, "failures": failures, "running": True})
    results.sort(key=lambda r: r["source_file"])
    from src.ingestion.export_budget import finalize_document
    finalized=[]
    for result in results:
        try:
            finalized.append(finalize_document(data,result))
        except Exception as exc:
            failures.append({'source_file':result['source_file'],'status':'export_failed',
                             'error':f'{type(exc).__name__}: {exc}'})
            print(json.dumps(failures[-1],ensure_ascii=False),flush=True)
    results=finalized
    # Same-content duplicates share doc_id and get indexed once, not overwritten twice.
    unique = {r["sha256"]: r for r in results}
    count = merge_jsonl([data / 'chunks' / f'{h}.jsonl' for h in sorted(unique)], data / 'chunks/all_chunks.jsonl', 'chunk_id')
    parent_count = merge_jsonl([data / 'chunks/parents' / f'{h}.jsonl' for h in sorted(unique)], data / 'chunks/parents.jsonl', 'parent_id')
    report = {"discovered": len(files), "processed": len(results), "failed": len(failures),
              "unique_documents": len(unique), "total_pages": sum(r['page_count'] for r in unique.values()),
              "total_chunks": count, "parents": parent_count,
              "over_embedding_budget": sum(r['over_embedding_budget'] for r in unique.values()),
              "finished": results, "failures": failures, "running": False}
    dump(data / "processing_report.json", report)
    dump(data / "chunks/chunking_config.json", {"schema_version": "1.0", "text_chunk_size": 512, "overlap": 100,
         "tokenizer": "BAAI/bge-large-zh-v1.5", "tokenizer_sha256": hashlib.sha256(tokenizer.read_bytes()).hexdigest(),
         "table_max_chars": 1800, "opencc": "t2s", "embedding_limit_including_special_tokens": 512,
         "overlength_policy": "retain and flag, never truncate; embedding_ready=false", "document_hashes": sorted(unique)})
    cfg = json.loads((data / "chunks/chunking_config.json").read_text(encoding="utf-8"))
    from src.ingestion.export_budget import EXPORT_VERSION
    cfg.update(export_version=EXPORT_VERSION, requested_body_tokens=512,
               effective_body_tokens_by_doc={r["doc_id"]: r.get("effective_body_tokens") for r in results},
               baseline_directory="baseline_512")
    dump(data / "chunks/chunking_config.json", cfg)
    print(json.dumps({k: v for k, v in report.items() if k not in {'finished', 'failures'}}, ensure_ascii=False), flush=True)
    if failures:
        raise SystemExit(1)


if __name__ == "__main__":
    main()

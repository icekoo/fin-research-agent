"""Refresh a named subset of the corpus in place, then rebuild aggregates.

Unlike process_all_pdfs.py, which merges only the documents it just processed,
this script refreshes the matched PDFs and then rebuilds all_chunks.jsonl /
parents.jsonl from *every* per-document chunk file on disk. The other documents
in the corpus therefore survive a subset run untouched.

Examples:
    python scripts/refresh_subset.py --match "美的集团" --match "格力电器"
    python scripts/refresh_subset.py --match appliance/filings/美的集团
"""
import argparse
import json
import shutil
import sys
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.ingestion.corpus_ingestion import process_document
from src.ingestion.export_budget import finalize_document


def merge_jsonl(paths, target, id_key):
    temp = target.with_name(target.name + ".tmp")
    seen = set()
    with temp.open("w", encoding="utf-8", newline="\n") as out:
        for path in paths:
            with path.open(encoding="utf-8") as stream:
                for line in stream:
                    record = json.loads(line)
                    if record[id_key] in seen:
                        raise ValueError(f"Duplicate {id_key} in corpus export: {record[id_key]}")
                    seen.add(record[id_key])
                    out.write(line.rstrip("\n") + "\n")
    temp.replace(target)
    return len(seen)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data", type=Path, default=ROOT / "data")
    ap.add_argument("--match", action="append", required=True,
                    help="Substring of the PDF path relative to raw_pdfs; repeatable")
    ap.add_argument("--workers", type=int, default=2)
    args = ap.parse_args()

    data = args.data.resolve()
    raw_root = data / "raw_pdfs"
    tokenizer = data / "tokenizers/bge-large-zh-v1.5/tokenizer.json"
    if not tokenizer.exists():
        raise FileNotFoundError(tokenizer)
    files = sorted(p for p in raw_root.rglob("*") if p.is_file() and p.suffix.lower() == ".pdf")
    selected = [p for p in files
                if any(m in p.relative_to(raw_root).as_posix() for m in args.match)]
    if not selected:
        raise SystemExit("No PDF matched: " + ", ".join(args.match))
    print(json.dumps({"selected": [p.relative_to(raw_root).as_posix() for p in selected]},
                     ensure_ascii=False), flush=True)

    jobs = [{"path": str(p), "data": str(data), "tokenizer": str(tokenizer), "force": True,
             "visual_model_dir": None, "table_backend": "native"} for p in selected]
    results, failures = [], []
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        futures = {pool.submit(process_document, job): job for job in jobs}
        for future in as_completed(futures):
            job = futures[future]
            try:
                result = future.result()
                results.append(result)
                print(json.dumps({"refreshed": result["source_file"], "pages": result["page_count"],
                                  "chunks": result["chunks"], "cached": result.get("cached", False)},
                                 ensure_ascii=False), flush=True)
            except Exception as exc:
                failure = {"source_file": Path(job["path"]).relative_to(raw_root).as_posix(),
                           "error": f"{type(exc).__name__}: {exc}"}
                failures.append(failure)
                print(json.dumps(failure, ensure_ascii=False), flush=True)

    for result in sorted(results, key=lambda r: r["source_file"]):
        digest = result["sha256"]
        # A fresh parse writes new 512-token baseline records; refresh the
        # experiment baseline from the same parse version before reshaping.
        shutil.copyfile(data / "chunks" / f"{digest}.jsonl",
                        data / "chunks/baseline_512" / f"{digest}.jsonl")
        finalize_document(data, result, force=True)

    chunk_paths = sorted(p for p in (data / "chunks").glob("*.jsonl") if len(p.stem) == 64)
    parent_paths = sorted(p for p in (data / "chunks/parents").glob("*.jsonl") if len(p.stem) == 64)
    total = merge_jsonl(chunk_paths, data / "chunks/all_chunks.jsonl", "chunk_id")
    parents = merge_jsonl(parent_paths, data / "chunks/parents.jsonl", "parent_id")
    print(json.dumps({"refreshed_docs": len(results), "failed": len(failures),
                      "per_document_files": len(chunk_paths), "all_chunks": total, "parents": parents},
                     ensure_ascii=False), flush=True)
    if failures:
        raise SystemExit(1)


if __name__ == "__main__":
    main()

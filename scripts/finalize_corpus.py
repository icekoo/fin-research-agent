"""Resume-safe measured-input export over existing parsed results."""
from concurrent.futures import ProcessPoolExecutor, as_completed
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.ingestion.corpus_ingestion import dump
from src.ingestion.export_budget import finalize_document, EXPORT_VERSION
from scripts.process_all_pdfs import merge_jsonl


def main():
    data = ROOT / "data"
    report = json.loads((data / "processing_report.json").read_text(encoding="utf-8"))
    if report.get("running"):
        raise RuntimeError("Wait for PDF parsing to finish")
    results = []
    with ProcessPoolExecutor(max_workers=2) as pool:
        futures = [pool.submit(finalize_document, data, s) for s in report["finished"]]
        for future in as_completed(futures):
            result = future.result()
            results.append(result)
            print(json.dumps({"progress": f"{len(results)}/{len(futures)}", "source_file": result["source_file"],
                              "effective_body_tokens": result["effective_body_tokens"], "chunks": result["chunks"],
                              "over_embedding_budget": result["over_embedding_budget"]}, ensure_ascii=False), flush=True)
    results.sort(key=lambda r: r["source_file"])
    count = merge_jsonl([data / "chunks" / f"{r['sha256']}.jsonl" for r in results], data / "chunks/all_chunks.jsonl", "chunk_id")
    parent_count = merge_jsonl([data / "chunks/parents" / f"{r['sha256']}.jsonl" for r in results], data / "chunks/parents.jsonl", "parent_id")
    report.update(finished=results, total_chunks=count, parents=parent_count,
                  over_embedding_budget=sum(r["over_embedding_budget"] for r in results), export_version=EXPORT_VERSION)
    dump(data / "processing_report.json", report)
    config_path = data / "chunks/chunking_config.json"
    config = json.loads(config_path.read_text(encoding="utf-8"))
    config.update(export_version=EXPORT_VERSION, requested_body_tokens=512,
                  effective_body_tokens_by_doc={r["doc_id"]: r["effective_body_tokens"] for r in results},
                  baseline_directory="baseline_512", overlength_policy="reserve text input space; split long tables by whole rows; retain unresolved oversized rows with flag")
    dump(config_path, config)
    print(json.dumps({"documents": len(results), "total_chunks": count,
                      "remaining_overlength": report["over_embedding_budget"]}, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()

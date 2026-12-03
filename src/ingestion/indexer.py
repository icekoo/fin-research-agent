"""Build the local hybrid-retrieval index (BM25 + optional dense vectors).

Design constraints for this project:

* no torch / sentence-transformers / faiss -- dense vectors come from an
  OpenAI-compatible embedding endpoint and are scored with NumPy;
* BM25 always indexes ``search_text`` (already traditional->simplified) while
  the original ``text`` is returned to downstream consumers;
* chunks with ``embedding_ready=false`` stay in BM25 but are excluded from the
  dense matrix, so the pipeline never crashes on over-budget chunks.

Usage::

    python -m src.ingestion.indexer --mode bm25
    python -m src.ingestion.indexer --match 美的集团 --match 格力电器 --index-dir data/index_mvp
"""
from __future__ import annotations

import argparse
import json
import pickle
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence

import numpy as np

from src.retrieval.embedding_client import EmbeddingClient
from src.retrieval.periods import enrich_record_period
from src.retrieval.tokenization import compact_parent, compact_record, load_jsonl, tokenize, write_jsonl

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CHUNKS = REPO_ROOT / "data" / "chunks" / "all_chunks.jsonl"
DEFAULT_INDEX_DIR = REPO_ROOT / "data" / "index"
MVP_INDEX_DIR = REPO_ROOT / "data" / "index_mvp"
INDEX_SCHEMA_VERSION = "rag-index-v2-period-metadata"
EMBED_MAX_CHARS = 6000


def _log(message: str) -> None:
    print(message, flush=True)


def filter_chunks(records: Iterable[Dict[str, Any]], matches: Optional[Sequence[str]] = None,
                  limit: Optional[int] = None) -> List[Dict[str, Any]]:
    """Keep records whose source file / doc key contains any of ``matches``."""
    matches = [m for m in (matches or []) if m]
    kept = []
    for record in records:
        if matches:
            meta = record.get("metadata") or {}
            haystack = " ".join(str(x or "") for x in (
                meta.get("source_file"), meta.get("doc_key"), record.get("doc_id")))
            if not any(m in haystack for m in matches):
                continue
        kept.append(record)
        if limit and len(kept) >= limit:
            break
    return kept


def _resolve_index_dir(index_dir: Optional[Path], matches: Optional[Sequence[str]]) -> Path:
    if index_dir is not None:
        return Path(index_dir)
    return MVP_INDEX_DIR if matches else DEFAULT_INDEX_DIR


def build_index(chunks_path: Path = DEFAULT_CHUNKS,
                index_dir: Optional[Path] = None,
                matches: Optional[Sequence[str]] = None,
                mode: str = "auto",
                embedding_client: Optional[EmbeddingClient] = None,
                batch_size: int = 32,
                limit: Optional[int] = None,
                progress: bool = True) -> Dict[str, Any]:
    """Build and persist an index; returns its metadata dict."""
    if mode not in {"auto", "bm25", "dense", "hybrid"}:
        raise ValueError(f"unsupported mode: {mode}")
    chunks_path = Path(chunks_path)
    target_dir = _resolve_index_dir(index_dir, matches)
    target_dir.mkdir(parents=True, exist_ok=True)

    started = time.time()
    raw_records = load_jsonl(chunks_path)
    records = filter_chunks(raw_records, matches, limit)
    if not records:
        raise ValueError(f"no chunks selected from {chunks_path} (matches={matches})")
    compact = [compact_record(r) for r in records]
    # Backfill fiscal_period / report_year so the persisted index is queryable by
    # period without re-parsing filenames on every request.
    compact = [enrich_record_period(r) for r in compact]

    tokens = [tokenize(r["search_text"]) for r in compact]
    write_jsonl(target_dir / "chunks.jsonl", compact)
    with open(target_dir / "bm25_tokens.pkl", "wb") as handle:
        pickle.dump(tokens, handle, protocol=4)

    # Keep parent tables next to the index so table fragments can be expanded
    # back to their full logical table without re-parsing the corpus. Only the
    # parents actually referenced by the selected chunks are written, and the
    # bbox/provenance payload is stripped (see compact_parent).
    parent_source = chunks_path.parent / "parents.jsonl"
    if parent_source.exists():
        referenced = {r.get("parent_id") for r in compact if r.get("parent_id")}
        parents = [compact_parent(p) for p in load_jsonl(parent_source)
                   if p.get("parent_id") in referenced]
        write_jsonl(target_dir / "parents.jsonl", parents)

    # Dense encoding: ``auto`` degrades to BM25-only when credentials are absent
    # or any client error occurs. An explicit ``dense``/``hybrid`` request fails
    # loudly instead, so a broken key never silently yields a BM25-only index
    # that looks like a successful hybrid build.
    dense_ready = False
    dense_ids: List[str] = []
    dense_notes = ""
    if mode in {"auto", "dense", "hybrid"}:
        client = embedding_client if embedding_client is not None else EmbeddingClient.from_env(batch_size=batch_size)
        if isinstance(client, EmbeddingClient):
            # Keep the client-side batching aligned with --batch-size.
            client.batch_size = max(1, int(batch_size))
        strict = mode in {"dense", "hybrid"}
        if not getattr(client, "available", False):
            dense_notes = "embedding api not configured; bm25-only"
            if strict:
                raise RuntimeError("dense/hybrid mode requested but EMBEDDING_API_KEY / "
                                   "EMBEDDING_MODEL are not configured")
        else:
            dense_records = [r for r in compact if r.get("embedding_ready")]
            dense_ids = [r["chunk_id"] for r in dense_records]
            if dense_records:
                try:
                    vectors = []
                    step = max(1, batch_size)
                    for start in range(0, len(dense_records), step):
                        batch = dense_records[start:start + step]
                        texts = [(r.get("search_text") or "")[:EMBED_MAX_CHARS] for r in batch]
                        vectors.append(client.embed(texts))
                        if progress:
                            _log(f"  embedded {min(start + len(batch), len(dense_records))}/{len(dense_records)}")
                    matrix = np.vstack(vectors).astype(np.float32)
                    np.save(target_dir / "dense_embeddings.npy", matrix)
                    with open(target_dir / "dense_ids.json", "w", encoding="utf-8") as handle:
                        json.dump(dense_ids, handle, ensure_ascii=False)
                    dense_ready = True
                except Exception as exc:  # noqa: BLE001 - degrade, never break the build
                    dense_notes = f"dense build failed, bm25-only: {exc}"
                    dense_ids = []
                    progress and _log(f"  ! {dense_notes}")
                    if strict:
                        raise

    elapsed = round(time.time() - started, 2)
    period_dist: Dict[str, int] = {}
    doc_periods: Dict[str, str] = {}
    for record in compact:
        meta_rec = record.get("metadata") or {}
        key = "%s/%s" % (meta_rec.get("fiscal_period") or "unknown",
                         meta_rec.get("report_year") or "-")
        period_dist[key] = period_dist.get(key, 0) + 1
        doc_periods[str(meta_rec.get("source_file") or "")] = key
    meta = {
        "schema_version": INDEX_SCHEMA_VERSION,
        "built_at": datetime.now(timezone.utc).isoformat(),
        "chunks_file": str(chunks_path),
        "index_dir": str(target_dir),
        "source_chunk_count": len(raw_records),
        "chunk_count": len(compact),
        "matches": list(matches or []),
        "requested_mode": mode,
        "mode": "hybrid" if dense_ready else "bm25",
        "bm25_ready": True,
        "dense_ready": dense_ready,
        "dense_count": len(dense_ids),
        "dense_skipped_not_ready": sum(1 for r in compact if not r.get("embedding_ready")),
        "embedding_model": getattr(embedding_client, "model", None) if embedding_client is not None else
        (EmbeddingClient.from_env().model if dense_ready else None),
        "dense_notes": dense_notes or None,
        "period_distribution": dict(sorted(period_dist.items())),
        "document_periods": dict(sorted(doc_periods.items())),
        "build_seconds": elapsed,
    }
    with open(target_dir / "meta.json", "w", encoding="utf-8") as handle:
        json.dump(meta, handle, ensure_ascii=False, indent=2)

    if progress:
        _log(f"[index] {meta['chunk_count']} chunks -> {target_dir} "
             f"(mode={meta['mode']}, dense={meta['dense_count']}, {elapsed}s)")
        if meta["dense_skipped_not_ready"]:
            _log(f"[index] skipped {meta['dense_skipped_not_ready']} chunks with embedding_ready=false")
    return meta


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Build BM25 + optional dense index for chunks.")
    parser.add_argument("--chunks", type=Path, default=DEFAULT_CHUNKS)
    parser.add_argument("--index-dir", type=Path, default=None,
                        help="Default: data/index (full) or data/index_mvp when --match is used.")
    parser.add_argument("--match", action="append", default=None,
                        help="Only index documents whose path/doc_key contains this string.")
    parser.add_argument("--mode", choices=["auto", "bm25", "dense", "hybrid"], default="auto")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--limit", type=int, default=None)
    args = parser.parse_args(argv)

    meta = build_index(chunks_path=args.chunks, index_dir=args.index_dir, matches=args.match,
                       mode=args.mode, batch_size=args.batch_size, limit=args.limit)
    print(json.dumps(meta, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

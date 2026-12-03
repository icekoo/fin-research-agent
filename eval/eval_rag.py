"""Minimal retrieval evaluation: Recall@k / Hit@k / MRR over labelled questions.

Run after building the index::

    python -m src.ingestion.indexer --match 美的集团 --match 格力电器
    python eval/eval_rag.py --index-dir data/index_mvp --top-k 5

Gold labels are ``{doc, pages}`` pairs; a retrieved chunk counts as a hit when
its source document matches and its ``source_pages`` overlap the gold pages.

Report naming: when ``--report`` is omitted the file is derived from the run
itself (``<index-tag>_<mode>_top<k>[_nofilter][_nodiv].json``), so a hybrid run
never clobbers the frozen ``bm25_baseline.json``.
"""
from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.retrieval.hybrid_retriever import HybridRetriever  # noqa: E402
from src.retrieval.tokenization import source_basename  # noqa: E402

DEFAULT_QUERIES = REPO_ROOT / "eval" / "mvp_queries.json"
DEFAULT_REPORT_DIR = REPO_ROOT / "eval" / "reports"
PERIOD_KEYS = ("fiscal_period", "period_type", "report_period", "report_year",
               "fiscal_year", "year")


def index_tag(index_dir: Path) -> str:
    """``data/index`` -> ``all``; ``data/index_mvp`` -> ``mvp``."""
    name = Path(index_dir).name
    if name.startswith("index_"):
        return name[len("index_"):] or "all"
    if name in {"index", "all", ""}:
        return "all"
    return name


def default_report_path(index_dir: Path, mode: str, top_k: int,
                        strip_period_filters: bool = False,
                        no_diversify: bool = False) -> Path:
    """Build a per-run report name so ablations never overwrite the baseline."""
    parts = [index_tag(index_dir), mode, f"top{top_k}"]
    if strip_period_filters:
        parts.append("nofilter")
    if no_diversify:
        parts.append("nodiv")
    return DEFAULT_REPORT_DIR / ("_".join(parts) + ".json")


def load_queries(path: Path) -> List[Dict[str, Any]]:
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    queries = payload["queries"] if isinstance(payload, dict) else payload
    if not queries:
        raise ValueError(f"no queries found in {path}")
    return queries


def strip_period_filters(filters: Optional[Dict[str, Any]]) -> Optional[Dict[str, Any]]:
    """Drop period keys so the same query set can be evaluated as an ablation."""
    if not filters:
        return filters
    return {k: v for k, v in filters.items() if k not in PERIOD_KEYS}


def gold_match(result: Dict[str, Any], gold: Dict[str, Any]) -> bool:
    gold_doc = source_basename(gold.get("doc") or "")
    result_doc = source_basename(result)
    if gold_doc and gold_doc not in result_doc and result_doc not in gold_doc:
        return False
    gold_pages = set(int(p) for p in gold.get("pages") or [])
    if not gold_pages:
        return True
    return bool(gold_pages & set(int(p) for p in result.get("source_pages") or []))


def evaluate(retriever: HybridRetriever, queries: Sequence[Dict[str, Any]],
             top_k: int = 5, drop_period_filters: bool = False,
             diversify_by_doc: bool = True) -> Dict[str, Any]:
    rows = []
    for query in queries:
        filters = query.get("filters")
        if drop_period_filters:
            filters = strip_period_filters(filters)
        results = retriever.search(query["question"], top_k=top_k, filters=filters,
                                   diversify_by_doc=diversify_by_doc)
        gold_items = query.get("gold") or []
        matched_gold = set()
        first_hit_rank = None
        details = []
        for rank, item in enumerate(results, start=1):
            hits = [i for i, gold in enumerate(gold_items) if gold_match(item, gold)]
            for i in hits:
                matched_gold.add(i)
            if hits and first_hit_rank is None:
                first_hit_rank = rank
            meta = item.get("metadata") or {}
            details.append({
                "rank": rank,
                "chunk_id": item.get("chunk_id"),
                "chunk_type": item.get("chunk_type"),
                "doc": source_basename(item),
                "pages": item.get("source_pages"),
                "section_path": meta.get("section_path"),
                "unit": meta.get("unit"),
                "score": round(float(item.get("score") or 0.0), 6),
                "bm25_score": None if item.get("bm25_score") is None else round(item["bm25_score"], 4),
                "dense_score": item.get("dense_score"),
                "gold_hit": bool(hits),
                "text_head": (item.get("text") or "")[:160].replace("\n", " "),
            })
        rows.append({
            "id": query.get("id"),
            "type": query.get("type"),
            "question": query["question"],
            "filters": filters,
            "hit": first_hit_rank is not None,
            "first_hit_rank": first_hit_rank,
            "recall": (len(matched_gold) / len(gold_items)) if gold_items else 0.0,
            "gold_count": len(gold_items),
            "matched_gold": sorted(matched_gold),
            "results": details,
        })

    count = max(1, len(rows))
    return {
        "summary": {
            "query_count": len(rows),
            "top_k": top_k,
            f"hit@{top_k}": round(sum(1 for r in rows if r["hit"]) / count, 4),
            f"recall@{top_k}": round(sum(r["recall"] for r in rows) / count, 4),
            "mrr": round(sum(1.0 / r["first_hit_rank"] for r in rows if r["first_hit_rank"]) / count, 4),
        },
        "queries": rows,
    }


def print_report(report: Dict[str, Any], retriever: HybridRetriever) -> None:
    info = retriever.describe()
    print(f"index: {info['index_dir']} | chunks={info['chunk_count']} | mode={info['mode']}"
          f" | dense={info['dense_count']}")
    print(f"summary: {json.dumps(report['summary'], ensure_ascii=False)}")
    print("-" * 100)
    for row in report["queries"]:
        mark = "HIT " if row["hit"] else "MISS"
        period = ""
        filters = row.get("filters") or {}
        if filters.get("fiscal_period") or filters.get("report_year"):
            period = f" [{filters.get('fiscal_period') or '-'}/{filters.get('report_year') or '-'}]"
        print(f"[{mark}] {row['id']} ({row['type']}) recall={row['recall']:.2f} "
              f"first_hit={row['first_hit_rank']}{period}")
        print(f"       Q: {row['question']}")
        for item in row["results"]:
            flag = "*" if item["gold_hit"] else " "
            section = (item.get("section_path") or "")[:34]
            print(f"    {flag} #{item['rank']} {item['doc'][:26]:26s} p{str(item['pages']):12s} "
                  f"{item['chunk_type']:5s} {section}")
        print("-" * 100)


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Evaluate retrieval recall on labelled questions.")
    parser.add_argument("--index-dir", type=Path, default=None)
    parser.add_argument("--queries", type=Path, default=DEFAULT_QUERIES)
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--mode", choices=["auto", "bm25", "hybrid", "dense"], default="auto")
    parser.add_argument("--report", type=Path, default=None,
                        help="Report path; defaults to "
                             "eval/reports/<index>_<mode>_top<k>[_nofilter][_nodiv].json")
    parser.add_argument("--no-report", action="store_true")
    parser.add_argument("--strip-period-filters", action="store_true",
                        help="Ablation: ignore fiscal_period/report_year filters (pre-v2 behaviour).")
    parser.add_argument("--no-diversify", action="store_true",
                        help="Ablation: disable per-document round-robin selection.")
    args = parser.parse_args(argv)

    index_dir = args.index_dir
    if index_dir is None:
        mvp = REPO_ROOT / "data" / "index_mvp"
        index_dir = mvp if (mvp / "meta.json").exists() else REPO_ROOT / "data" / "index"

    report_path = args.report or default_report_path(
        index_dir, args.mode, args.top_k,
        strip_period_filters=args.strip_period_filters,
        no_diversify=args.no_diversify,
    )

    retriever = HybridRetriever(index_dir=index_dir, mode=args.mode)
    queries = load_queries(args.queries)
    report = evaluate(retriever, queries, top_k=args.top_k,
                      drop_period_filters=args.strip_period_filters,
                      diversify_by_doc=not args.no_diversify)
    report["meta"] = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "retriever": retriever.describe(),
        "queries_file": str(args.queries),
        "report_path": None if args.no_report else str(report_path),
        "period_filters_applied": not args.strip_period_filters,
        "diversify_by_doc": not args.no_diversify,
    }
    print_report(report, retriever)

    if not args.no_report:
        report_path.parent.mkdir(parents=True, exist_ok=True)
        report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"report -> {report_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

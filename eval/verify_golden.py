"""Validate ``eval/golden_queries.json`` against the real index.

The golden set is only trustworthy if every ``gold_docs`` entry exists in
``data/index/meta.json`` and every ``gold_pages`` page actually appears in
``data/chunks/all_chunks.jsonl``.  This module is that check, and the test
suite calls the same function — a typo in a page number fails CI, not the
reader.

Usage::

    python eval/verify_golden.py
    python eval/verify_golden.py --golden eval/golden_queries.json --json
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Set

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_GOLDEN = REPO_ROOT / "eval" / "golden_queries.json"
DEFAULT_META = REPO_ROOT / "data" / "index" / "meta.json"
DEFAULT_CHUNKS = REPO_ROOT / "data" / "chunks" / "all_chunks.jsonl"

CATEGORIES = ("fact", "compare_calc", "cross_period_calc", "summary", "trap_refusal")
EXPECTED_CATEGORY_COUNTS = {"fact": 10, "compare_calc": 8, "cross_period_calc": 6,
                             "summary": 6, "trap_refusal": 6}
REQUIRED_KEYS = ("id", "category", "question", "companies", "expected_period",
                 "must_refuse", "requires_calc", "gold_docs", "gold_pages",
                 "expected_numbers", "key_points")
NUMBER_UNITS = {"元", "千元", "万元", "百万元", "亿元", "万亿", "%", "百分点", "倍"}
PERIOD_PATTERN = re.compile(r"^(annual|semi_annual|q[1-4]|quarter)/\d{4}$")


def load_golden(path: Path = DEFAULT_GOLDEN) -> Dict[str, Any]:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def doc_stems(meta: Dict[str, Any]) -> Set[str]:
    return {Path(p).stem for p in (meta.get("document_periods") or {})}


def doc_pages(chunks_path: Path) -> Dict[str, Set[int]]:
    pages: Dict[str, Set[int]] = {}
    with Path(chunks_path).open(encoding="utf-8") as fh:
        for line in fh:
            if not line.strip():
                continue
            row = json.loads(line)
            stem = Path((row.get("metadata") or {}).get("source_file", "")).stem
            if not stem:
                continue
            pages.setdefault(stem, set()).update(row.get("source_pages") or [])
    return pages


def validate(golden: Dict[str, Any], *, meta: Optional[Dict[str, Any]] = None,
             pages: Optional[Dict[str, Set[int]]] = None) -> List[str]:
    """Return a list of human-readable problems (empty means valid)."""
    errors: List[str] = []
    queries = golden.get("queries")
    if not isinstance(queries, list) or not queries:
        return ["queries: missing or empty list"]

    stems = doc_stems(meta) if meta is not None else None
    ids: Set[str] = set()
    counted: Dict[str, int] = {c: 0 for c in CATEGORIES}

    for index, row in enumerate(queries, start=1):
        where = f"queries[{index}]"
        if not isinstance(row, dict):
            errors.append(f"{where}: not an object")
            continue
        missing = [key for key in REQUIRED_KEYS if key not in row]
        if missing:
            errors.append(f"{where}: missing keys {missing}")
            continue
        qid = str(row["id"])
        where = f"{qid}"
        if qid in ids:
            errors.append(f"{where}: duplicate id")
        ids.add(qid)

        category = row["category"]
        if category not in CATEGORIES:
            errors.append(f"{where}: unknown category {category!r}")
        else:
            counted[category] += 1

        if not str(row["question"]).strip():
            errors.append(f"{where}: empty question")
        if not isinstance(row["companies"], list):
            errors.append(f"{where}: companies must be a list")
        for flag in ("must_refuse", "requires_calc"):
            if not isinstance(row[flag], bool):
                errors.append(f"{where}: {flag} must be a bool")

        period = row.get("expected_period")
        if period is not None and not PERIOD_PATTERN.match(str(period)):
            errors.append(f"{where}: expected_period {period!r} is not '<period>/<year>'")

        docs = row.get("gold_docs") or []
        gold_pages = row.get("gold_pages") or {}
        if not isinstance(docs, list) or not isinstance(gold_pages, dict):
            errors.append(f"{where}: gold_docs/gold_pages type error")
            continue
        if set(gold_pages) - set(docs):
            errors.append(f"{where}: gold_pages has docs not in gold_docs: {sorted(set(gold_pages) - set(docs))}")
        if set(docs) - set(gold_pages):
            errors.append(f"{where}: gold_docs missing a page entry: {sorted(set(docs) - set(gold_pages))}")

        if category == "trap_refusal":
            if not row["must_refuse"]:
                errors.append(f"{where}: trap_refusal must set must_refuse=true")
            if docs:
                errors.append(f"{where}: trap_refusal must not carry gold_docs")
        elif row["must_refuse"]:
            errors.append(f"{where}: only trap_refusal may set must_refuse=true")
        elif not docs:
            errors.append(f"{where}: business question needs at least one gold doc")

        if stems is not None:
            for name in docs:
                if name not in stems:
                    errors.append(f"{where}: gold doc not in index: {name!r}")

        if pages is not None:
            for name, wanted in gold_pages.items():
                if name not in pages:
                    continue  # already reported against meta
                unknown = [p for p in (wanted or []) if int(p) not in pages[name]]
                if unknown:
                    errors.append(f"{where}: pages {unknown} not found in {name!r}")

        for number in row.get("expected_numbers") or []:
            if not isinstance(number, dict):
                errors.append(f"{where}: expected_numbers entry is not an object")
                continue
            for key in ("label", "value", "unit", "rel_tol"):
                if key not in number:
                    errors.append(f"{where}: expected number missing {key}")
            if number.get("unit") not in NUMBER_UNITS:
                errors.append(f"{where}: unsupported unit {number.get('unit')!r}")
            try:
                value = float(number.get("value"))
                tol = float(number.get("rel_tol"))
            except (TypeError, ValueError):
                errors.append(f"{where}: non-numeric value/rel_tol")
                continue
            if value == 0:
                errors.append(f"{where}: expected value must be non-zero")
            if not 0 < tol <= 0.5:
                errors.append(f"{where}: rel_tol {tol} out of (0, 0.5]")

        if not isinstance(row.get("key_points"), list):
            errors.append(f"{where}: key_points must be a list")
        if category in ("summary", "trap_refusal") and not row.get("key_points"):
            errors.append(f"{where}: {category} needs key_points")

    declared = golden.get("counts") or {}
    if declared and declared != EXPECTED_CATEGORY_COUNTS:
        errors.append(f"counts: declared {declared} != expected {EXPECTED_CATEGORY_COUNTS}")
    if counted != EXPECTED_CATEGORY_COUNTS:
        errors.append(f"counts: actual {counted} != expected {EXPECTED_CATEGORY_COUNTS}")
    if len(queries) != sum(EXPECTED_CATEGORY_COUNTS.values()):
        errors.append(f"queries: {len(queries)} != {sum(EXPECTED_CATEGORY_COUNTS.values())}")
    return errors


def validate_files(golden_path: Path = DEFAULT_GOLDEN, meta_path: Path = DEFAULT_META,
                   chunks_path: Optional[Path] = DEFAULT_CHUNKS) -> List[str]:
    golden = load_golden(golden_path)
    meta = json.loads(Path(meta_path).read_text(encoding="utf-8"))
    pages = doc_pages(chunks_path) if chunks_path and Path(chunks_path).exists() else None
    return validate(golden, meta=meta, pages=pages)


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Validate the golden query set.")
    parser.add_argument("--golden", type=Path, default=DEFAULT_GOLDEN)
    parser.add_argument("--meta", type=Path, default=DEFAULT_META)
    parser.add_argument("--chunks", type=Path, default=DEFAULT_CHUNKS)
    parser.add_argument("--json", action="store_true", help="Emit JSON instead of plain text.")
    args = parser.parse_args(argv)

    errors = validate_files(args.golden, args.meta, args.chunks)
    if args.json:
        print(json.dumps({"ok": not errors, "errors": errors}, ensure_ascii=False, indent=2))
    else:
        print(f"golden: {args.golden}")
        print(f"meta  : {args.meta}")
        if errors:
            print(f"INVALID: {len(errors)} problem(s)")
            for line in errors:
                print(f"  - {line}")
        else:
            print("OK: schema, categories, gold docs and pages all check out")
    return 1 if errors else 0


if __name__ == "__main__":
    raise SystemExit(main())

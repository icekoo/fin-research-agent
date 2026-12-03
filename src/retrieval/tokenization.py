"""Shared tokenization / record helpers for BM25 indexing and querying."""
from __future__ import annotations

import json
import logging
import re
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional

import jieba

from src.retrieval.periods import parse_periods, resolve_period

jieba.setLogLevel(logging.WARNING)

_NUMBER_COMMA = re.compile(r"(?<=\d),(?=\d)")
# Keep tokens that contain at least one alphanumeric or CJK character.
_MEANINGFUL = re.compile(r"[0-9a-zA-Z\u4e00-\u9fff]")
_SPACES = re.compile(r"\s+")


def normalize_for_bm25(text: str) -> str:
    """Collapse whitespace and drop thousands separators inside numbers."""
    if not text:
        return ""
    text = _NUMBER_COMMA.sub("", str(text))
    return _SPACES.sub(" ", text).strip()


def tokenize(text: str) -> List[str]:
    """Tokenize with jieba search mode; the same function must be used at query time."""
    text = normalize_for_bm25(text)
    if not text:
        return []
    tokens = []
    for token in jieba.lcut_for_search(text):
        token = token.strip().lower()
        if not token or not _MEANINGFUL.search(token):
            continue
        tokens.append(token)
    return tokens


# Fields kept in the persisted index. ``structure`` and other heavy parsing
# payloads are intentionally dropped: retrieval only needs text plus metadata.
_RECORD_FIELDS = (
    "chunk_id", "chunk_type", "doc_id", "parent_id", "text", "search_text",
    "source_pages", "embedding_ready", "over_embedding_budget", "review_required",
    "table_summary", "metadata",
)


def compact_record(record: Dict[str, Any]) -> Dict[str, Any]:
    out = {key: record.get(key) for key in _RECORD_FIELDS}
    out["search_text"] = record.get("search_text") or record.get("text") or ""
    out["text"] = record.get("text") or ""
    out["metadata"] = record.get("metadata") or {}
    return out


def source_basename(record_or_path: Any) -> str:
    """Return the PDF basename without extension for a record or a source path."""
    if isinstance(record_or_path, dict):
        path = (record_or_path.get("metadata") or {}).get("source_file") or ""
    else:
        path = str(record_or_path or "")
    name = path.replace("\\", "/").rsplit("/", 1)[-1]
    return re.sub(r"\.pdf$", "", name, flags=re.IGNORECASE)


def compact_parent(parent: Dict[str, Any]) -> Dict[str, Any]:
    """Strip bbox/provenance payload from a logical parent table.

    Retrieval only needs the title/unit/pages and the cell text; keeping the
    per-cell ``sources`` blobs makes parents.jsonl ~100 MB per index.
    """
    table = parent.get("table") or {}
    rows = []
    for row in table.get("rows") or []:
        cells = row.get("cells") if isinstance(row, dict) else row
        rows.append({"cells": list(cells or [])})
    return {
        "parent_id": parent.get("parent_id"),
        "parent_type": parent.get("parent_type"),
        "source_pages": parent.get("source_pages") or table.get("source_pages"),
        "table": {
            "table_id": table.get("table_id"),
            "table_title": table.get("table_title"),
            "unit": table.get("unit"),
            "source_pages": table.get("source_pages") or parent.get("source_pages"),
            "rows": rows,
        },
    }


def load_jsonl(path: Path) -> List[Dict[str, Any]]:
    rows = []
    with open(path, "r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def write_jsonl(path: Path, rows: Iterable[Dict[str, Any]]) -> int:
    path.parent.mkdir(parents=True, exist_ok=True)
    count = 0
    with open(path, "w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
            count += 1
    return count


def metadata_matches(record: Dict[str, Any], filters: Optional[Dict[str, Any]]) -> bool:
    """Pre-filter used before scoring.

    Supported keys: ``companies`` (any-of), ``exclude_companies``,
    ``doc_type``, ``industry``, ``doc_id``, ``chunk_type``,
    ``source_file_contains``, ``fiscal_period`` / ``period_type`` /
    ``report_period`` and ``report_year`` / ``fiscal_year``.  Values may be a
    scalar or a list.

    Period filters use ``metadata.fiscal_period`` when present and otherwise
    derive it from the source filename (see :mod:`src.retrieval.periods`).  They
    fail closed: a chunk whose period cannot be determined is dropped rather
    than allowed to pollute a period-scoped query.
    """
    if not filters:
        return True
    meta = record.get("metadata") or {}

    def as_list(value):
        if value is None:
            return []
        if isinstance(value, (list, tuple, set)):
            return [str(v) for v in value if v is not None]
        return [str(value)]

    def norm(value: str) -> str:
        return re.sub(r"\.pdf$", "", value.replace("\\", "/").rsplit("/", 1)[-1],
                      flags=re.IGNORECASE).strip().lower()
    companies = as_list(filters.get("companies"))
    if companies:
        record_companies = as_list(meta.get("companies")) + as_list(meta.get("company"))
        record_companies = [norm(c) for c in record_companies]
        if not any(norm(c) in record_companies for c in companies):
            # Fall back to a filename check so single-company filings are not lost
            # when metadata.companies is incomplete.
            source = norm(str(meta.get("source_file") or ""))
            if not any(norm(c) in source for c in companies):
                return False

    excluded = as_list(filters.get("exclude_companies"))
    if excluded:
        haystack = " ".join(as_list(meta.get("companies")) + as_list(meta.get("company"))
                            + [str(meta.get("source_file") or "")])
        if any(norm(c) in norm(haystack) for c in excluded):
            return False

    for key, record_key in (("doc_type", "doc_type"), ("industry", "industry"),
                            ("chunk_type", "chunk_type")):
        wanted = as_list(filters.get(key))
        if wanted:
            actual = str(record.get(record_key) if record_key == "chunk_type"
                         else meta.get(record_key) or "")
            if actual not in wanted:
                return False

    doc_ids = as_list(filters.get("doc_id"))
    if doc_ids and str(record.get("doc_id")) not in doc_ids:
        return False

    contains = as_list(filters.get("source_file_contains"))
    if contains:
        source = str(meta.get("source_file") or "")
        if not any(token in source for token in contains):
            return False

    periods = as_list(filters.get("fiscal_period") or filters.get("period_type")
                      or filters.get("report_period"))
    years = as_list(filters.get("report_year") or filters.get("fiscal_year") or filters.get("year"))
    if periods or years:
        info = resolve_period(record)
        if periods:
            wanted = [p.lower() for p in periods]
            if info.fiscal_period not in wanted:
                # A dual-period announcement carries one primary label but
                # discloses both periods (Alibaba's "九月底止季度 + 六个月中期"
                # notice).  Rejecting it on the primary label alone drops the
                # only document that answers a natural-Q3 question.
                covered = parse_periods(str(meta.get("source_file") or ""),
                                        meta.get("doc_type"))
                if not any(p in wanted for p in covered):
                    return False
        if years:
            if info.report_year is None or str(info.report_year) not in years:
                return False
    return True

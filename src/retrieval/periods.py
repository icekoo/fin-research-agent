"""Fiscal-period metadata for retrieval filters.

The ingestion pipeline intentionally leaves ``fiscal_period`` / ``period_type``
empty (it refuses to invent accounting facts), so every chunk in the corpus has
``None`` there. Retrieval still needs to separate FY2025 from FY2026-H1: without
it a query about "2025 revenue" is crowded out by the same company's 2026
interim or Q3 report.

The corpus filenames carry the period reliably, so we derive it with a small set
of deterministic rules and record where the value came from
(``metadata`` / ``filename``). Resolution order is:

1. explicit ``metadata.fiscal_period`` (+ ``report_year``) when present;
2. otherwise the PDF basename, via :func:`parse_period`.

Quarter numbering follows the **calendar** quarter of the period end date, and
``report_year`` follows the year written in the filename. For Hong Kong filers
whose fiscal year is labelled rather than calendar-based (e.g. Alibaba's
"2026年六月底止季度"), that means ``report_year=2026`` with ``fiscal_period=q2``
-- consistent and queryable, but not identical to the issuer's own Q1/Q2 labels.
Research notes have no fiscal period; only their publication year is exposed.
"""
from __future__ import annotations

import calendar
import re
from functools import lru_cache
from typing import Any, Dict, Mapping, NamedTuple, Optional

__all__ = [
    "PeriodInfo", "parse_period", "parse_periods", "resolve_period", "enrich_record_period",
    "PERIOD_VALUES",
]

PERIOD_VALUES = ("annual", "semi_annual", "q1", "q2", "q3", "q4", "quarter")

_CN_DIGITS = {"零": 0, "〇": 0, "一": 1, "二": 2, "三": 3, "四": 4,
              "五": 5, "六": 6, "七": 7, "八": 8, "九": 9}

_YEAR_4 = re.compile(r"(?<!\d)(19\d{2}|20\d{2})(?!\d)")
_CN_YEAR = re.compile(r"([零〇一二三四五六七八九]{4})\s*年")
_ISO_DATE = re.compile(r"(?<!\d)(20\d{2})\s*年\s*(\d{1,2})\s*月\s*(\d{1,2})\s*日")
_CN_DATE = re.compile(r"(?<!\d)(20\d{2})\s*年\s*([一二三四五六七八九十]{1,2})\s*月\s*([一二三四五六七八九十]{1,3})\s*日")
_CN_MONTH_END = re.compile(
    r"(?<!\d)(20\d{2})\s*年\s*([一二三四五六七八九十]{1,2})\s*月\s*底")
_MONTH_END = re.compile(r"(?<!\d)(20\d{2})\s*年\s*(\d{1,2})\s*月\s*底")
_COMPACT_DATE = re.compile(r"(?<!\d)(20\d{2})(\d{2})(\d{2})(?!\d)")

# Order matters: "半年度报告" contains "年度报告", so the interim/quarter rules
# must run before the annual rule.
_SEMI_KEYS = ("半年度", "半年報", "半年报", "中期", "六個月", "六个月", "上半年",
              "interim", "半年業績", "半年业绩")
_Q3_KEYS = ("三季度", "第三季度", "三季報", "三季报", "九個月", "九个月", "q3")
_Q1_KEYS = ("一季度", "第一季度", "一季報", "一季报", "三個月", "三个月", "q1")
_ANNUAL_KEYS = ("年度報告", "年度报告", "年報", "年报", "年度", "annual")
_QUARTER_KEYS = ("季度業績", "季度业绩", "季度報告", "季度报告", "季報", "季报",
                 "業績公佈", "业绩公布", "業績公告", "业绩公告", "季度")


class PeriodInfo(NamedTuple):
    """Immutable period descriptor (safe to cache and share)."""

    fiscal_period: Optional[str]
    report_year: Optional[int]
    period_end: Optional[str]
    period_source: str

    def as_dict(self) -> Dict[str, Any]:
        return {
            "fiscal_period": self.fiscal_period,
            "report_year": self.report_year,
            "period_end": self.period_end,
            "period_source": self.period_source,
        }


def _cn_digits(token: str) -> Optional[int]:
    """Convert a run of Chinese digits ("二零二六" -> 2026)."""
    values = [_CN_DIGITS.get(ch) for ch in token]
    if any(v is None for v in values):
        return None
    return int("".join(str(v) for v in values))


def _cn_number(token: str) -> Optional[int]:
    """Convert a small Chinese numeral ("九" -> 9, "十二" -> 12, "三十" -> 30)."""
    if not token:
        return None
    if "十" not in token:
        return _cn_digits(token) if len(token) <= 2 else None
    head, _, tail = token.partition("十")
    tens = _cn_digits(head) if head else 1
    ones = _cn_digits(tail) if tail else 0
    if tens is None or ones is None or len(tail) > 1:
        return None
    return tens * 10 + ones


def _cn_month(token: str) -> Optional[int]:
    """Convert a Chinese month label ("九" -> 9, "十" -> 10, "十二" -> 12)."""
    value = _cn_number(token)
    return value if value and 1 <= value <= 12 else None


def _month_range(year: int, month: int) -> Optional[str]:
    if not (1 <= month <= 12):
        return None
    return f"{year:04d}-{month:02d}-{calendar.monthrange(year, month)[1]:02d}"


def _extract_period_end(text: str) -> Optional[str]:
    """Pick the period end date when the filename states it explicitly."""
    match = _ISO_DATE.search(text)
    if match:
        year, month, day = (int(match.group(i)) for i in (1, 2, 3))
        if 1 <= month <= 12 and 1 <= day <= 31:
            return f"{year:04d}-{month:02d}-{day:02d}"
    match = _CN_DATE.search(text)
    if match:
        year, month, day = int(match.group(1)), _cn_month(match.group(2)), _cn_number(match.group(3))
        if month and day and 1 <= day <= 31:
            return f"{year:04d}-{month:02d}-{day:02d}"
    for pattern in (_CN_MONTH_END, _MONTH_END):
        match = pattern.search(text)
        if match:
            raw_month = match.group(2)
            month = _cn_month(raw_month) if pattern is _CN_MONTH_END else int(raw_month)
            if month:
                return _month_range(int(match.group(1)), month)
    return None


def _extract_year(text: str) -> Optional[int]:
    match = _YEAR_4.search(text)
    if match:
        return int(match.group(1))
    match = _CN_YEAR.search(text)
    if match:
        value = _cn_digits(match.group(1))
        if value and 1990 <= value <= 2099:
            return value
    # Broker notes are often named ``..._20260907_...``; the compact date is the
    # only year signal there.
    match = _COMPACT_DATE.search(text)
    if match:
        return int(match.group(1))
    return None


def _end_month_day(text: str) -> Optional[tuple]:
    match = _ISO_DATE.search(text)
    if match:
        return int(match.group(1)), int(match.group(2)), int(match.group(3))
    match = _CN_DATE.search(text)
    if match:
        return int(match.group(1)), _cn_month(match.group(2)), _cn_number(match.group(3))
    for pattern in (_CN_MONTH_END, _MONTH_END):
        match = pattern.search(text)
        if match:
            raw = match.group(2)
            month = _cn_month(raw) if pattern is _CN_MONTH_END else int(raw)
            return int(match.group(1)), month, None
    return None


def _calendar_quarter(month: int) -> str:
    return f"q{min(4, max(1, (month - 1) // 3 + 1))}"


#: Wording that means "the quarter ended <date>", even though the same document
#: also covers a six-month interim period.  Alibaba's September announcement is
#: titled "…九月底止季度业绩及…六个月中期业绩公告" and genuinely contains both.
_QUARTER_INSIDE_INTERIM = ("季度業績", "季度业绩", "季度公告", "季度報告", "季度报告",
                          "季報", "季报", "業績公佈", "业绩公布", "業績公告", "业绩公告")


def parse_periods(source_file: str, doc_type: Optional[str] = None) -> Tuple[str, ...]:
    """Every fiscal period a filename legitimately covers, primary first.

    Most filings map to exactly one period, so this is usually a 1-tuple.  The
    exception is a dual-period announcement (quarter + interim in one document):
    its primary label stays whatever :func:`parse_period` says (so stored index
    metadata and historical reports do not move), but the calendar quarter of
    the stated period end is added, because the document really does disclose
    that quarter's figures.

    Callers that filter or match on period should use this instead of a single
    label; failing to do so silently drops the Alibaba September announcement
    from every ``q3`` query.
    """
    primary = parse_period(source_file, doc_type)
    periods: Tuple[str, ...] = ()
    if primary.fiscal_period:
        periods = (primary.fiscal_period,)
    if primary.fiscal_period == "semi_annual":
        name = (source_file or "").replace("\\", "/").rsplit("/", 1)[-1].lower()
        if any(key in name for key in _QUARTER_INSIDE_INTERIM):
            end = primary.period_end or _extract_period_end(name)
            if end:
                quarter = _calendar_quarter(int(end[5:7]))
                if quarter not in periods:
                    periods = periods + (quarter,)
    return periods



@lru_cache(maxsize=512)
def parse_period(source_file: str, doc_type: Optional[str] = None) -> PeriodInfo:
    """Derive ``(fiscal_period, report_year, period_end)`` from a filename.

    ``doc_type='research'`` (industry notes, broker strategies) has no fiscal
    period by definition; only the publication year is exposed so that a
    ``report_year`` filter still behaves sensibly.
    """
    name = (source_file or "").replace("\\", "/").rsplit("/", 1)[-1]
    name = re.sub(r"\.pdf$", "", name, flags=re.IGNORECASE).strip()
    is_research = (doc_type or "").lower() == "research" or "/research/" in (source_file or "")
    if not name:
        return PeriodInfo(None, None, None, "none")

    if is_research:
        return PeriodInfo(None, _extract_year(name), None, "filename")

    lowered = name.lower()
    period: Optional[str] = None
    if any(key in lowered for key in _SEMI_KEYS):
        period = "semi_annual"
    elif any(key in lowered for key in _Q3_KEYS):
        period = "q3"
    elif any(key in lowered for key in _Q1_KEYS):
        period = "q1"
    elif any(key in lowered for key in _ANNUAL_KEYS):
        period = "annual"
    elif any(key in lowered for key in _QUARTER_KEYS):
        # A bare "季度业绩公告" without a quarter word: fall back to the calendar
        # quarter of the stated period end (e.g. June-end -> q2).
        end = _end_month_day(name)
        if end and end[1]:
            period = _calendar_quarter(end[1])
        else:
            period = "quarter"

    year = _extract_year(name)
    period_end = _extract_period_end(name)
    if year is None and period_end:
        year = int(period_end[:4])
    return PeriodInfo(period, year, period_end, "filename" if (period or year) else "none")


def resolve_period(record: Mapping[str, Any]) -> PeriodInfo:
    """Resolve the period for a chunk record, preferring existing metadata."""
    meta = record.get("metadata") or {}
    period = meta.get("fiscal_period") or meta.get("period_type")
    year = meta.get("report_year") or meta.get("fiscal_year")
    period_end = meta.get("period_end")
    if period and year:
        try:
            return PeriodInfo(str(period), int(year), period_end, "metadata")
        except (TypeError, ValueError):
            return PeriodInfo(str(period), None, period_end, "metadata")
    derived = parse_period(str(meta.get("source_file") or ""), meta.get("doc_type"))
    resolved = PeriodInfo(period or derived.fiscal_period,
                          int(year) if year else derived.report_year,
                          period_end or derived.period_end,
                          "metadata" if period else derived.period_source)
    return resolved


def enrich_record_period(record: Dict[str, Any]) -> Dict[str, Any]:
    """Return a copy of ``record`` with derived period fields backfilled.

    Used at index-build time so the persisted index is self-describing, while
    :func:`resolve_period` keeps working for indexes built before this change.
    """
    info = resolve_period(record)
    meta = dict(record.get("metadata") or {})
    changed = False
    for key, value in (("fiscal_period", info.fiscal_period),
                       ("report_year", info.report_year),
                       ("period_end", info.period_end)):
        if value is not None and not meta.get(key):
            meta[key] = value
            changed = True
    if changed:
        meta["period_source"] = info.period_source
        return {**record, "metadata": meta}
    return record

"""Deterministic context budgeting for the agent's LLM prompts.

The retriever can hand back ten parent chunks of 1–2k characters each, and a
reasoning model bills its chain of thought against ``max_tokens``.  Both facts
mean the prompt has to be budgeted *before* it reaches Calculator / Writer /
Critic, otherwise a compare question quietly eats the whole window and the
model returns an empty message.

Two rules keep this predictable:

1. **Hard caps.**  A total character budget and a per-evidence cap; nothing
   downstream may exceed them, and no LLM call is involved in the decision.
2. **Fair shares.**  When several sub-queries cover different companies, the
   budget is split per company first and per evidence second (water-filling),
   so a long 美的 parent table cannot starve 格力 of its quota.

Trimming is *content-aware*: the head of a chunk (table name, ``单位：千元``,
column header) and any line carrying digits / a currency unit / a financial
row label survive first.  That is exactly the material the writer must cite,
while boilerplate prose ("致股東") is what gets dropped.
"""
from __future__ import annotations

import re
from collections import OrderedDict
from typing import Any, Dict, Iterable, List, Sequence, Tuple

from src.agent.state import EvidenceItem

DEFAULT_TOTAL_BUDGET = 16_000
DEFAULT_EVIDENCE_BUDGET = 1_600
MIN_GROUP_BUDGET = 1_200
MIN_EVIDENCE_CHARS = 80

_NUMBER = re.compile(r"\d[\d,]*(?:\.\d+)?")
_UNIT_HINTS = ("单位", "單位", "亿元", "億元", "万元", "萬元", "千元", "百万元",
               "百萬元", "人民币", "人民幣", "元")
_ROW_HINTS = ("项目", "項目", "表名", "数据来源页", "數據來源頁", "同比", "增减",
              "增減", "合计", "合計", "小计", "小計", "年初至报告期末", "本期",
              "期末", "营业收入", "營業收入", "净利润", "淨利潤")
_SENTENCE_END = re.compile(r"(?<=[。；！？;])")


def _split_segments(text: str) -> List[str]:
    """Split into the smallest citable units: PDF lines or prose sentences."""
    if "\n" in text:
        return [line.strip() for line in text.splitlines() if line.strip()]
    return [part.strip() for part in _SENTENCE_END.split(text) if part.strip()]


def _is_important(segment: str) -> bool:
    return bool(_NUMBER.search(segment)) or any(
        hint in segment for hint in _UNIT_HINTS + _ROW_HINTS)


def trim_text(text: str, limit: int) -> str:
    """Cut ``text`` to at most ``limit`` chars, keeping number-bearing lines.

    The first few segments are always kept (table title / unit line / header);
    after that only segments with a number, a currency unit or a financial row
    label are eligible.  If that selection is too small to be useful we fall
    back to a plain head slice, so the caller never receives a stub.
    """
    text = (text or "").strip()
    if limit <= 0:
        return ""
    if len(text) <= limit:
        return text

    segments = _split_segments(text)
    if not segments:
        return text[:limit].rstrip()

    head = min(3, len(segments))
    keep = [index < head or _is_important(segment)
            for index, segment in enumerate(segments)]

    has_newlines = "\n" in text
    pieces = [segment + ("\n" if has_newlines else "") for segment in segments]

    selected: set = set()
    used = 0
    # Phase 1: heads and number/unit/row lines.  Phase 2: backfill with the
    # remaining prose so the budget is used, not wasted.  Output is re-sorted
    # into document order below, so citations read naturally.
    for important in (True, False):
        for index, piece in enumerate(pieces):
            if index in selected or keep[index] != important:
                continue
            if used + len(piece) > limit:
                continue
            selected.add(index)
            used += len(piece)
            if used >= limit:
                break

    out = "".join(piece for index, piece in enumerate(pieces) if index in selected).rstrip()
    # Nothing usable at all (e.g. a single 2k-char paragraph with no newlines):
    # fall back to a head slice instead of returning an empty string.
    if not out:
        out = text[:limit].rstrip()
    return out


def _water_fill(lengths: Sequence[int], quota: int) -> List[int]:
    """Split ``quota`` across items, giving short items their full length first."""
    caps = [0] * len(lengths)
    if not lengths or quota <= 0:
        return caps
    order = sorted(range(len(lengths)), key=lambda i: (lengths[i], i))
    remaining = quota
    for position, index in enumerate(order):
        share = remaining // (len(order) - position)
        take = min(lengths[index], share)
        caps[index] = take
        remaining -= take
    return caps


def _group_key(evidence: EvidenceItem) -> str:
    return evidence.company or evidence.source_doc or "unknown"


def _block_prefix(evidence: EvidenceItem, index: int) -> str:
    evidence_id = evidence.evidence_id or evidence.chunk_id or f"E{index + 1}"
    return (f"[{evidence_id}] {evidence.ref()} 单位：{evidence.unit or '未标注'}\n")


def build_context(evidences: Iterable[EvidenceItem],
                  total_budget: int = DEFAULT_TOTAL_BUDGET,
                  per_evidence: int = DEFAULT_EVIDENCE_BUDGET
                  ) -> Tuple[str, Dict[str, Any]]:
    """Render a budgeted evidence digest for a prompt.

    Returns ``(text, stats)``.  The digest keeps the original evidence order
    (``E1..En``) so citations stay stable, while the *allocation* is computed
    per company bucket.  ``stats`` is small and JSON-safe for the trace.
    """
    items = [item for item in evidences if (item.content or "").strip()]
    stats: Dict[str, Any] = {
        "budget": total_budget,
        "per_evidence": per_evidence,
        "evidences": len(items),
        "total_chars": 0,
        "groups": {},
        "truncated": [],
        "dropped": 0,
    }
    if not items:
        return "", stats

    buckets: "OrderedDict[str, List[int]]" = OrderedDict()
    for index, item in enumerate(items):
        buckets.setdefault(_group_key(item), []).append(index)

    # Block headers ("[E1] 《doc》p.25 单位：千元") and separators are real
    # prompt characters too, so they come out of the budget up front; otherwise
    # the rendered digest silently overshoots the cap by ~40 chars per evidence.
    prefixes = [_block_prefix(item, index) for index, item in enumerate(items)]
    overhead = sum(len(prefix) for prefix in prefixes) + 2 * max(len(items) - 1, 0)
    content_budget = max(total_budget - overhead, MIN_GROUP_BUDGET)

    group_count = max(len(buckets), 1)
    group_quota = max(MIN_GROUP_BUDGET, content_budget // group_count)

    rendered: Dict[int, str] = {}
    for indexes in buckets.values():
        lengths = [len(items[i].content) for i in indexes]
        # One bucket may never claim more than one per-evidence cap per member,
        # which is what keeps a single long parent table from hogging the run.
        caps = _water_fill(lengths, min(group_quota, per_evidence * len(indexes)))
        for index, cap in zip(indexes, caps):
            cap = min(cap, per_evidence)
            if cap < MIN_EVIDENCE_CHARS:
                stats["dropped"] += 1
                continue
            content = items[index].content.strip()
            if cap < len(content):
                rendered[index] = trim_text(content, cap)
                stats["truncated"].append(items[index].evidence_id or items[index].chunk_id)
            else:
                rendered[index] = content

    blocks: List[str] = []
    for index, item in enumerate(items):
        if index not in rendered:
            continue
        blocks.append(f"{prefixes[index]}{rendered[index]}")
        group = _group_key(item)
        stats["groups"][group] = stats["groups"].get(group, 0) + len(rendered[index])

    text = "\n\n".join(blocks)
    stats["total_chars"] = len(text)
    return text, stats


def render_context(evidences: Iterable[EvidenceItem],
                   total_budget: int = DEFAULT_TOTAL_BUDGET,
                   per_evidence: int = DEFAULT_EVIDENCE_BUDGET) -> str:
    """Convenience wrapper when only the digest text is needed."""
    return build_context(evidences, total_budget=total_budget,
                         per_evidence=per_evidence)[0]


__all__ = [
    "DEFAULT_TOTAL_BUDGET", "DEFAULT_EVIDENCE_BUDGET", "MIN_GROUP_BUDGET",
    "MIN_EVIDENCE_CHARS", "trim_text", "build_context", "render_context",
]

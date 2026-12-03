"""Typed state objects for the financial RAG agent.

Two layers:

* Pydantic models for the *payloads* that cross node boundaries or come back
  from the LLM.  Pydantic gives cheap validation and a single place to define
  the JSON contract, which matters because the planner and critic are the two
  places where a malformed model reply could otherwise poison the run.
* A ``TypedDict`` :class:`AgentState` for the LangGraph channel state.  Only
  ``trace`` uses a reducer (``operator.add``) so every node can append its own
  event without copying the list; everything else is overwritten by the node
  that owns it, which keeps the state machine deterministic and easy to reason
  about.
"""
from __future__ import annotations

import operator
from typing import Annotated, Any, Dict, List, Literal, Optional, TypedDict

from pydantic import BaseModel, ConfigDict, Field

Intent = Literal["fact", "compare", "summary"]
CriticAction = Literal["finish", "retry_retrieve", "retry_write"]

PERIOD_TYPES = ("annual", "semi_annual", "q1", "q2", "q3", "q4", "quarter")


class SubQuery(BaseModel):
    """One retrieval unit. A compare question becomes one SubQuery per company."""

    model_config = ConfigDict(extra="ignore")

    query: str
    company: Optional[str] = None
    fiscal_year: Optional[int] = None
    period_type: Optional[str] = None
    needs_calc: bool = False
    #: ``"research"`` restricts retrieval to industry research reports.
    #: Research questions are not filings: they carry no fiscal period, so a
    #: year/period filter derived from "2026年" filters every one of them out
    #: (q24: only the one annual report tagged 2026 survived).
    doc_type: Optional[str] = None
    #: Industry bucket (``auto`` / ``semi`` / ``appliance`` / ``internet``) for
    #: research questions, so a car-industry question does not fill its slots
    #: with semiconductor weeklies.
    industry: Optional[str] = None

    def filters(self, drop_period: bool = False) -> Dict[str, Any]:
        """Build hybrid-retriever filters (same keys ``metadata_matches`` knows)."""
        out: Dict[str, Any] = {}
        if self.company:
            out["companies"] = [self.company]
        if self.doc_type:
            out["doc_type"] = self.doc_type
        if self.industry:
            out["industry"] = [self.industry]
        if not drop_period:
            if self.fiscal_year:
                out["report_year"] = self.fiscal_year
            if self.period_type and self.period_type in PERIOD_TYPES:
                out["fiscal_period"] = [self.period_type]
        return out

    @property
    def has_period(self) -> bool:
        return bool(self.fiscal_year or self.period_type)


class EvidenceItem(BaseModel):
    """A retrieved chunk normalised for the writer and the critic."""

    model_config = ConfigDict(extra="ignore")

    chunk_id: str
    parent_id: Optional[str] = None
    source_doc: str
    pages: List[int] = Field(default_factory=list)
    content: str
    unit: Optional[str] = None
    unit_source: Optional[str] = None
    score: Optional[float] = None
    chunk_type: Optional[str] = None
    section_path: Optional[str] = None
    company: Optional[str] = None
    report_year: Optional[int] = None
    fiscal_period: Optional[str] = None
    evidence_id: Optional[str] = None
    # True when the period filter had to be dropped to get any hit at all;
    # the writer must not treat such evidence as answering a dated question.
    relaxed: bool = False
    period_match: Optional[bool] = None

    def ref(self) -> str:
        pages = ",".join(str(p) for p in self.pages) or "?"
        return f"《{self.source_doc}》p.{pages}"

    def citation(self) -> str:
        pages = ",".join(str(p) for p in self.pages) or "?"
        return f"[{self.source_doc} p.{pages}]"


class CalcResult(BaseModel):
    """Outcome of one sandboxed calculation.

    ``values`` keeps every named assignment (``revenue_diff``, ``profit_diff``…)
    so a multi-metric compare question does not have to collapse both answers
    into one ``result`` — that collapse is how a net-profit diff once got
    quoted as the revenue diff.
    """

    model_config = ConfigDict(extra="ignore")

    code: str
    stdout: str = ""
    result: Any = None
    values: Dict[str, float] = Field(default_factory=dict)
    error: Optional[str] = None


class CriticVerdict(BaseModel):
    """Structured review outcome driving the only loop in the graph."""

    model_config = ConfigDict(extra="ignore")

    passed: bool
    issues: List[str] = Field(default_factory=list)
    action: CriticAction = "finish"

    def summary(self) -> str:
        if self.passed:
            return "passed"
        return f"{self.action}: " + "; ".join(self.issues[:3])


class TraceEvent(BaseModel):
    """One line in the execution trace (node, action, free-form detail)."""

    model_config = ConfigDict(extra="ignore")

    node: str
    action: str = "ok"
    detail: str = ""
    elapsed_ms: Optional[float] = None


ANSWERED_PASS = "answered_pass"
ANSWERED_WARN = "answered_warn"
VALID_REFUSED = "valid_refused"
ERROR_REFUSED = "error_refused"
RESULT_STATUSES = (ANSWERED_PASS, ANSWERED_WARN, VALID_REFUSED, ERROR_REFUSED)


def classify_result(result: Dict[str, Any]) -> str:
    """Bucket one agent run for reporting and regression diffs.

    A refusal is only *valid* when the writer decided to refuse on its own
    (empty evidence / period mismatch).  A refusal carrying an ``error`` is an
    infrastructure or LLM failure wearing the same hat, and must never be
    counted as a clean run — that is exactly how the 402 / empty-message
    incidents looked green in earlier summaries.
    """
    loop = result.get("loop_status") or {}
    error = result.get("error") or loop.get("error")
    if result.get("refused"):
        return ERROR_REFUSED if error else VALID_REFUSED
    return ANSWERED_PASS if loop.get("passed") else ANSWERED_WARN


def status_rank(status: str) -> int:
    """Ordering used by the regression diff: higher is better."""
    return {ERROR_REFUSED: 0, VALID_REFUSED: 1, ANSWERED_WARN: 2, ANSWERED_PASS: 3}.get(status, 0)


#: Phrases that mark an answer as a refusal.  Kept here (not in the scorer) so
#: the agent, the Plain RAG control and the offline scorer share one list —
#: otherwise the two systems would be judged by different standards.
REFUSAL_HINTS = ("无法回答", "无法确定", "未披露", "没有披露", "语料", "无法从",
                 "不能确定", "不足以", "insufficient", "not disclosed")

#: Refusal wording directed at *the question as a whole*.  ``REFUSAL_HINTS``
#: alone cannot tell "I refuse" from "one sub-metric is undisclosed, everything
#: else is below" — q21/q22 are long substantive comparisons whose opening
#: sentence happens to contain 未披露, and a keyword scan called them refusals.
#: Only these, near the start of the leading sentence, count as a real refusal.
#: (Deliberately absent: 无法核实 / 不构成 — "三份研报的报告期均无法核实" and
#: "语料不构成三份研报" are caveats attached to a full answer, not refusals.)
STRONG_REFUSAL_HINTS = ("无法回答", "不能回答", "无法确定", "无法计算", "无法比较",
                        "无法判断", "无法支持", "无法给出", "无法提供",
                        "未披露该", "未披露本", "没有披露该", "语料中没有", "语料未包含",
                        "现有语料未", "现有语料中没有", "拒绝回答")
#: How far into the leading sentence a strong hint still describes the verdict.
#: q34 puts it at ~char 40 ("现有语料未披露…，因此无法回答"); q23's caveat sits
#: past char 120, after the actual conclusion.
STRONG_LEAD_CHARS = 80


def looks_like_refusal(answer: str, head_chars: int = 120) -> bool:
    """Cheap textual refusal check (any hint anywhere near the top)."""
    head = (answer or "").strip()[:head_chars]
    if not head:
        return False
    return any(hint in head for hint in REFUSAL_HINTS)


def _leading_sentence(answer: str) -> str:
    """The sentence that states the answer (``结论：…`` line, else first line)."""
    for line in (answer or "").strip().splitlines():
        cleaned = line.strip().lstrip("*#>【[ ").strip()
        if not cleaned:
            continue
        # A bare "## 结论" heading is not the claim; take the next non-empty line.
        if cleaned in {"结论", "結論", "总结", "總結", "答案", "综上", "綜上"}:
            continue
        return cleaned
    return ""


def refusal_strength(answer: str, flagged: bool = False) -> str:
    """How strongly the answer refuses: flag / strong_text / weak_mention / none.

    ``strong_text`` = the leading sentence itself refuses the question.
    ``weak_mention`` = refusal vocabulary appears somewhere in an otherwise
    substantive answer ("阿里披露该口径，腾讯未披露同类分部") — a caveat, not a
    refusal.  Only the first two mean ``refused=True``.
    """
    if flagged:
        return "flag"
    text = (answer or "").strip()
    if not text:
        return "none"
    lead = _leading_sentence(text)[:STRONG_LEAD_CHARS]
    if any(hint in lead for hint in STRONG_REFUSAL_HINTS):
        return "strong_text"
    if any(hint in text for hint in REFUSAL_HINTS):
        return "weak_mention"
    return "none"


def is_refusal(source: str) -> bool:
    """Whether a :func:`refusal_strength` verdict counts as a refusal."""
    return source in {"flag", "strong_text"}



class AgentState(TypedDict, total=False):
    """LangGraph channel state.

    ``trace`` is the only accumulating channel; every other key is written by
    exactly one node and read by the next.
    """

    question: str
    intent: str
    sub_queries: List[Dict[str, Any]]
    needs_calc: bool
    evidences: List[Dict[str, Any]]
    calc_results: List[Dict[str, Any]]
    calc_code: Optional[str]
    answer: str
    refused: bool
    critic_verdict: Optional[Dict[str, Any]]
    critic_feedback: Optional[str]
    retry_count: int
    #: Extra retrieval slots the planner asks for on multi-document questions
    #: ("三份/四份研报"): 5 slots cannot hold 4 documents when one of them is a
    #: 270-page annual report.
    top_k_bonus: int
    trace: Annotated[List[Dict[str, Any]], operator.add]
    error: Optional[str]


__all__ = [
    "AgentState", "SubQuery", "EvidenceItem", "CalcResult", "CriticVerdict",
    "TraceEvent", "Intent", "CriticAction", "PERIOD_TYPES",
    "ANSWERED_PASS", "ANSWERED_WARN", "VALID_REFUSED", "ERROR_REFUSED",
    "RESULT_STATUSES", "classify_result", "status_rank",
    "REFUSAL_HINTS", "looks_like_refusal", "STRONG_REFUSAL_HINTS",
    "refusal_strength", "is_refusal",
]
